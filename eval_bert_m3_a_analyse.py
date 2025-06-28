import torch
import torch.nn as nn
from torch.amp import autocast
from transformers import AutoTokenizer
import json
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import os, sys
import argparse
import time
import collections
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# Import strategies from both inference modules
from infer_m3_b import (
    LossAwareStrategy, 
    MultiScaleStrategy,  # Keep import for compatibility
    DynamicThresholdStrategy, 
    HierarchicalStrategy, 
    BaseInferenceStrategy
)
from infer_m3_a import (
    AdaptiveThresholdStrategy,
    MarginBasedStrategy,
    PercentileStrategy,
    InferenceStrategy
)
from tqdm import tqdm
from model3 import TextProbNet
LABEL = "label"

# Helper function to get strategy instances from both modules
def get_strategy_instance(strategy_name: str, strategy_specific_kwargs: Optional[Dict] = None) -> Any:
    strategy_specific_kwargs = strategy_specific_kwargs or {}
    
    # Strategies from infer_m3_b.py
    if strategy_name == "loss_aware":
        return LossAwareStrategy(**strategy_specific_kwargs)
    elif strategy_name == "multi_scale":
        return MultiScaleStrategy(**strategy_specific_kwargs)  # Keep for compatibility
    elif strategy_name == "dynamic":
        return DynamicThresholdStrategy(**strategy_specific_kwargs)
    elif strategy_name == "hierarchical":
        return HierarchicalStrategy(**strategy_specific_kwargs)
    
    # Strategies from infer_m3_a.py
    elif strategy_name == "adaptive":
        return AdaptiveThresholdStrategy(**strategy_specific_kwargs)
    elif strategy_name == "margin":
        return MarginBasedStrategy(**strategy_specific_kwargs)
    elif strategy_name == "percentile":
        return PercentileStrategy(**strategy_specific_kwargs)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

def calculate_deltas_for_data(
    data: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int = 4,
    model_arch_name: str = "default"
) -> List[Dict[str, Any]]:
    """
    Calculates score deltas for the entire dataset on a specified device.
    This function performs the model inference to get s0 and s_i scores.
    Returns a list of dictionaries, each containing 'original_data', 'deltas', and 'n_sentences'.
    """
    results_with_deltas = []
    model.to(device)
    model.eval()

    for i in tqdm(
        range(0, len(data), batch_size),
        desc=f"Calculating deltas on {device}",
        unit="batch",
        leave=True,
        dynamic_ncols=True,
        file=sys.stdout,
    ):
        batch_data = data[i : i + batch_size]
        
        all_texts_to_tokenize: List[Tuple[str, str]] = []
        batch_map: List[Tuple[int, int]] = [] 
        output_scores: Dict[Tuple[int, int], float] = {}

        for item_idx_in_batch, data_example in enumerate(batch_data):
            question = data_example["question"]
            full_context_txt = data_example["full_context"]
            sentences_data = data_example.get("sentences", [])
            sentence_texts = [s_data["sentence"] for s_data in sentences_data]
            n_sentences = len(sentence_texts)

            all_texts_to_tokenize.append((question, full_context_txt))
            batch_map.append((item_idx_in_batch, 0))

            if n_sentences == 0:
                continue

            for sent_idx in range(n_sentences):
                sentence_to_remove = sentence_texts[sent_idx]
                temp_full_context = str(full_context_txt)
                
                start_index = temp_full_context.find(sentence_to_remove)
                if start_index != -1:
                    ctx_minus_i = temp_full_context[:start_index] + temp_full_context[start_index + len(sentence_to_remove):]
                    ctx_minus_i = ctx_minus_i.strip()
                else:
                    ctx_minus_i = " ".join([s_text for idx, s_text in enumerate(sentence_texts) if idx != sent_idx]).strip()
                
                all_texts_to_tokenize.append((question, ctx_minus_i if ctx_minus_i else full_context_txt))
                batch_map.append((item_idx_in_batch, sent_idx + 1))
        
        if not all_texts_to_tokenize:
            for item_idx_in_batch, data_example in enumerate(batch_data):
                 results_with_deltas.append({
                    "original_data": data_example,
                    "deltas": {},
                    "n_sentences": 0
                })
            continue

        tokenized_inputs = tokenizer(
            all_texts_to_tokenize,
            padding="longest", truncation=True, max_length=max_length, return_tensors="pt",
        )
        
        micro_bs = 24

        input_ids_all = tokenized_inputs["input_ids"]
        attention_all = tokenized_inputs["attention_mask"]
        batched_scores_lst = []
        
        use_bfloat16 = device.type == 'cuda'

        with torch.inference_mode():
            for j_micro in range(0, input_ids_all.size(0), micro_bs):
                ids = input_ids_all[j_micro : j_micro+micro_bs].to(device)
                mask = attention_all[j_micro : j_micro+micro_bs].to(device)
                
                with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                    model_output = model(input_ids=ids, attention_mask=mask)
                    scores = model_output[0] if isinstance(model_output, (list, tuple)) else model_output
                batched_scores_lst.append(scores.cpu().float())
        
        if not batched_scores_lst:
            for item_idx_in_batch, data_example in enumerate(batch_data):
                sentences_data = data_example.get("sentences", [])
                n_sents = len(sentences_data)
                results_with_deltas.append({
                    "original_data": data_example,
                    "deltas": {k: -float('inf') for k in range(n_sents)},
                    "n_sentences": n_sents
                })
            continue

        batched_scores = torch.cat(batched_scores_lst, dim=0)

        for k_score, score_val in enumerate(batched_scores.tolist()):
            item_idx_in_batch, context_type = batch_map[k_score]
            output_scores[(item_idx_in_batch, context_type)] = score_val

        for item_idx_in_batch, data_example in enumerate(batch_data):
            sentences_data = data_example.get("sentences", [])
            n_sentences = len(sentences_data)
            deltas = {}

            if n_sentences > 0:
                s0 = output_scores.get((item_idx_in_batch, 0))
                if s0 is None:
                    print(f"Warning: Missing s0 for an example in batch. ID: {data_example.get('id', 'N/A')}")
                    for sent_idx in range(n_sentences):
                        deltas[sent_idx] = -float('inf') 
                else:
                    for sent_idx in range(n_sentences):
                        s_i_plus_1 = output_scores.get((item_idx_in_batch, sent_idx + 1))
                        if s_i_plus_1 is None:
                            print(f"Warning: Missing s_i_plus_1 for sentence {sent_idx} in example ID: {data_example.get('id', 'N/A')}")
                            deltas[sent_idx] = -float('inf')
                        else:
                            deltas[sent_idx] = s0 - s_i_plus_1
            
            results_with_deltas.append({
                "original_data": data_example,
                "deltas": deltas,
                "n_sentences": n_sentences
            })
            
    return results_with_deltas


# *** NEW FUNCTION FOR ANALYSIS ***
def analyze_performance_by_sentence_count(
    all_examples_with_deltas: List[Dict[str, Any]],
    best_strategy: Any,
    best_min_delta: float,
) -> Dict[str, Dict[str, float]]:
    """
    Analyzes the performance of the best strategy by bucketing results based on the number of sentences.
    """
    print("\n--- Starting Analysis of Best Strategy by Sentence Count ---")
    
    # Define sentence count buckets
    buckets = {
        "1-2 sentences": (1, 2),
        "3-10 sentences": (3, 10),
        "11-20 sentences": (11, 20),
        "21-40 sentences": (21, 40),
        "41-60 sentences": (41, 60),
        "61+ sentences": (61, float('inf')),
    }
    
    # Use defaultdict to easily append labels
    bucket_labels = collections.defaultdict(lambda: {"true": [], "pred": []})

    for example in all_examples_with_deltas:
        n_sentences = example["n_sentences"]
        if n_sentences == 0:
            continue

        original_example = example["original_data"]
        deltas = example["deltas"]

        # Get predictions using the best strategy and delta
        context_info = {
            'n_sentences': n_sentences,
            'example_index': original_example.get("id", "N/A"),
            'question_length': len(original_example.get("question", "").split()),
            'context_length': len(original_example.get("full_context", "").split()),
        }

        try:
            # Try with context_info first
            predicted_labels_list = best_strategy.predict_critical_sentences(
                deltas=deltas, 
                min_positive_delta=best_min_delta,
                context_info=context_info
            )
        except TypeError:
            # Fallback for strategies that don't accept context_info
            predicted_labels_list = best_strategy.predict_critical_sentences(
                deltas=deltas, 
                min_positive_delta=best_min_delta
            )

        # Get true labels
        true_labels_list = [s_data.get(LABEL, "no") for s_data in original_example.get("sentences", [])]

        # Find the correct bucket for this example
        for bucket_name, (min_sents, max_sents) in buckets.items():
            if min_sents <= n_sentences <= max_sents:
                # Add true and predicted labels to the bucket
                for true_label_text in true_labels_list:
                    bucket_labels[bucket_name]["true"].append(1 if true_label_text == "yes" else 0)
                for pred_label_text in predicted_labels_list:
                    bucket_labels[bucket_name]["pred"].append(1 if pred_label_text == "yes" else 0)
                break
    
    # Calculate and report metrics for each bucket
    analysis_results = {}
    print("\nPrecision and Recall by Context Length:")
    for bucket_name in buckets.keys(): # Iterate in defined order
        labels = bucket_labels[bucket_name]
        if not labels["true"]:
            # No examples in this bucket
            metrics = {"precision": 0.0, "recall": 0.0, "num_examples": 0}
        else:
            metrics = {
                "precision": precision_score(labels["true"], labels["pred"], zero_division=0),
                "recall": recall_score(labels["true"], labels["pred"], zero_division=0),
                "num_sentences": len(labels["true"]),
            }
        
        analysis_results[bucket_name] = metrics
        print(f"  {bucket_name}:")
        print(f"    - Precision: {metrics['precision']:.4f}")
        print(f"    - Recall:    {metrics['recall']:.4f}")
        print(f"    - Total Sentences: {metrics.get('num_sentences', 0)}")
        
    return analysis_results


def evaluate_model_strategy_search(
    test_data: List[Dict[str, Any]],
    model_class: nn.Module,
    model_path: str,
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    min_delta_range: Tuple[float, float] = (0.01, 0.35),
    min_delta_steps: int = 10,
    batch_size: int = 4,
    strategy_configs: Optional[Dict[str, Dict]] = None,
    num_pooling_heads: int = 8,
) -> Dict[str, Any]:
    """
    Evaluate the model by first calculating all deltas, then searching for the best
    inference strategy and min_delta combination, and finally analyzing the best
    strategy's performance across different context lengths.
    """
    strategy_configs = strategy_configs or {}

    # Load model
    print(f"Loading model from: {model_path}")
    try:
        model = model_class.from_pretrained(model_path, num_pooling_heads=num_pooling_heads)
        model_arch_name = model.__class__.__name__
        print(f"Model loaded successfully: {model_arch_name} with {num_pooling_heads} pooling heads")
    except Exception as e:
        print(f"Error: Could not load model from {model_path}. {e}")
        raise e

    # Determine device
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("Using GPU: cuda:0")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Delta calculation phase
    print("\n--- Starting Delta Calculation ---")
    all_examples_with_deltas = calculate_deltas_for_data(
        test_data, model, tokenizer, device, max_length, batch_size, model_arch_name
    )
    
    # Clean up model after delta calculation
    del model
    if torch.cuda.is_available(): 
        torch.cuda.empty_cache()
    print("Delta calculation complete.")

    # Strategy and Min Delta Search Phase
    print("\n--- Starting Strategy and Min Delta Search ---")
    
    # Define all strategies to test
    strategies_to_evaluate = [
        "loss_aware", "dynamic", "hierarchical", "adaptive", "margin", "percentile"
    ]
    
    min_delta_values = np.linspace(min_delta_range[0], min_delta_range[1], min_delta_steps).tolist()
    print(f"Testing {len(min_delta_values)} min_delta values: {[f'{v:.3f}' for v in min_delta_values]}")

    best_f1_score = -1.0
    best_strategy_name = None
    best_min_delta = None
    best_metrics = {}
    all_combinations_results = {}

    total_combinations = len(strategies_to_evaluate) * len(min_delta_values)
    print(f"Total combinations to evaluate: {total_combinations}")

    combination_count = 0
    for strategy_name in strategies_to_evaluate:
        specific_kwargs_for_strategy = strategy_configs.get(strategy_name, {})
        try:
            inference_strategy = get_strategy_instance(strategy_name, specific_kwargs_for_strategy)
        except ValueError as e:
            print(f"Could not instantiate strategy {strategy_name}: {e}. Skipping.")
            continue
        
        all_combinations_results[strategy_name] = {}
        
        for min_delta in min_delta_values:
            combination_count += 1
            print(f"\n[{combination_count}/{total_combinations}] Evaluating {strategy_name} with min_delta={min_delta:.3f}")
            
            current_true_labels = []
            current_predicted_labels = []
            
            for example_with_deltas in all_examples_with_deltas:
                original_example = example_with_deltas["original_data"]
                deltas = example_with_deltas["deltas"]
                n_sentences = example_with_deltas["n_sentences"]

                if not deltas and n_sentences > 0:
                     predicted_labels_list = ["no"] * n_sentences
                elif n_sentences == 0:
                    predicted_labels_list = []
                else:
                    context_info = {
                        'n_sentences': n_sentences,
                        'example_index': original_example.get("id", "N/A"), 
                        'question_length': len(original_example.get("question", "").split()),
                        'context_length': len(original_example.get("full_context", "").split()),
                    }
                    
                    if hasattr(inference_strategy, 'predict_critical_sentences'):
                        try:
                            predicted_labels_list = inference_strategy.predict_critical_sentences(
                                deltas=deltas, 
                                min_positive_delta=min_delta,
                                context_info=context_info
                            )
                        except TypeError:
                            predicted_labels_list = inference_strategy.predict_critical_sentences(
                                deltas=deltas, 
                                min_positive_delta=min_delta
                            )
                    else:
                        predicted_labels_list = ["no"] * n_sentences
                
                sentences_data = original_example.get("sentences", [])
                for sent_idx, s_data_original in enumerate(sentences_data):
                    true_label_text = s_data_original.get(LABEL, "no")
                    true_label_int = 1 if true_label_text == "yes" else 0
                    current_true_labels.append(true_label_int)

                    pred_label_text = predicted_labels_list[sent_idx] if sent_idx < len(predicted_labels_list) else "no"
                    pred_label_int = 1 if pred_label_text == "yes" else 0
                    current_predicted_labels.append(pred_label_int)

            if not current_true_labels:
                metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "error": "No labels"}
            else:
                metrics = {
                    "accuracy": accuracy_score(current_true_labels, current_predicted_labels),
                    "precision": precision_score(current_true_labels, current_predicted_labels, zero_division=0),
                    "recall": recall_score(current_true_labels, current_predicted_labels, zero_division=0),
                    "f1": f1_score(current_true_labels, current_predicted_labels, zero_division=0)
                }
            
            all_combinations_results[strategy_name][min_delta] = metrics
            print(f"F1: {metrics['f1']:.4f}, P: {metrics['precision']:.4f}, R: {metrics['recall']:.4f}, Acc: {metrics['accuracy']:.4f}")

            if metrics.get("f1", 0.0) > best_f1_score:
                best_f1_score = metrics["f1"]
                best_strategy_name = strategy_name
                best_min_delta = min_delta
                best_metrics = metrics

    print("\n--- Search Complete ---")
    print(f"Best combination: {best_strategy_name} with min_delta={best_min_delta:.3f}")
    print(f"Best metrics (Overall): F1={best_metrics.get('f1', 0):.4f}, P={best_metrics.get('precision', 0):.4f}, R={best_metrics.get('recall', 0):.4f}, Acc={best_metrics.get('accuracy', 0):.4f}")
    
    # *** ADDED: POST-HOC ANALYSIS STEP ***
    performance_analysis = {}
    if best_strategy_name and best_min_delta is not None:
        best_strategy_instance = get_strategy_instance(
            best_strategy_name, 
            strategy_configs.get(best_strategy_name, {})
        )
        performance_analysis = analyze_performance_by_sentence_count(
            all_examples_with_deltas=all_examples_with_deltas,
            best_strategy=best_strategy_instance,
            best_min_delta=best_min_delta,
        )
    else:
        print("\nCould not determine a best strategy. Skipping performance analysis.")


    final_results = {
        "best_strategy_name": best_strategy_name,
        "best_min_delta": best_min_delta,
        "best_overall_metrics": best_metrics,
        "performance_by_sentence_count": performance_analysis, # Added analysis results
        "all_combinations_results": all_combinations_results,
        "search_parameters": {
            "min_delta_range": min_delta_range,
            "min_delta_steps": min_delta_steps,
            "strategies_evaluated": strategies_to_evaluate
        }
    }
    return final_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate sentence importance model with strategy search and performance analysis.")
    parser.add_argument("model_path", type=str, help="Path to the model checkpoint directory")
    parser.add_argument("data_path", type=str, help="Path to the input JSON data file")
    parser.add_argument("--output_dir", type=str, default="./results_search", help="Directory to save analysis results")
    parser.add_argument("--min_delta_min", type=float, default=0.01, help="Minimum value for min_delta search range")
    parser.add_argument("--min_delta_max", type=float, default=0.5, help="Maximum value for min_delta search range")
    parser.add_argument("--min_delta_steps", type=int, default=50, help="Number of min_delta values to test")
    parser.add_argument("--max_length", type=int, default=1930, help="Maximum sequence length for tokenization")
    parser.add_argument("--batch_size", type=int, default=48, help="Batch size for delta calculation inference")
    parser.add_argument("--split", type=float, default=0.9)
    parser.add_argument("--strategy_configs_json", type=str, default=None, help="JSON string or path to JSON file with configurations")
    parser.add_argument("--heads", type=int, default=8, help="Number of pooling heads for multi-head attention pooling")
    parser.add_argument("--labelf", action="store_true")

    args = parser.parse_args()
    if args.labelf:
        global LABEL
        LABEL = "label_f"
        print("Using label_f for hard+soft labels.")
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer_path = args.model_path
    print(f"Loading tokenizer from: {tokenizer_path}")
    try:
        config_path = os.path.join(args.model_path, "custom_config.json")
        with open(config_path, "r") as f:
            model_config = json.load(f)
        base_model_name = model_config["model_name"]

        if "deberta" in base_model_name.lower():
            tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=False)
        else:
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    except Exception as e:
        print(f"Error loading tokenizer: {e}. Ensure tokenizer files are present and config is correct.")
        return

    print(f"Loading data from: {args.data_path}")
    try:
        with open(args.data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Data file not found at {args.data_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {args.data_path}")
        return

    if not isinstance(raw_data, list) or not raw_data:
        print("Error: Data should be a non-empty list of examples.")
        return

    split_idx = int(len(raw_data) * args.split)
    test_data = raw_data[split_idx:] 
    if not test_data:
        print("Error: Test data is empty after split/load.")
        return
    
    print(f"Number of test examples: {len(test_data)}")

    strategy_configs = None
    if args.strategy_configs_json:
        try:
            if os.path.exists(args.strategy_configs_json):
                with open(args.strategy_configs_json, 'r') as f:
                    strategy_configs = json.load(f)
            else:
                strategy_configs = json.loads(args.strategy_configs_json)
            print(f"Loaded strategy configurations: {strategy_configs}")
        except json.JSONDecodeError:
            print(f"Warning: Could not parse strategy_configs_json. Using default parameters. Value: {args.strategy_configs_json}")
        except Exception as e:
            print(f"Warning: Error loading strategy_configs_json: {e}. Using default strategy parameters.")

    print(f"\nStarting model evaluation with strategy and min_delta search...")
    print(f"Available strategies: loss_aware, dynamic, hierarchical, adaptive, margin, percentile")
    print(f"Min delta range: {args.min_delta_min} to {args.min_delta_max} ({args.min_delta_steps} steps)")
    print(f"Number of pooling heads: {args.heads}")
    
    evaluation_results = evaluate_model_strategy_search(
        test_data=test_data,
        model_class=TextProbNet, 
        model_path=args.model_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        min_delta_range=(args.min_delta_min, args.min_delta_max),
        min_delta_steps=args.min_delta_steps,
        batch_size=args.batch_size,
        strategy_configs=strategy_configs,
        num_pooling_heads=args.heads
    )

    metrics_path = os.path.join(args.output_dir, "full_analysis_results.json")
    try:
        # Custom JSON encoder to handle numpy floats if they appear
        class NpEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                if isinstance(obj, np.floating):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super(NpEncoder, self).default(obj)

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(evaluation_results, f, indent=2, cls=NpEncoder)

        print(f"\nFull analysis results saved to: {metrics_path}")
        
    except IOError as e:
        print(f"Error saving results to {metrics_path}: {e}")
        
        
if __name__ == "__main__":
    main()
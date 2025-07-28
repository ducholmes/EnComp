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
import pickle
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# Import only the needed strategies
from infer_m3_b import (
    DynamicThresholdStrategy, 
    HierarchicalStrategy,
    BaseInferenceStrategy
)
from infer_m3_a import (
    AdaptiveThresholdStrategy,
    MarginBasedStrategy,
    InferenceStrategy,
    NormAbsAdaptiveThreshStrategy,
)
from tqdm import tqdm
from model3 import TextProbNet
LABEL = "label"

# Helper function to get strategy instances (only for the four strategies)
def get_strategy_instance(strategy_name: str, strategy_specific_kwargs: Optional[Dict] = None) -> Any:
    strategy_specific_kwargs = strategy_specific_kwargs or {}
    
    # Strategies from infer_m3_b.py
    if strategy_name == "dynamic":
        return DynamicThresholdStrategy(**strategy_specific_kwargs)
    elif strategy_name == "hierarchical":
        return HierarchicalStrategy(**strategy_specific_kwargs)
    
    # Strategies from infer_m3_a.py
    elif strategy_name == "adaptive":
        return AdaptiveThresholdStrategy(**strategy_specific_kwargs)
    elif strategy_name == "margin":
        return MarginBasedStrategy(**strategy_specific_kwargs)
    elif strategy_name == "norm_adaptive":
        return NormAbsAdaptiveThreshStrategy(**strategy_specific_kwargs)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

def load_deltas_from_pickle(scores_in: str) -> List[Dict[str, Any]]:
    """
    Load pre-computed deltas from a pickle file.
    """
    print(f"Loading pre-computed deltas from: {scores_in}")
    try:
        with open(scores_in, 'rb') as f:
            deltas_data = pickle.load(f)
        print(f"Successfully loaded {len(deltas_data)} examples with pre-computed deltas")
        return deltas_data
    except FileNotFoundError:
        print(f"Error: Pickle file not found at {scores_in}")
        raise
    except Exception as e:
        print(f"Error loading pickle file: {e}")
        raise

def save_deltas_to_pickle(deltas_data: List[Dict[str, Any]], scores_in: str) -> None:
    """
    Save computed deltas to a pickle file for future reuse.
    """
    print(f"Saving deltas to pickle file: {scores_in}")
    try:
        os.makedirs(os.path.dirname(scores_in), exist_ok=True)
        with open(scores_in, 'wb') as f:
            pickle.dump(deltas_data, f)
        print(f"Successfully saved deltas for {len(deltas_data)} examples")
    except Exception as e:
        print(f"Error saving pickle file: {e}")
        raise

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

            # Add contexts with each sentence removed (for s_i)
            for sent_idx in range(n_sentences):
                sentence_to_remove = sentence_texts[sent_idx]
                temp_full_context = str(full_context_txt)
                
                # Remove ALL occurrences instead of just the first one
                ctx_minus_i = temp_full_context.replace(sentence_to_remove, "")
                ctx_minus_i = ctx_minus_i.strip()
                
                # Fallback remains the same
                if ctx_minus_i == temp_full_context:  # Nothing was removed
                    ctx_minus_i = " ".join([s_text for idx, s_text in enumerate(sentence_texts) if idx != sent_idx]).strip()
                
                all_texts_to_tokenize.append((question, ctx_minus_i if ctx_minus_i else full_context_txt))
                batch_map.append((item_idx_in_batch, sent_idx + 1))
        
        if not all_texts_to_tokenize:
            for item_idx_in_batch, data_example in enumerate(batch_data):
                 results_with_deltas.append({
                    "original_data": data_example,
                    "deltas": {},
                    "n_sentences": 0,
                    "p0": -float('inf')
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
                    "n_sentences": n_sents,
                    "p0": -float('inf')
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
            p0_score = -float('inf')

            if n_sentences > 0:
                s0 = output_scores.get((item_idx_in_batch, 0))
                if s0 is None:
                    print(f"Warning: Missing s0 for an example in batch. ID: {data_example.get('id', 'N/A')}")
                    for sent_idx in range(n_sentences):
                        deltas[sent_idx] = -float('inf') 
                else:
                    p0_score = s0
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
                "n_sentences": n_sentences,
                "p0": p0_score
            })
            
    return results_with_deltas


def evaluate_model_strategy_search(
    all_examples_with_deltas: List[Dict[str, Any]],
    min_delta_range: Tuple[float, float] = (0.01, 0.35),
    min_delta_steps: int = 10,
    strategy_configs: Optional[Dict[str, Dict]] = None,
) -> Dict[str, Any]:
    """
    Evaluate strategies using pre-computed deltas by searching for the best
    inference strategy and min_delta combination among predefined options from both modules.
    """
    strategy_configs = strategy_configs or {}

    # Strategy and Min Delta Search Phase
    print("\n--- Starting Strategy and Min Delta Search ---")
    
    # Only include the four specified strategies
    strategies_to_evaluate = [
        # From infer_m3_b.py
        "dynamic", "hierarchical",
        # From infer_m3_a.py  
        "adaptive", "margin", "norm_adaptive",
    ]
    
    # Generate min_delta values to test
    min_delta_values = np.linspace(min_delta_range[0], min_delta_range[1], min_delta_steps).tolist()
    print(f"Testing {len(min_delta_values)} min_delta values: {[f'{v:.3f}' for v in min_delta_values]}")

    best_f1_score = -1.0
    best_strategy_name = None
    best_min_delta = None
    best_metrics = {}
    all_combinations_results = {}
    strategy_timing_data = {}  # New dictionary to store timing information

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
        total_processing_time = 0.0  # Initialize timing counter for this strategy
        total_examples_processed = 0  # Track number of examples processed
        
        for min_delta in min_delta_values:
            combination_count += 1
            print(f"\n[{combination_count}/{total_combinations}] Evaluating {strategy_name} with min_delta={min_delta:.3f}")
            
            current_true_labels = []
            current_predicted_labels = []
            
            # Reset timing for each min_delta value
            strategy_processing_time = 0.0
            examples_processed = 0

            for example_with_deltas in all_examples_with_deltas:
                if "error" in example_with_deltas:
                    continue

                original_example = example_with_deltas["original_data"]
                deltas = example_with_deltas["deltas"]
                n_sentences = example_with_deltas["n_sentences"]
                p0 = example_with_deltas.get("p0", -float('inf')) # Get p0 score

                if not deltas and n_sentences > 0:
                     predicted_labels_list = ["no"] * n_sentences
                elif n_sentences == 0:
                    predicted_labels_list = []
                else:
                    # Create context info for enhanced strategies (infer_m3_b)
                    context_info = {
                        'n_sentences': n_sentences,
                        'example_index': original_example.get("id", "N/A"), 
                        'question_length': len(original_example.get("question", "").split()),
                        'context_length': len(original_example.get("full_context", "").split()),
                    }
                    
                    # Measure time for strategy prediction
                    start_time = time.time()
                    
                    # Call predict_critical_sentences with appropriate parameters
                    if hasattr(inference_strategy, 'predict_critical_sentences'):
                        try:
                            if strategy_name == "norm_adaptive":
                                predicted_labels_list = inference_strategy.predict_critical_sentences(
                                    deltas=deltas,
                                    p0=p0,
                                    min_positive_delta=min_delta
                                )
                            # Try with context_info first (for infer_m3_b strategies)
                            elif strategy_name in ["dynamic", "hierarchical"]:
                                predicted_labels_list = inference_strategy.predict_critical_sentences(
                                    deltas=deltas, 
                                    min_positive_delta=min_delta,
                                    context_info=context_info
                                )
                            else:
                                # Fallback for other infer_m3_a strategies that don't accept context_info
                                predicted_labels_list = inference_strategy.predict_critical_sentences(
                                    deltas=deltas, 
                                    min_positive_delta=min_delta
                                )
                        except TypeError as e:
                            print(f"Warning: TypeError calling predict_critical_sentences for {strategy_name}. {e}")
                            predicted_labels_list = ["no"] * n_sentences
                    else:
                        predicted_labels_list = ["no"] * n_sentences
                    
                    # Calculate elapsed time
                    elapsed_time = time.time() - start_time
                    strategy_processing_time += elapsed_time
                    examples_processed += 1

                sentences_data = original_example.get("sentences", [])
                for sent_idx, s_data_original in enumerate(sentences_data):
                    true_label_text = s_data_original.get(LABEL, "no")
                    true_label_int = 1 if true_label_text == "yes" else 0
                    current_true_labels.append(true_label_int)

                    pred_label_text = predicted_labels_list[sent_idx] if sent_idx < len(predicted_labels_list) else "no"
                    pred_label_int = 1 if pred_label_text == "yes" else 0
                    current_predicted_labels.append(pred_label_int)

            # Add timing data for this strategy
            if examples_processed > 0:
                total_processing_time += strategy_processing_time
                total_examples_processed += examples_processed
            
            # Calculate metrics for current combination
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

        # Calculate and store average processing time for this strategy
        if total_examples_processed > 0:
            avg_time_per_example = total_processing_time / total_examples_processed
            strategy_timing_data[strategy_name] = {
                "total_time": total_processing_time,
                "examples_processed": total_examples_processed,
                "avg_time_per_example": avg_time_per_example
            }
            print(f"\nStrategy {strategy_name} average processing time: {avg_time_per_example:.6f} seconds per example")

    print("\n--- Search Complete ---")
    print(f"Best combination: {best_strategy_name} with min_delta={best_min_delta:.3f}")
    print(f"Best metrics: F1={best_metrics.get('f1', 0):.4f}, P={best_metrics.get('precision', 0):.4f}, R={best_metrics.get('recall', 0):.4f}, Acc={best_metrics.get('accuracy', 0):.4f}")
    
    # Print timing information
    print("\n--- Strategy Timing Information ---")
    for strategy_name, timing_info in strategy_timing_data.items():
        print(f"{strategy_name}: {timing_info['avg_time_per_example']:.6f} seconds per example")

    final_results = {
        "best_strategy_name": best_strategy_name,
        "best_min_delta": best_min_delta,
        "best_metrics": best_metrics,
        "all_combinations_results": all_combinations_results,
        "strategy_timing_data": strategy_timing_data,  # Add timing data to results
        "search_parameters": {
            "min_delta_range": min_delta_range,
            "min_delta_steps": min_delta_steps,
            "strategies_evaluated": strategies_to_evaluate
        }
    }
    return final_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate sentence importance model with strategy and min_delta search (Single GPU version)")
    
    # Model and data paths (either use these or pickle file)
    parser.add_argument("--model_path", type=str, help="Path to the model checkpoint directory")
    parser.add_argument("--data_path", type=str, help="Path to the input JSON data file")
    
    # Pickle file option (alternative to model_path + data_path)
    parser.add_argument("--scores_in", type=str, help="Path to pickle file with pre-computed deltas")
    
    # Output and pickle save options
    parser.add_argument("--output_dir", type=str, default="./results_search", help="Directory to save results")
    parser.add_argument("--scores_out", type=str, help="Path to save computed deltas as pickle file")
    
    # Search parameters
    parser.add_argument("--min_delta_min", type=float, default=0.000, help="Minimum value for min_delta search range")
    parser.add_argument("--min_delta_max", type=float, default=0.500, help="Maximum value for min_delta search range")
    parser.add_argument("--min_delta_steps", type=int, default=51, help="Number of min_delta values to test")
    
    # Model parameters
    parser.add_argument("--max_length", type=int, default=2048, help="Maximum sequence length for tokenization")
    parser.add_argument("--batch_size", type=int, default=48, help="Batch size for delta calculation inference")
    parser.add_argument("--split", type=float, default=0.9)
    parser.add_argument("--strategy_configs_json", type=str, default=None, help="JSON string or path to JSON file with configurations")
    parser.add_argument("--heads", type=int, default=8, help="Number of pooling heads for multi-head attention pooling")
    parser.add_argument("--labelf", action="store_true")

    args = parser.parse_args()
    
    # Validate input arguments
    if not args.scores_in and (not args.model_path or not args.data_path):
        parser.error("Either --scores_in OR both --model_path and --data_path must be provided")
    
    if args.scores_in and (args.model_path or args.data_path):
        print("Warning: Both scores_in and model_path/data_path provided. Using scores_in and ignoring model inference.")
    
    if args.labelf:
        global LABEL
        LABEL = "label_f"
        print("Using label_f for hard+soft labels.")
    
    os.makedirs(args.output_dir, exist_ok=True)

    # Load strategy configurations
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

    # Path 1: Load pre-computed deltas from pickle file
    if args.scores_in:
        print("=== Using Pre-computed Deltas from Pickle File ===")
        all_examples_with_deltas = load_deltas_from_pickle(args.scores_in)
        
    # Path 2: Compute deltas from model and data
    else:
        print("=== Computing Deltas from Model and Data ===")
        
        # Load tokenizer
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

        # Load data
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

        # Load model
        print(f"Loading model from: {args.model_path}")
        try:
            model = TextProbNet.from_pretrained(args.model_path, num_pooling_heads=args.heads)
            model_arch_name = model.__class__.__name__
            print(f"Model loaded successfully: {model_arch_name} with {args.heads} pooling heads")
        except Exception as e:
            print(f"Error: Could not load model from {args.model_path}. {e}")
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
            test_data, model, tokenizer, device, args.max_length, args.batch_size, model_arch_name
        )
        
        # Clean up model after delta calculation
        del model
        if torch.cuda.is_available(): 
            torch.cuda.empty_cache()
        print("Delta calculation complete.")
        
        # Save deltas to pickle file if requested
        if args.scores_out:
            save_deltas_to_pickle(all_examples_with_deltas, args.scores_out)

    # Strategy evaluation phase (common for both paths)
    print(f"\nStarting strategy and min_delta search...")
    print(f"Available strategies: dynamic, hierarchical, adaptive, margin, norm_adaptive")
    print(f"Min delta range: {args.min_delta_min} to {args.min_delta_max} ({args.min_delta_steps} steps)")
    
    evaluation_results = evaluate_model_strategy_search(
        all_examples_with_deltas=all_examples_with_deltas,
        min_delta_range=(args.min_delta_min, args.min_delta_max),
        min_delta_steps=args.min_delta_steps,
        strategy_configs=strategy_configs
    )

    # Save results
    metrics_path = os.path.join(args.output_dir, "strategy_min_delta_search_results.json")
    try:
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(evaluation_results, f, indent=2)
        print(f"\nSearch results saved to: {metrics_path}")
        if evaluation_results.get("best_strategy_name"):
            print(f"Best strategy: {evaluation_results['best_strategy_name']}")
            print(f"Best min_delta: {evaluation_results['best_min_delta']:.3f}")
            print(f"Best metrics: {evaluation_results['best_metrics']}")
        else:
            print("No best combination determined.")
            
    except IOError as e:
        print(f"Error saving results to {metrics_path}: {e}")
        
        
if __name__ == "__main__":
    main()
import torch
import torch.nn as nn
from torch.amp import autocast
from transformers import AutoTokenizer
import json
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import os, sys
import argparse
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from concurrent.futures import ProcessPoolExecutor
import torch.multiprocessing as mp

# Import strategies from both inference modules
from infer_m3_b import (
    LossAwareStrategy, 
    MultiScaleStrategy, 
    DynamicThresholdStrategy, 
    HierarchicalStrategy, 
    BaseInferenceStrategy
)
from infer_m3_a import (
    AdaptiveThresholdStrategy,
    MarginBasedStrategy,
    EnsembleStrategy,
    PercentileStrategy,
    InferenceStrategy
)
from tqdm import tqdm
from model3 import TextProbNet

# Helper function to get strategy instances from both modules
def get_strategy_instance(strategy_name: str, strategy_specific_kwargs: Optional[Dict] = None) -> Any:
    strategy_specific_kwargs = strategy_specific_kwargs or {}
    
    # Strategies from infer_m3_b.py
    if strategy_name == "loss_aware":
        return LossAwareStrategy(**strategy_specific_kwargs)
    elif strategy_name == "multi_scale":
        return MultiScaleStrategy(**strategy_specific_kwargs)
    elif strategy_name == "dynamic":
        return DynamicThresholdStrategy(**strategy_specific_kwargs)
    elif strategy_name == "hierarchical":
        return HierarchicalStrategy(**strategy_specific_kwargs)
    
    # Strategies from infer_m3_a.py
    elif strategy_name == "adaptive":
        return AdaptiveThresholdStrategy(**strategy_specific_kwargs)
    elif strategy_name == "margin":
        return MarginBasedStrategy(**strategy_specific_kwargs)
    elif strategy_name == "ensemble":
        return EnsembleStrategy(**strategy_specific_kwargs)
    elif strategy_name == "percentile":
        return PercentileStrategy(**strategy_specific_kwargs)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

def calculate_deltas_for_subset(
    data_subset: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int = 4,
    model_arch_name: str = "default"
) -> List[Dict[str, Any]]:
    """
    Calculates score deltas for a subset of the data on a specified device.
    This function performs the model inference to get s0 and s_i scores.
    Returns a list of dictionaries, each containing 'original_data', 'deltas', and 'n_sentences'.
    """
    results_with_deltas = []
    model.to(device)
    model.eval()

    for i in tqdm(
        range(0, len(data_subset), batch_size),
        desc=f"Calculating deltas on {device}",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    ):
        batch_data = data_subset[i : i + batch_size]
        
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

def calculate_deltas_for_subset_with_loading(
    data_subset: List[Dict[str, Any]],
    model_path: str,
    model_class: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int = 4,
    num_pooling_heads: int = 8,
) -> List[Dict[str, Any]]:
    """
    Loads the model and then calculates deltas for a subset of data.
    For multiprocessing where model loading happens in the worker.
    """
    try:
        model = model_class.from_pretrained(model_path, num_pooling_heads=num_pooling_heads)
        model_arch_name = model.__class__.__name__
        print(f"Model loaded successfully in worker for device {device}")
    except Exception as e:
        print(f"Error loading model in worker for device {device}: {e}")
        return [{"original_data": ex, "deltas": {}, "n_sentences": len(ex.get("sentences", [])), "error": str(e)} for ex in data_subset]

    results = calculate_deltas_for_subset(
        data_subset, model, tokenizer, device, max_length, batch_size, model_arch_name
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results

def calculate_deltas_for_subset_with_loading_enhanced(
    data_subset: List[Dict[str, Any]],
    model_path: str,
    model_class: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int = 4,
    num_pooling_heads: int = 8,
) -> List[Dict[str, Any]]:
    """
    Enhanced version that accepts num_pooling_heads parameter.
    Loads the model and then calculates deltas for a subset of data.
    For multiprocessing where model loading happens in the worker.
    """
    try:
        model = model_class.from_pretrained(model_path, num_pooling_heads=num_pooling_heads)
        model_arch_name = model.__class__.__name__
        print(f"Model loaded successfully in worker for device {device} with {num_pooling_heads} pooling heads")
    except Exception as e:
        print(f"Error loading model in worker for device {device}: {e}")
        return [{"original_data": ex, "deltas": {}, "n_sentences": len(ex.get("sentences", [])), "error": str(e)} for ex in data_subset]

    results = calculate_deltas_for_subset(
        data_subset, model, tokenizer, device, max_length, batch_size, model_arch_name
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results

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
    inference strategy and min_delta combination among predefined options from both modules.
    """
    num_gpus = torch.cuda.device_count()
    all_examples_with_deltas: List[Dict[str, Any]] = []
    strategy_configs = strategy_configs or {}

    model_instance_for_name = model_class.from_pretrained(model_path, num_pooling_heads=num_pooling_heads)
    model_arch_name = model_instance_for_name.__class__.__name__
    del model_instance_for_name
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Delta calculation phase
    if num_gpus == 0:
        print("No GPUs detected. Running on CPU.")
        device = torch.device("cpu")
        try:
            model = model_class.from_pretrained(model_path, num_pooling_heads=num_pooling_heads)
        except Exception as e:
            print(f"Error: Could not load model from {model_path} on CPU. {e}")
            raise e
        all_examples_with_deltas = calculate_deltas_for_subset(
            test_data, model, tokenizer, device, max_length, batch_size, model_arch_name
        )
        del model
    elif num_gpus == 1:
        print("One GPU detected. Running on cuda:0.")
        device = torch.device("cuda:0")
        try:
            model = model_class.from_pretrained(model_path, num_pooling_heads=num_pooling_heads)
        except Exception as e:
            print(f"Error: Could not load model from {model_path}. {e}")
            raise e
        all_examples_with_deltas = calculate_deltas_for_subset(
            test_data, model, tokenizer, device, max_length, batch_size, model_arch_name
        )
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    else:
        print(f"{num_gpus} GPUs detected. Using ProcessPoolExecutor for delta calculation.")
        num_processes = min(num_gpus, len(test_data))
        if num_processes == 0:
             all_examples_with_deltas = []
        else:
            chunk_size = len(test_data) // num_processes
            data_chunks = [test_data[i:i + chunk_size] for i in range(0, len(test_data), chunk_size)]
            
            futures = []
            with ProcessPoolExecutor(max_workers=num_processes) as executor:
                print(f"Submitting {len(data_chunks)} chunks to process pool...")
                for i, data_chunk in enumerate(data_chunks):
                    if not data_chunk: continue
                    device = torch.device(f"cuda:{i % num_gpus}")
                    futures.append(executor.submit(
                        calculate_deltas_for_subset_with_loading_enhanced,
                        data_chunk, model_path, model_class, tokenizer, device, 
                        max_length, batch_size, num_pooling_heads
                    ))
                
                print("Waiting for delta calculation results from process pool...")
                for future in tqdm(futures, desc="Processing Chunks", unit="chunk"):
                    all_examples_with_deltas.extend(future.result())
            print("Delta calculation complete.")

    # Strategy and Min Delta Search Phase
    print("\n--- Starting Strategy and Min Delta Search ---")
    
    # Define all strategies to test from both modules
    strategies_to_evaluate = [
        # From infer_m3_b.py
        "loss_aware", "multi_scale", "dynamic", "hierarchical",
        # From infer_m3_a.py  
        "adaptive", "margin", "ensemble", "percentile"
    ]
    
    # Generate min_delta values to test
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
                if "error" in example_with_deltas:
                    continue

                original_example = example_with_deltas["original_data"]
                deltas = example_with_deltas["deltas"]
                n_sentences = example_with_deltas["n_sentences"]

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
                    
                    # Call predict_critical_sentences with appropriate parameters
                    # Both BaseInferenceStrategy and InferenceStrategy have similar interfaces
                    if hasattr(inference_strategy, 'predict_critical_sentences'):
                        try:
                            # Try with context_info first (for infer_m3_b strategies)
                            predicted_labels_list = inference_strategy.predict_critical_sentences(
                                deltas=deltas, 
                                min_positive_delta=min_delta,
                                context_info=context_info
                            )
                        except TypeError:
                            # Fallback for infer_m3_a strategies that don't accept context_info
                            predicted_labels_list = inference_strategy.predict_critical_sentences(
                                deltas=deltas, 
                                min_positive_delta=min_delta
                            )
                    else:
                        predicted_labels_list = ["no"] * n_sentences

                sentences_data = original_example.get("sentences", [])
                for sent_idx, s_data_original in enumerate(sentences_data):
                    true_label_text = s_data_original.get("label", "no")
                    true_label_int = 1 if true_label_text == "yes" else 0
                    current_true_labels.append(true_label_int)

                    pred_label_text = predicted_labels_list[sent_idx] if sent_idx < len(predicted_labels_list) else "no"
                    pred_label_int = 1 if pred_label_text == "yes" else 0
                    current_predicted_labels.append(pred_label_int)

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

    print("\n--- Search Complete ---")
    print(f"Best combination: {best_strategy_name} with min_delta={best_min_delta:.3f}")
    print(f"Best metrics: F1={best_metrics.get('f1', 0):.4f}, P={best_metrics.get('precision', 0):.4f}, R={best_metrics.get('recall', 0):.4f}, Acc={best_metrics.get('accuracy', 0):.4f}")

    final_results = {
        "best_strategy_name": best_strategy_name,
        "best_min_delta": best_min_delta,
        "best_metrics": best_metrics,
        "all_combinations_results": all_combinations_results,
        "search_parameters": {
            "min_delta_range": min_delta_range,
            "min_delta_steps": min_delta_steps,
            "strategies_evaluated": strategies_to_evaluate
        }
    }
    return final_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate sentence importance model with strategy and min_delta search")
    parser.add_argument("model_path", type=str, help="Path to the model checkpoint directory")
    parser.add_argument("data_path", type=str, help="Path to the input JSON data file")
    parser.add_argument("--output_dir", type=str, default="./results_search", help="Directory to save results")
    parser.add_argument("--min_delta_min", type=float, default=0.01, help="Minimum value for min_delta search range")
    parser.add_argument("--min_delta_max", type=float, default=0.35, help="Maximum value for min_delta search range")
    parser.add_argument("--min_delta_steps", type=int, default=35, help="Number of min_delta values to test")
    parser.add_argument("--max_length", type=int, default=1930, help="Maximum sequence length for tokenization")
    parser.add_argument("--batch_size", type=int, default=36, help="Batch size for delta calculation inference")
    parser.add_argument("--split", type=float, default=0.9)
    parser.add_argument("--strategy_configs_json", type=str, default=None, help="JSON string or path to JSON file with configurations")
    parser.add_argument("--heads", type=int, default=8, help="Number of pooling heads for multi-head attention pooling")

    args = parser.parse_args()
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
    print(f"Available strategies: loss_aware, multi_scale, dynamic, hierarchical, adaptive, margin, ensemble, percentile")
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
    try:
        if mp.get_start_method(allow_none=True) != 'spawn':
             mp.set_start_method('spawn', force=True)
        print("Multiprocessing start method set to 'spawn'.")
    except RuntimeError as e:
        print(f"Info: Could not set multiprocessing start method (it might be already set or in an incompatible environment): {e}")
    except AttributeError:
        print("Info: mp.get_start_method not available on this platform. Defaulting.")

    main()
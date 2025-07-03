import torch
import torch.nn as nn
from torch.amp import autocast
from transformers import AutoTokenizer
import json
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import os, sys
import argparse
import pickle
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from tqdm import tqdm
from model3 import TextProbNet

# Import only doc-first strategy from infer_m3_a
from infer_m3_a import DocFirstInferenceStrategy, AdaptiveThresholdStrategy
LABEL = "label"


def calculate_deltas_and_p0_scores(
    data_subset: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int = 4,
) -> List[Dict[str, Any]]:
    """
    Calculates score deltas and p0 scores for a subset of the data on a specified device.
    This function performs the model inference to get s0 and s_i scores, plus p0 for doc-first.
    Returns a list of dictionaries, each containing 'original_data', 'deltas', 'p0', and 'n_sentences'.
    """
    results_with_deltas = []
    model.to(device)
    model.eval()

    for i in tqdm(
        range(0, len(data_subset), batch_size),
        desc=f"Calculating deltas and p0 scores on {device}",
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

            # Always add the full context (for p0 and s0)
            all_texts_to_tokenize.append((question, full_context_txt))
            batch_map.append((item_idx_in_batch, 0))

            if n_sentences == 0:
                continue

            # Add contexts with each sentence removed (for s_i)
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
                    "p0": 0.0,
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
                    "p0": 0.0,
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
            p0 = output_scores.get((item_idx_in_batch, 0), 0.0)  # p0 is s0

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
                "p0": p0,
                "n_sentences": n_sentences
            })
            
    return results_with_deltas


def evaluate_docfirst_strategy_search(
    all_examples_with_deltas: List[Dict[str, Any]],
    t_doc_range: Tuple[float, float] = (0.1, 0.8),
    t_doc_step: float = 0.05,
    min_delta_range: Tuple[float, float] = (0.01, 0.4),
    min_delta_step: float = 0.01,
    t_rescue_delta_range: Tuple[float, float] = (0.05, 0.35),
    t_rescue_delta_step: float = 0.05,
) -> Dict[str, Any]:
    """
    Evaluate the model using doc-first strategy with hyperparameter search for T_doc, min_positive_delta, and T_rescue_delta.
    This function now takes pre-calculated deltas and p0 scores.
    """
    print("Delta and p0 calculation complete. Starting search...")

    # Generate parameter values to test
    t_doc_values = np.arange(t_doc_range[0], t_doc_range[1] + t_doc_step, t_doc_step).tolist()
    min_delta_values = np.arange(min_delta_range[0], min_delta_range[1] + min_delta_step, min_delta_step).tolist()
    t_rescue_delta_values = np.arange(t_rescue_delta_range[0], t_rescue_delta_range[1] + t_rescue_delta_step, t_rescue_delta_step).tolist()
    
    print(f"Testing {len(t_doc_values)} T_doc values: {[f'{v:.2f}' for v in t_doc_values[:5]]}...")
    print(f"Testing {len(min_delta_values)} min_delta values: {[f'{v:.2f}' for v in min_delta_values[:5]]}...")
    print(f"Testing {len(t_rescue_delta_values)} T_rescue_delta values: {[f'{v:.2f}' for v in t_rescue_delta_values[:5]]}...")

    # Hyperparameter Search Phase
    print("\n--- Starting Doc-First Strategy Hyperparameter Search ---")
    
    best_f1_score = -1.0
    best_t_doc = None
    best_min_delta = None
    best_t_rescue_delta = None
    best_metrics = {}
    
    # Track best (F1+Recall)/2 combination
    best_f1_recall_avg_score = -1.0
    best_f1_recall_avg_t_doc = None
    best_f1_recall_avg_min_delta = None
    best_f1_recall_avg_t_rescue_delta = None
    best_f1_recall_avg_metrics = {}
    
    all_combinations_results = {}

    total_combinations = len(t_doc_values) * len(min_delta_values) * len(t_rescue_delta_values)
    print(f"Total combinations to evaluate: {total_combinations}")

    combination_count = 0
    for t_doc in t_doc_values:
        all_combinations_results[t_doc] = {}
        
        for min_delta in min_delta_values:
            all_combinations_results[t_doc][min_delta] = {}
            
            for t_rescue_delta in t_rescue_delta_values:
                combination_count += 1
                print(f"\n[{combination_count}/{total_combinations}] Evaluating T_doc={t_doc:.2f}, min_delta={min_delta:.2f}, T_rescue_delta={t_rescue_delta:.2f}")
                
                # Create doc-first strategy with current parameters
                base_strategy = AdaptiveThresholdStrategy(
                    min_delta_threshold=min_delta, 
                    use_gap_detection=True
                )
                inference_strategy = DocFirstInferenceStrategy(
                    base_strategy=base_strategy,
                    T_doc=t_doc,
                    T_rescue_delta=t_rescue_delta,
                )
                
                current_true_labels = []
                current_predicted_labels = []

                for example_with_deltas in all_examples_with_deltas:
                    if "error" in example_with_deltas:
                        continue

                    original_example = example_with_deltas["original_data"]
                    deltas = example_with_deltas["deltas"]
                    p0 = example_with_deltas["p0"]
                    n_sentences = example_with_deltas["n_sentences"]

                    if not deltas and n_sentences > 0:
                        predicted_labels_list = ["no"] * n_sentences
                    elif n_sentences == 0:
                        predicted_labels_list = []
                    else:
                        # Use doc-first strategy
                        predicted_labels_list = inference_strategy.predict_critical_sentences(
                            deltas=deltas, 
                            p0=p0,
                            min_positive_delta=min_delta
                        )

                    sentences_data = original_example.get("sentences", [])
                    for sent_idx, s_data_original in enumerate(sentences_data):
                        true_label_text = s_data_original.get(LABEL, "no")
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
                
                all_combinations_results[t_doc][min_delta][t_rescue_delta] = metrics
                print(f"F1: {metrics['f1']:.4f}, P: {metrics['precision']:.4f}, R: {metrics['recall']:.4f}, Acc: {metrics['accuracy']:.4f}")

                # Track best F1 (existing logic)
                if metrics.get("f1", 0.0) > best_f1_score:
                    best_f1_score = metrics["f1"]
                    best_t_doc = t_doc
                    best_min_delta = min_delta
                    best_t_rescue_delta = t_rescue_delta
                    best_metrics = metrics

                # Track best (F1+Recall)/2 (new logic)
                f1_recall_avg = (metrics.get("f1", 0.0) + metrics.get("recall", 0.0)) / 2.0
                if f1_recall_avg > best_f1_recall_avg_score:
                    best_f1_recall_avg_score = f1_recall_avg
                    best_f1_recall_avg_t_doc = t_doc
                    best_f1_recall_avg_min_delta = min_delta
                    best_f1_recall_avg_t_rescue_delta = t_rescue_delta
                    best_f1_recall_avg_metrics = metrics

    print("\n--- Search Complete ---")
    print(f"Best F1 combination: T_doc={best_t_doc:.2f}, min_delta={best_min_delta:.2f}, T_rescue_delta={best_t_rescue_delta:.2f}")
    print(f"Best F1 metrics: F1={best_metrics.get('f1', 0):.4f}, P={best_metrics.get('precision', 0):.4f}, R={best_metrics.get('recall', 0):.4f}, Acc={best_metrics.get('accuracy', 0):.4f}")
    
    print(f"\nBest (F1+Recall)/2 combination: T_doc={best_f1_recall_avg_t_doc:.2f}, min_delta={best_f1_recall_avg_min_delta:.2f}, T_rescue_delta={best_f1_recall_avg_t_rescue_delta:.2f}")
    print(f"Best (F1+Recall)/2 score: {best_f1_recall_avg_score:.4f}")
    print(f"Best (F1+Recall)/2 metrics: F1={best_f1_recall_avg_metrics.get('f1', 0):.4f}, P={best_f1_recall_avg_metrics.get('precision', 0):.4f}, R={best_f1_recall_avg_metrics.get('recall', 0):.4f}, Acc={best_f1_recall_avg_metrics.get('accuracy', 0):.4f}")

    # Add sentence count range analysis using the best F1 parameters (keeping existing logic)
    sentence_count_ranges = [(3, 10), (11, 20), (21, 40), (41, float('inf'))]
    performance_by_sentence_count = analyze_performance_by_sentence_count(
        all_examples_with_deltas=all_examples_with_deltas,
        best_t_doc=best_t_doc,
        best_min_delta=best_min_delta,
        best_t_rescue_delta=best_t_rescue_delta,
        sentence_count_ranges=sentence_count_ranges
    )

    final_results = {
        "best_t_doc": best_t_doc,
        "best_min_delta": best_min_delta,
        "best_t_rescue_delta": best_t_rescue_delta,
        "best_metrics": best_metrics,
        "best_f1_recall_avg_t_doc": best_f1_recall_avg_t_doc,
        "best_f1_recall_avg_min_delta": best_f1_recall_avg_min_delta,
        "best_f1_recall_avg_t_rescue_delta": best_f1_recall_avg_t_rescue_delta,
        "best_f1_recall_avg_score": best_f1_recall_avg_score,
        "best_f1_recall_avg_metrics": best_f1_recall_avg_metrics,
        "all_combinations_results": all_combinations_results,
        "performance_by_sentence_count": performance_by_sentence_count,
        "search_parameters": {
            "t_doc_range": t_doc_range,
            "t_doc_step": t_doc_step,
            "min_delta_range": min_delta_range,
            "min_delta_step": min_delta_step,
            "t_rescue_delta_range": t_rescue_delta_range,
            "t_rescue_delta_step": t_rescue_delta_step,
            "strategy": "doc_first"
        }
    }
    return final_results


def analyze_performance_by_sentence_count(
    all_examples_with_deltas: List[Dict[str, Any]],
    best_t_doc: float,
    best_min_delta: float,
    best_t_rescue_delta: float,
    sentence_count_ranges: List[Tuple[int, int]] = [(3, 10), (11, 20), (21, 40), (41, float('inf'))]
) -> Dict[str, Any]:
    """
    Analyze performance of the best strategy across different sentence count ranges.
    """
    print("\n--- Analyzing Performance by Sentence Count ---")
    
    # Create the best strategy with the optimal parameters
    base_strategy = AdaptiveThresholdStrategy(
        min_delta_threshold=best_min_delta, 
        use_gap_detection=True
    )
    inference_strategy = DocFirstInferenceStrategy(
        base_strategy=base_strategy,
        T_doc=best_t_doc,
        T_rescue_delta=best_t_rescue_delta,
    )
    
    results_by_range = {}
    
    for min_count, max_count in sentence_count_ranges:
        range_name = f"{min_count}-{max_count if max_count != float('inf') else '+'}"
        print(f"\nAnalyzing examples with {range_name} sentences...")
        
        current_true_labels = []
        current_predicted_labels = []
        examples_in_range = 0
        
        for example_with_deltas in all_examples_with_deltas:
            if "error" in example_with_deltas:
                continue
                
            n_sentences = example_with_deltas["n_sentences"]
            
            # Skip examples outside the current range
            if n_sentences < min_count or n_sentences > max_count:
                continue
                
            examples_in_range += 1
            original_example = example_with_deltas["original_data"]
            deltas = example_with_deltas["deltas"]
            p0 = example_with_deltas["p0"]
            
            if not deltas and n_sentences > 0:
                predicted_labels_list = ["no"] * n_sentences
            elif n_sentences == 0:
                predicted_labels_list = []
            else:
                # Use the best doc-first strategy
                predicted_labels_list = inference_strategy.predict_critical_sentences(
                    deltas=deltas, 
                    p0=p0,
                    min_positive_delta=best_min_delta
                )
            
            sentences_data = original_example.get("sentences", [])
            for sent_idx, s_data_original in enumerate(sentences_data):
                true_label_text = s_data_original.get(LABEL, "no")
                true_label_int = 1 if true_label_text == "yes" else 0
                current_true_labels.append(true_label_int)

                pred_label_text = predicted_labels_list[sent_idx] if sent_idx < len(predicted_labels_list) else "no"
                pred_label_int = 1 if pred_label_text == "yes" else 0
                current_predicted_labels.append(pred_label_int)
        
        # Calculate metrics for current range
        if not current_true_labels:
            metrics = {
                "accuracy": 0.0, 
                "precision": 0.0, 
                "recall": 0.0, 
                "f1": 0.0, 
                "examples_count": 0,
                "sentences_count": 0
            }
        else:
            metrics = {
                "accuracy": accuracy_score(current_true_labels, current_predicted_labels),
                "precision": precision_score(current_true_labels, current_predicted_labels, zero_division=0),
                "recall": recall_score(current_true_labels, current_predicted_labels, zero_division=0),
                "f1": f1_score(current_true_labels, current_predicted_labels, zero_division=0),
                "examples_count": examples_in_range,
                "sentences_count": len(current_true_labels)
            }
        
        results_by_range[range_name] = metrics
        print(f"Examples: {metrics['examples_count']}, Sentences: {metrics['sentences_count']}")
        print(f"F1: {metrics['f1']:.4f}, P: {metrics['precision']:.4f}, R: {metrics['recall']:.4f}, Acc: {metrics['accuracy']:.4f}")
    
    return results_by_range


def main():
    parser = argparse.ArgumentParser(description="Evaluate sentence importance model with doc-first strategy hyperparameter search")
    # --- Mode Arguments ---
    parser.add_argument("--scores_in", type=str, default=None, help="Path to a .pkl file with pre-computed scores. Skips model inference.")
    parser.add_argument("--scores_out", type=str, default=None, help="Path to save computed scores to a .pkl file.")
    
    # --- Original Arguments (now optional if scores_input_path is provided) ---
    parser.add_argument("--model_path", type=str, help="Path to the model checkpoint directory")
    parser.add_argument("--data_path", type=str, help="Path to the input JSON data file")

    # --- Search and Execution Arguments ---
    parser.add_argument("--output_dir", type=str, default="./results_search", help="Directory to save results")
    parser.add_argument("--t_doc_min", type=float, default=0.4, help="Minimum value for T_doc search range")
    parser.add_argument("--t_doc_max", type=float, default=0.6, help="Maximum value for T_doc search range")
    parser.add_argument("--t_doc_step", type=float, default=0.01, help="Step size for T_doc search")
    parser.add_argument("--min_delta_min", type=float, default=0.01, help="Minimum value for min_delta search range")
    parser.add_argument("--min_delta_max", type=float, default=0.5, help="Maximum value for min_delta search range")
    parser.add_argument("--min_delta_step", type=float, default=0.01, help="Step size for min_delta search")
    parser.add_argument("--t_rescue_delta_min", type=float, default=0.05, help="Minimum value for T_rescue_delta search range")
    parser.add_argument("--t_rescue_delta_max", type=float, default=0.35, help="Maximum value for T_rescue_delta search range")
    parser.add_argument("--t_rescue_delta_step", type=float, default=0.05, help="Step size for T_rescue_delta search")
    parser.add_argument("--max_length", type=int, default=1930, help="Maximum sequence length for tokenization")
    parser.add_argument("--batch_size", type=int, default=48, help="Batch size for delta calculation inference")
    parser.add_argument("--split", type=float, default=0.9, help="Train/test split ratio")
    parser.add_argument("--heads", type=int, default=8, help="Number of pooling heads for multi-head attention pooling")
    parser.add_argument("--labelf", action="store_true")

    args = parser.parse_args()
    if args.labelf:
        global LABEL
        LABEL = "label_f"
        print("Using label_f for hard+soft labels.")
        
    os.makedirs(args.output_dir, exist_ok=True)
    all_examples_with_deltas = None

    # --- Mode 1: Load pre-computed scores ---
    if args.scores_in:
        print(f"Loading pre-computed scores from: {args.scores_in}")
        if not os.path.exists(args.scores_in):
            print(f"Error: Scores file not found at {args.scores_in}")
            return
        try:
            with open(args.scores_in, "rb") as f:
                all_examples_with_deltas = pickle.load(f)
            print(f"Successfully loaded {len(all_examples_with_deltas)} examples with scores.")
        except (pickle.UnpicklingError, IOError) as e:
            print(f"Error loading pickle file: {e}")
            return
            
    # --- Mode 2: Run model inference to compute scores ---
    else:
        print("No pre-computed scores file provided. Running model inference...")
        if not args.model_path or not args.data_path:
            parser.error("--model_path and --data_path are required when --scores_input_path is not provided.")

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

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

        # Split data
        split_idx = int(len(raw_data) * args.split)
        test_data = raw_data[split_idx:] 
        if not test_data:
            print("Error: Test data is empty after split/load.")
            return
        print(f"Number of test examples: {len(test_data)}")

        # Load model
        try:
            model = TextProbNet.from_pretrained(args.model_path, num_pooling_heads=args.heads)
            model_arch_name = model.__class__.__name__
            print(f"Model loaded successfully: {model_arch_name}")
        except Exception as e:
            print(f"Error: Could not load model from {args.model_path}. {e}")
            raise e

        # Calculate deltas and p0 scores for all examples
        print("Calculating deltas and p0 scores...")
        all_examples_with_deltas = calculate_deltas_and_p0_scores(
            test_data, model, tokenizer, device, args.max_length, args.batch_size
        )
        
        # Clean up model from memory
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Save scores to file if path is provided
        if args.scores_out:
            print(f"Saving computed scores to: {args.scores_out}")
            try:
                with open(args.scores_out, "wb") as f:
                    pickle.dump(all_examples_with_deltas, f)
                print("Scores saved successfully.")
            except (pickle.PicklingError, IOError) as e:
                print(f"Error saving scores to pickle file: {e}")

    # --- Run Evaluation ---
    if not all_examples_with_deltas:
        print("Error: No data with scores available to run evaluation.")
        return

    print(f"\nStarting doc-first strategy hyperparameter search...")
    print(f"T_doc range: {args.t_doc_min} to {args.t_doc_max} (step {args.t_doc_step})")
    print(f"Min delta range: {args.min_delta_min} to {args.min_delta_max} (step {args.min_delta_step})")
    print(f"T_rescue_delta range: {args.t_rescue_delta_min} to {args.t_rescue_delta_max} (step {args.t_rescue_delta_step})")
    
    evaluation_results = evaluate_docfirst_strategy_search(
        all_examples_with_deltas=all_examples_with_deltas,
        t_doc_range=(args.t_doc_min, args.t_doc_max),
        t_doc_step=args.t_doc_step,
        min_delta_range=(args.min_delta_min, args.min_delta_max),
        min_delta_step=args.min_delta_step,
        t_rescue_delta_range=(args.t_rescue_delta_min, args.t_rescue_delta_max),
        t_rescue_delta_step=args.t_rescue_delta_step,
    )

    # --- Save Results ---
    metrics_path = os.path.join(args.output_dir, "docfirst_hyperparameter_search_results.json")
    try:
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(evaluation_results, f, indent=2)
        print(f"\nSearch results saved to: {metrics_path}")
        if evaluation_results.get("best_t_doc") is not None:
            print(f"Best F1 - T_doc: {evaluation_results['best_t_doc']:.2f}, min_delta: {evaluation_results['best_min_delta']:.2f}, T_rescue_delta: {evaluation_results['best_t_rescue_delta']:.2f}")
            print(f"Best F1 metrics: {evaluation_results['best_metrics']}")
            
            print(f"\nBest (F1+Recall)/2 - T_doc: {evaluation_results['best_f1_recall_avg_t_doc']:.2f}, min_delta: {evaluation_results['best_f1_recall_avg_min_delta']:.2f}, T_rescue_delta: {evaluation_results['best_f1_recall_avg_t_rescue_delta']:.2f}")
            print(f"Best (F1+Recall)/2 score: {evaluation_results['best_f1_recall_avg_score']:.4f}")
            print(f"Best (F1+Recall)/2 metrics: {evaluation_results['best_f1_recall_avg_metrics']}")
            
            # Print the sentence count analysis results
            print("\n=== Performance Analysis by Sentence Count ===")
            perf_by_count = evaluation_results.get("performance_by_sentence_count", {})
            for range_name, metrics in perf_by_count.items():
                print(f"\nSentence Range: {range_name}")
                print(f"Examples: {metrics.get('examples_count', 0)}, Sentences: {metrics.get('sentences_count', 0)}")
                print(f"F1: {metrics.get('f1', 0):.4f}, P: {metrics.get('precision', 0):.4f}, R: {metrics.get('recall', 0):.4f}, Acc: {metrics.get('accuracy', 0):.4f}")
        else:
            print("No best combination determined.")
            
    except IOError as e:
        print(f"Error saving results to {metrics_path}: {e}")


if __name__ == "__main__":
    main()
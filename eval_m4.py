import torch
import torch.nn as nn
from torch.amp import autocast
from transformers import AutoTokenizer
import json
from typing import Dict, Any, List
import numpy as np
import os, sys
import argparse
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from concurrent.futures import ProcessPoolExecutor
import torch.multiprocessing as mp
import gc

from infer_m3_a import run_inference  # Updated import for new inference module
from tqdm import tqdm
from model4 import GemmaTextProbNet, get_gemma_tokenizer

def evaluate_subset(
    test_data: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    delta_percentile_threshold: float,
    min_positive_delta: float,
    batch_size: int,
    strategy: str = "percentile",
    strategy_kwargs: dict = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate a subset of the test data on a specified device using batch processing.
    """
    processed_examples = []
    cfg = model.bert.config
    cfg.output_hidden_states = False
    cfg.output_attentions  = False
    cfg.use_cache          = False
    
    model.eval()
    strategy_kwargs = strategy_kwargs or {}

    for i in tqdm(
        range(0, len(test_data), batch_size),
        desc=f"Processing on {device} in batches",
        unit="batch",
        leave=True,
        dynamic_ncols=True,
        file=sys.stdout,
    ):
        batch_data = test_data[i : i + batch_size]
        
        # Process batch with explicit memory management
        with torch.inference_mode(), autocast(device_type='cuda', dtype=torch.bfloat16):
            batch_results = run_inference(
                data_examples=batch_data,
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_length=max_length,
                strategy=strategy,
                delta_percentile_threshold=delta_percentile_threshold,
                min_positive_delta=min_positive_delta,
                **strategy_kwargs,
            )
        
        # Deep copy results to detach from any tensor references
        batch_results_clean = []
        for result in batch_results:
            # Convert any remaining tensors to plain Python types
            clean_result = {}
            for key, value in result.items():
                if torch.is_tensor(value):
                    clean_result[key] = value.detach().cpu().half()
                elif isinstance(value, list):
                    clean_list = []
                    for item in value:
                        if isinstance(item, dict):
                            clean_item = {}
                            for k, v in item.items():
                                if torch.is_tensor(v):
                                    clean_item[k] = v.detach().cpu().half()
                                else:
                                    clean_item[k] = v
                            clean_list.append(clean_item)
                        else:
                            clean_list.append(item)
                    clean_result[key] = clean_list
                else:
                    clean_result[key] = value
            batch_results_clean.append(clean_result)
        
        processed_examples.extend(batch_results_clean)
        
        # Explicit cleanup after each batch
        del batch_results, batch_results_clean, batch_data
        gc.collect()
    
    return processed_examples

def evaluate_subset_with_loading(
    test_data: List[Dict[str, Any]],
    model_path: str,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    delta_percentile_threshold: float,
    min_positive_delta: float,
    batch_size: int,
    strategy: str = "percentile",
    strategy_kwargs: dict = None,
) -> List[Dict[str, Any]]:
    """
    Loads the model and evaluates a subset of the test data on a specified device.
    Designed for use in multiprocessing scenarios where models must be loaded
    within the worker process.
    """
    
    try:
        model = GemmaTextProbNet.from_pretrained(model_path, low_cpu_mem_usage=True)
        print(f"GemmaTextProbNet loaded successfully in worker for device {device}")
    except FileNotFoundError as e:
        print(f"Error in worker: Model file or custom_config.json not found in {model_path}. {e}")
        return []
    except Exception as e:
        print(f"Error loading GemmaTextProbNet in worker for device {device}: {e}")
        return []

    processed_examples = []
    model.to(device, dtype=torch.bfloat16)
    cfg = model.bert.config
    cfg.output_hidden_states = False
    cfg.output_attentions  = False
    cfg.use_cache          = False
    model.eval()
    strategy_kwargs = strategy_kwargs or {}

    for i in tqdm(
        range(0, len(test_data), batch_size),
        desc=f"Processing on {device} in batches",
        unit="batch",
        leave=True,
        dynamic_ncols=True,
        file=sys.stdout,
    ):
        batch_data = test_data[i : i + batch_size]
        
        # Process batch with explicit memory management
        with torch.inference_mode(), autocast(device_type='cuda', dtype=torch.bfloat16):
            batch_results = run_inference(
                data_examples=batch_data,
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_length=max_length,
                strategy=strategy,
                delta_percentile_threshold=delta_percentile_threshold,
                min_positive_delta=min_positive_delta,
                **strategy_kwargs,
            )
        
        # Deep copy results to detach from any tensor references
        batch_results_clean = []
        for result in batch_results:
            # Convert any remaining tensors to plain Python types
            clean_result = {}
            for key, value in result.items():
                if torch.is_tensor(value):
                    clean_result[key] = value.detach().cpu().half()
                elif isinstance(value, list):
                    clean_list = []
                    for item in value:
                        if isinstance(item, dict):
                            clean_item = {}
                            for k, v in item.items():
                                if torch.is_tensor(v):
                                    clean_item[k] = v.detach().cpu().tolist() if v.numel() > 1 else v.item()
                                else:
                                    clean_item[k] = v
                            clean_list.append(clean_item)
                        else:
                            clean_list.append(item)
                    clean_result[key] = clean_list
                else:
                    clean_result[key] = value
            batch_results_clean.append(clean_result)
        
        processed_examples.extend(batch_results_clean)
        
        # Explicit cleanup after each batch
        del batch_results, batch_results_clean, batch_data
        gc.collect()

    # Final cleanup
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    return processed_examples

def evaluate_model(
    test_data: List[Dict[str, Any]],
    model_class: nn.Module,
    model_path: str,
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    delta_percentile_threshold: float = 90.0,
    min_positive_delta: float = 0.0,
    output_predictions_path: str = None,
    batch_size: int = 1,  # Reduced further for memory safety
    strategy: str = "percentile",
    strategy_kwargs: dict = None,
) -> Dict[str, float]:
    """
    Evaluate the model on the test data using batching, adapting to available GPUs,
    loading the model using GemmaTextProbNet.from_pretrained for robustness.
    """
    num_gpus = torch.cuda.device_count()
    processed_examples = []
    strategy_kwargs = strategy_kwargs or {}

    if num_gpus == 1:
        print("One GPU detected. Running on cuda:0.")
        device = torch.device("cuda:0")
        
        try:
            model = model_class.from_pretrained(model_path, low_cpu_mem_usage=True)
            print(f"GemmaTextProbNet loaded successfully from {model_path}")
        except FileNotFoundError as e:
            print(f"Error: Model file or custom_config.json not found in {model_path}. {e}")
            raise e

        model.to(device, dtype=torch.bfloat16)
        cfg = model.bert.config
        cfg.output_hidden_states = False
        cfg.output_attentions  = False
        cfg.use_cache          = False
        model.eval()

        processed_examples = evaluate_subset(
            test_data=test_data,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            delta_percentile_threshold=delta_percentile_threshold,
            min_positive_delta=min_positive_delta,
            batch_size=batch_size,
            strategy=strategy,
            strategy_kwargs=strategy_kwargs,
        )
        
        # Cleanup main model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
    else:
        print(f"{num_gpus} GPUs detected. Using ProcessPoolExecutor with batching.")
        mid_index = len(test_data) // 2
        test_data_part1 = test_data[:mid_index]
        test_data_part2 = test_data[mid_index:]

        device1 = torch.device("cuda:0")
        device2 = torch.device("cuda:1")

        with ProcessPoolExecutor(max_workers=2) as executor:
            print("Submitting tasks to process pool...")
            future1 = executor.submit(
                evaluate_subset_with_loading,
                test_data_part1,
                model_path,
                tokenizer,
                device1,
                max_length,
                delta_percentile_threshold,
                min_positive_delta,
                batch_size,
                strategy,
                strategy_kwargs,
            )
            future2 = executor.submit(
                evaluate_subset_with_loading,
                test_data_part2,
                model_path,
                tokenizer,
                device2,
                max_length,
                delta_percentile_threshold,
                min_positive_delta,
                batch_size,
                strategy,
                strategy_kwargs,
            )
            print("Waiting for results from process pool...")
            processed_examples_part1 = future1.result()
            processed_examples_part2 = future2.result()
            print("Results received.")

        processed_examples = processed_examples_part1 + processed_examples_part2
        
        # Cleanup
        del processed_examples_part1, processed_examples_part2
        gc.collect()

    all_true_labels = []
    all_predicted_labels = []

    for result in processed_examples:
        if "sentences" in result and isinstance(result["sentences"], list):
            for sentence in result["sentences"]:
                if "label" in sentence and "predicted" in sentence:
                    true_label = 1 if sentence["label"] == "yes" else 0
                    pred_label = 1 if sentence["predicted"] == "yes" else 0
                    all_true_labels.append(true_label)
                    all_predicted_labels.append(pred_label)
                else:
                    print(f"Warning: Sentence missing 'label' or 'predicted' key in example: {result.get('question', 'N/A')}")
        else:
            print(f"Warning: Example missing 'sentences' key or it is not a list: {result.get('question', 'N/A')}")

    if output_predictions_path:
        try:
            with open(output_predictions_path, "w", encoding="utf-8") as f:
                json.dump(processed_examples, f, indent=2)
            print(f"Saved predictions to {output_predictions_path}")
        except IOError as e:
            print(f"Error saving predictions to {output_predictions_path}: {e}")

    # Cleanup processed examples after extracting labels
    del processed_examples
    gc.collect()

    metrics = {}

    if not all_true_labels:
        print("Warning: No labels found for metric calculation.")
        metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "error": "No labels for calculation"}
    elif len(set(all_true_labels)) <= 1 and len(set(all_predicted_labels)) <= 1 and all_true_labels[0] == all_predicted_labels[0]:
        metrics["accuracy"] = accuracy_score(all_true_labels, all_predicted_labels)
        metrics["precision"] = precision_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)
        metrics["recall"] = recall_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)
        metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)
        if metrics["precision"] is None and all_true_labels and all_predicted_labels and all_true_labels[0] == all_predicted_labels[0]:
            if all_true_labels[0] == 1:
                metrics["precision"] = 1.0
                metrics["recall"] = 1.0
                metrics["f1"] = 1.0
            else:
                metrics["precision"] = 0.0
                metrics["recall"] = 0.0
                metrics["f1"] = 0.0
        elif metrics["precision"] is None and all_true_labels and all_predicted_labels and all_true_labels[0] != all_predicted_labels[0]:
            metrics["precision"] = 0.0
            metrics["recall"] = 0.0
            metrics["f1"] = 0.0
        print("Warning: Metrics calculated for a scenario with limited label diversity.")
    else:
        metrics["accuracy"] = accuracy_score(all_true_labels, all_predicted_labels)
        metrics["precision"] = precision_score(all_true_labels, all_predicted_labels, zero_division=0)
        metrics["recall"] = recall_score(all_true_labels, all_predicted_labels, zero_division=0)
        metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, zero_division=0)

    if all_true_labels and all_predicted_labels:
        try:
            unique_labels = sorted(list(set(all_true_labels + all_predicted_labels)))
            if len(unique_labels) < 2 and all_true_labels[0] == all_predicted_labels[0]:
                if unique_labels[0] == 1:
                    tp = len(all_true_labels)
                    fp, tn, fn = 0, 0, 0
                else:
                    tn = len(all_true_labels)
                    tp, fp, fn = 0, 0, 0
            elif len(unique_labels) < 2 and all_true_labels[0] != all_predicted_labels[0]:
                if all_true_labels[0] == 1:
                    fn = len(all_true_labels)
                    tp, fp, tn = 0, 0, 0
                else:
                    fp = len(all_true_labels)
                    tp, fn, tn = 0, 0, 0
            else:
                cm = confusion_matrix(all_true_labels, all_predicted_labels, labels=[0, 1])
                if cm.size == 4:
                    tn, fp, fn, tp = cm.ravel()
                elif cm.size == 1:
                    if all_true_labels[0] == 0:
                        tn = cm[0][0]
                        tp, fp, fn = 0, 0, 0
                    else:
                        tp = cm[0][0]
                        tn, fp, fn = 0, 0, 0
                elif cm.size == 2:
                    tn = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 0 and p == 0)
                    fp = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 0 and p == 1)
                    fn = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 1 and p == 0)
                    tp = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 1 and p == 1)
                else:
                    print(f"Warning: Unexpected confusion matrix shape: {cm.shape}. Cannot calculate TP/FP/TN/FN.")
                    tn, fp, fn, tp = 0, 0, 0, 0

            metrics["true_positives"] = int(tp)
            metrics["false_positives"] = int(fp)
            metrics["true_negatives"] = int(tn)
            metrics["false_negatives"] = int(fn)
        except Exception as e:
            print(f"Error calculating confusion matrix components: {e}")
            metrics["true_positives"] = 'Error'
            metrics["false_positives"] = 'Error'
            metrics["true_negatives"] = 'Error'
            metrics["false_negatives"] = 'Error'

    metrics["total_sentences_processed_for_metrics"] = len(all_true_labels)
    if len(all_true_labels) > 0:
        metrics["positive_sentences_in_truth"] = sum(all_true_labels)
        metrics["negative_sentences_in_truth"] = len(all_true_labels) - sum(all_true_labels)

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate Gemma-based sentence importance model")
    parser.add_argument("model_path", type=str, help="Path to the model checkpoint directory")
    parser.add_argument("data_path", type=str, help="Path to the input JSON data file")
    parser.add_argument("--output", type=str, default="./results", help="Directory to save results and predictions")
    parser.add_argument("--p_threshold", type=float, default=50.0, help="Percentile threshold for delta scores (for percentile strategy)")
    parser.add_argument("--min_delta", type=float, default=0.01, help="Minimum positive delta required")
    parser.add_argument("--max_length", type=int, default=1930)
    parser.add_argument("--split", type=float, default=0.9, help="Train/test split ratio")
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--strategy", type=str, default="percentile", choices=["percentile", "adaptive", "margin", "ensemble"])
    parser.add_argument("--adaptive_min_delta", type=float, default=0.15, help="Min delta threshold for adaptive strategy")
    parser.add_argument("--adaptive_gap", action="store_true", help="Enable gap detection for adaptive strategy")
    parser.add_argument("--margin_m1", type=float, default=0.5, help="m1 for margin strategy")
    parser.add_argument("--margin_m2", type=float, default=0.3, help="m2 for margin strategy")
    parser.add_argument("--margin_m3", type=float, default=0.1, help="m3 for margin strategy")
    parser.add_argument("--gemma_model", type=str, default="google/gemma-3-1b-pt", help="Gemma model name to use for tokenizer")

    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    # Use the get_gemma_tokenizer function for proper tokenizer setup
    print(f"Loading Gemma tokenizer for model: {args.gemma_model}")
    try:
        tokenizer = get_gemma_tokenizer(args.gemma_model)
        print(f"Gemma tokenizer loaded successfully. Pad token: {tokenizer.pad_token}")
    except Exception as e:
        print(f"Error loading Gemma tokenizer: {e}")
        print("Falling back to loading tokenizer from model path...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                print("Set pad_token to eos_token for tokenizer")
        except Exception as e2:
            print(f"Error loading tokenizer from model path: {e2}")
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
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    if not isinstance(raw_data, list) or not raw_data:
        print("Error: Data should be a non-empty list of examples.")
        return

    split_idx = int(len(raw_data) * args.split)
    if split_idx == len(raw_data) and len(raw_data) > 0:
        split_idx = len(raw_data) - 1

    if split_idx <= 0 and len(raw_data) > 0:
        test_data = raw_data
        train_data = []
        print("Warning: Split resulted in no training data. Using all data for testing.")
    elif split_idx >= len(raw_data):
        train_data = raw_data
        test_data = []
        print("Warning: Split resulted in no testing data.")
    else:
        train_data = raw_data[:split_idx]
        test_data = raw_data[split_idx:]

    # test_data.sort(
    #     key=lambda ex: len(
    #         tokenizer.encode(
    #             ex.get("question", "") or ex.get("context", ""),
    #             add_special_tokens=False,
    #         )
    #     ),
    #     reverse=True,
    # )

    print(f"Data split: {len(train_data)} train, {len(test_data)} test examples.")

    if not test_data:
        print("No test data to evaluate. Exiting.")
        return

    print("\nEvaluating GemmaTextProbNet model on test data...")
    print("Using bfloat16 precision for memory efficiency...")

    # Prepare strategy-specific kwargs
    strategy_kwargs = {}
    if args.strategy == "adaptive":
        strategy_kwargs["min_delta_threshold"] = args.adaptive_min_delta
        strategy_kwargs["use_gap_detection"] = args.adaptive_gap
    elif args.strategy == "margin":
        strategy_kwargs["m1"] = args.margin_m1
        strategy_kwargs["m2"] = args.margin_m2
        strategy_kwargs["m3"] = args.margin_m3

    metrics = evaluate_model(
        test_data=test_data,
        model_class=GemmaTextProbNet,
        model_path=args.model_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        delta_percentile_threshold=args.p_threshold,
        min_positive_delta=args.min_delta,
        output_predictions_path=None,
        batch_size=args.batch_size,
        strategy=args.strategy,
        strategy_kwargs=strategy_kwargs,
    )

    metrics_path = os.path.join(args.output, "metrics.json")
    try:
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nDetailed metrics saved to: {metrics_path}")
    except IOError as e:
        print(f"Error saving metrics to {metrics_path}: {e}")

    print("\n" + "=" * 50)
    print("GEMMA MODEL EVALUATION RESULTS")
    print("=" * 50)
    if "error" in metrics:
        print(f"An error occurred during metric calculation: {metrics['error']}")
    else:
        print(f"Accuracy:  {metrics.get('accuracy', 0.0):.4f}")
        print(f"Precision: {metrics.get('precision', 0.0):.4f}")
        print(f"Recall:    {metrics.get('recall', 0.0):.4f}")
        print(f"F1 Score:  {metrics.get('f1', 0.0):.4f}")
        print("-" * 50)
        if "true_positives" in metrics:
            print("Confusion Matrix:")
            print(f"True Positives:  {metrics.get('true_positives', 'N/A')}")
            print(f"False Positives: {metrics.get('false_positives', 'N/A')}")
            print(f"True Negatives:  {metrics.get('true_negatives', 'N/A')}")
            print(f"False Negatives: {metrics.get('false_negatives', 'N/A')}")
            print("-" * 50)
            print("Dataset Statistics (from processed labels for metrics):")
            print(f"Total sentences processed for metrics: {metrics.get('total_sentences_processed_for_metrics', 'N/A')}")
            if metrics.get('total_sentences_processed_for_metrics', 0) > 0:
                positive_in_truth = metrics.get('positive_sentences_in_truth', 0)
                total_processed = metrics.get('total_sentences_processed_for_metrics', 1)
                negative_in_truth = metrics.get('negative_sentences_in_truth', 0)
                positive_percentage_str = f"{(positive_in_truth/total_processed):.2%}" if total_processed > 0 else "N/A"
                print(f"Positive sentences in truth:  {positive_in_truth} ({positive_percentage_str})")
                negative_percentage_str = f"{(negative_in_truth/total_processed):.2%}" if total_processed > 0 else "N/A"
                print(f"Negative sentences in truth:  {negative_in_truth} ({negative_percentage_str})")

if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
        print("Multiprocessing start method set to 'spawn'.")
    except RuntimeError as e:
        print(f"Could not set multiprocessing start method: {e}.")
    main()

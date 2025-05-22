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
# torch.set_float32_matmul_precision('high')

from infer_m3 import run_inference # Import the updated run_inference
from tqdm import tqdm
from model3 import TextProbNet # Ensure model3.py is accessible

def evaluate_subset(
    test_data: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    delta_percentile_threshold: float,
    min_positive_delta: float,
    batch_size: int, # Added batch_size parameter
) -> List[Dict[str, Any]]:
    """
    Evaluate a subset of the test data on a specified device using batch processing.
    """
    processed_examples = []
    model.to(device, dtype=torch.bfloat16) # Ensure model is on the correct device
    model.eval()

    # Process data in batches
    for i in tqdm(range(0, len(test_data), batch_size), desc=f"Processing on {device} in batches", unit="batch", leave=True, dynamic_ncols=True, file=sys.stdout):
        batch_data = test_data[i : i + batch_size]

        # Call the batched run_inference function
        with autocast(device_type='cuda', dtype=torch.bfloat16):
            batch_results = run_inference(
                data_examples=batch_data, # Pass the batch
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_length=max_length,
                delta_percentile_threshold=delta_percentile_threshold,
                min_positive_delta=min_positive_delta,
            )
        processed_examples.extend(batch_results) # Extend with the list of results from the batch

    return processed_examples

# This helper function is needed for the multiprocessing scenario
# to load the model within the worker process.
def evaluate_subset_with_loading(
    test_data: List[Dict[str, Any]],
    model_path: str, # Pass path instead of model instance
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    delta_percentile_threshold: float,
    min_positive_delta: float,
    batch_size: int,
) -> List[Dict[str, Any]]:
    """
    Loads the model and evaluates a subset of the test data on a specified device.
    Designed for use in multiprocessing scenarios where models must be loaded
    within the worker process.
    """
    try:
        # Load the model using from_pretrained
        model = TextProbNet.from_pretrained(model_path)
        print(f"Model loaded successfully in worker for device {device}")
    except FileNotFoundError as e:
        print(f"Error in worker: Model file or custom_config.json not found in {model_path}. {e}")
        return [] # Return empty list or handle error appropriately
    except Exception as e:
        print(f"Error loading model in worker for device {device}: {e}")
        return []


    processed_examples = []
    model.to(device) # Ensure model is on the correct device
    model.eval()

    # Process data in batches
    for i in tqdm(range(0, len(test_data), batch_size), desc=f"Processing on {device} in batches", unit="batch", leave=True, dynamic_ncols=True, file=sys.stdout):
        batch_data = test_data[i : i + batch_size]

        # Call the batched run_inference function
        batch_results = run_inference(
            data_examples=batch_data, # Pass the batch
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            delta_percentile_threshold=delta_percentile_threshold,
            min_positive_delta=min_positive_delta,
        )
        processed_examples.extend(batch_results) # Extend with the list of results from the batch

    # Explicitly delete model to free GPU memory in worker process if needed
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    return processed_examples


def evaluate_model(
    test_data: List[Dict[str, Any]],
    model_class: nn.Module, # model_class is still TextProbNet
    model_path: str,
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    delta_percentile_threshold: float = 90.0,
    min_positive_delta: float = 0.0,
    output_predictions_path: str = None,
    batch_size: int = 4, # Added batch_size parameter with a default
) -> Dict[str, float]:
    """
    Evaluate the model on the test data using batching, adapting to available GPUs,
    loading the model using TextProbNet.from_pretrained for robustness.
    """
    num_gpus = torch.cuda.device_count()
    processed_examples = []

    if num_gpus == 1:
        print("One GPU detected. Running on cuda:0.")
        device = torch.device("cuda:0")

        try:
            # Load the model using from_pretrained
            model = model_class.from_pretrained(model_path)
            print(f"Model loaded successfully from {model_path}")
        except FileNotFoundError as e:
             print(f"Error: Model file or custom_config.json not found in {model_path}. {e}")
             raise e # Re-raise the error

        model.to(device)
        model.eval()

        processed_examples = evaluate_subset(
            test_data=test_data,
            model=model, # Pass the loaded model instance
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            delta_percentile_threshold=delta_percentile_threshold,
            min_positive_delta=min_positive_delta,
            batch_size=batch_size, # Pass batch_size
        )

    else: # num_gpus >= 2
        # This multiprocessing section is updated to pass model_path
        # and have workers load the model using from_pretrained.
        print(f"{num_gpus} GPUs detected. Using ProcessPoolExecutor with batching.")

        mid_index = len(test_data) // 2
        test_data_part1 = test_data[:mid_index]
        test_data_part2 = test_data[mid_index:]

        device1 = torch.device("cuda:0")
        device2 = torch.device("cuda:1")

        # Use evaluate_subset_with_loading for multiprocessing
        with ProcessPoolExecutor(max_workers=2) as executor:
            print("Submitting tasks to process pool...")
            future1 = executor.submit(
                evaluate_subset_with_loading, # Use the new helper function
                test_data_part1,
                model_path, # Pass model_path
                tokenizer,
                device1,
                max_length,
                delta_percentile_threshold,
                min_positive_delta,
                batch_size
            )
            future2 = executor.submit(
                evaluate_subset_with_loading, # Use the new helper function
                test_data_part2,
                model_path, # Pass model_path
                tokenizer,
                device2,
                max_length,
                delta_percentile_threshold,
                min_positive_delta,
                batch_size
            )

            print("Waiting for results from process pool...")
            # Handle potential exceptions from worker processes
            processed_examples_part1 = future1.result()
            processed_examples_part2 = future2.result()
            print("Results received.")

        processed_examples = processed_examples_part1 + processed_examples_part2


    all_true_labels = []
    all_predicted_labels = []

    for result in processed_examples:
        # Ensure 'sentences' key exists and is a list before iterating
        if "sentences" in result and isinstance(result["sentences"], list):
            for sentence in result["sentences"]:
                # Ensure 'label' and 'predicted' keys exist in the sentence dictionary
                if "label" in sentence and "predicted" in sentence:
                    true_label = 1 if sentence["label"] == "yes" else 0
                    pred_label = 1 if sentence["predicted"] == "yes" else 0

                    all_true_labels.append(true_label)
                    all_predicted_labels.append(pred_label)
                else:
                    # This warning remains, unrelated to model loading
                    print(f"Warning: Sentence missing 'label' or 'predicted' key in example: {result.get('question', 'N/A')}")
        else:
             # This warning remains, unrelated to model loading
             print(f"Warning: Example missing 'sentences' key or it is not a list: {result.get('question', 'N/A')}")


    if output_predictions_path:
        try:
            with open(output_predictions_path, "w", encoding="utf-8") as f:
                json.dump(processed_examples, f, indent=2)
            print(f"Saved predictions to {output_predictions_path}")
        except IOError as e:
            print(f"Error saving predictions to {output_predictions_path}: {e}")

    metrics = {}

    if not all_true_labels: # Check if any labels were collected
        print("Warning: No labels found for metric calculation.")
        metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "error": "No labels for calculation"}

    # Simplified metric calculation logic (remains unchanged)
    elif len(set(all_true_labels)) <= 1 and len(set(all_predicted_labels)) <= 1 and all_true_labels[0] == all_predicted_labels[0]:
         metrics["accuracy"] = accuracy_score(all_true_labels, all_predicted_labels)
         metrics["precision"] = precision_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)
         metrics["recall"] = recall_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)
         metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)

         # Manual adjustment for specific single-class perfect prediction case if average=None returns None
         if metrics["precision"] is None and all_true_labels and all_predicted_labels and all_true_labels[0] == all_predicted_labels[0]:
             if all_true_labels[0] == 1: # All are positive and predicted positive
                  metrics["precision"] = 1.0
                  metrics["recall"] = 1.0
                  metrics["f1"] = 1.0
             else: # All are negative and predicted negative
                  metrics["precision"] = 0.0 # Conventionally 0 when no positive predictions
                  metrics["recall"] = 0.0    # Conventionally 0 when no positive truths
                  metrics["f1"] = 0.0        # Conventionally 0
         elif metrics["precision"] is None and all_true_labels and all_predicted_labels and all_true_labels[0] != all_predicted_labels[0]:
              metrics["precision"] = 0.0
              metrics["recall"] = 0.0
              metrics["f1"] = 0.0

         print("Warning: Metrics calculated for a scenario with limited label diversity.")

    else:
        metrics["accuracy"] = accuracy_score(all_true_labels, all_predicted_labels)
        metrics["precision"] = precision_score(
            all_true_labels, all_predicted_labels, zero_division=0
        )
        metrics["recall"] = recall_score(
            all_true_labels, all_predicted_labels, zero_division=0
        )
        metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, zero_division=0)

    # Confusion matrix calculation (remains unchanged)
    if all_true_labels and all_predicted_labels:
        try:
            # Ensure labels covers both 0 and 1 if they exist in either list
            unique_labels = sorted(list(set(all_true_labels + all_predicted_labels)))
            # Handle cases where only one class is present in both true and predicted labels
            if len(unique_labels) < 2 and all_true_labels[0] == all_predicted_labels[0]:
                 if unique_labels[0] == 1: # All are 1
                     tp = len(all_true_labels)
                     fp, tn, fn = 0, 0, 0
                 else: # All are 0
                     tn = len(all_true_labels)
                     tp, fp, fn = 0, 0, 0
            elif len(unique_labels) < 2 and all_true_labels[0] != all_predicted_labels[0]:
                 if all_true_labels[0] == 1: # All true 1, all pred 0
                     fn = len(all_true_labels)
                     tp, fp, tn = 0, 0, 0
                 else: # All true 0, all pred 1
                     fp = len(all_true_labels)
                     tp, fn, tn = 0, 0, 0
            else:
                # Standard confusion matrix calculation for binary classification
                cm = confusion_matrix(all_true_labels, all_predicted_labels, labels=[0, 1])
                if cm.size == 4:
                    tn, fp, fn, tp = cm.ravel()
                elif cm.size == 1: # Handle edge case where only one prediction/truth value occurred
                     if all_true_labels[0] == 0: # Only 0s were true and predicted
                          tn = cm[0][0]
                          tp, fp, fn = 0,0,0
                     else: # Only 1s were true and predicted
                          tp = cm[0][0]
                          tn, fp, fn = 0,0,0
                elif cm.size == 2: # Handle cases where predictions or truths are all one class
                     if 0 in all_true_labels and 1 in all_predicted_labels: # All true 0, some predicted 1
                          tn = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 0 and p == 0)
                          fp = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 0 and p == 1)
                          fn = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 1 and p == 0)
                          tp = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 1 and p == 1)
                     elif 1 in all_true_labels and 0 in all_predicted_labels: # All true 1, some predicted 0
                          tn = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 0 and p == 0)
                          fp = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 0 and p == 1)
                          fn = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 1 and p == 0)
                          tp = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 1 and p == 1)
                     else:
                          tn, fp, fn, tp = 0,0,0,0
                else:
                     print(f"Warning: Unexpected confusion matrix shape: {cm.shape}. Cannot calculate TP/FP/TN/FN.")
                     tn, fp, fn, tp = 0,0,0,0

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

# The main function remains the same, as it calls evaluate_model
def main():
    parser = argparse.ArgumentParser(description="Evaluate sentence importance model with batching")
    parser.add_argument("model_path", type=str, help="Path to the model checkpoint directory")
    parser.add_argument("data_path", type=str, help="Path to the input JSON data file")
    parser.add_argument("--output", type=str, default="./results", help="Directory to save results and predictions")
    parser.add_argument("--p_threshold", type=float, default=50.0, help="Percentile threshold for delta scores")
    parser.add_argument("--min_delta", type=float, default=0.01, help="Minimum positive delta required")
    parser.add_argument("--max_length", type=int, default=1930, help="Maximum sequence length for tokenization")
    parser.add_argument("--split", type=float, default=0.9, help="Train/test split ratio")
    parser.add_argument("--batch_size", type=int, default=6, help="Batch size for inference") # Added batch_size argument

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    tokenizer_path = args.model_path
    print(f"Loading tokenizer from: {tokenizer_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    except Exception as e:
        print(f"Error loading tokenizer from {tokenizer_path}: {e}")
        print("Ensure the model_path contains tokenizer files")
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
    if split_idx == len(raw_data) and len(raw_data) > 0 :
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

    print(f"Data split: {len(train_data)} train, {len(test_data)} test examples.")

    if not test_data:
        print("No test data to evaluate. Exiting.")
        return

    print("\nEvaluating model on test data...")

    # evaluate_model now uses from_pretrained internally
    metrics = evaluate_model(
        test_data=test_data,
        model_class=TextProbNet, # Still pass the class reference
        model_path=args.model_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        delta_percentile_threshold=args.p_threshold,
        min_positive_delta=args.min_delta,
        output_predictions_path=None, # You can set a path here if you want to save predictions
        batch_size=args.batch_size, # Pass batch_size from arguments
    )

    metrics_path = os.path.join(args.output, "metrics.json")
    try:
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nDetailed metrics saved to: {metrics_path}")
    except IOError as e:
        print(f"Error saving metrics to {metrics_path}: {e}")

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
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
        # Setting start method for multiprocessing, needed for CUDA compatibility
        mp.set_start_method('spawn', force=True)
        print("Multiprocessing start method set to 'spawn'.")
    except RuntimeError as e:
        print(f"Could not set multiprocessing start method: {e}. If using CUDA with multiprocessing, this may cause issues.")

    main()
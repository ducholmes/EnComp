import torch
import torch.nn as nn
from transformers import AutoTokenizer
import json
from typing import Dict, Any, List
import numpy as np
import os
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

from infer_m3 import run_inference
from tqdm import tqdm
from model3 import TextProbNet

def evaluate_subset(
    test_data: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    delta_percentile_threshold: float,
    min_positive_delta: float,
) -> List[Dict[str, Any]]:
    """
    Evaluate a subset of the test data on a specified device.
    """
    processed_examples = []
    model.to(device)
    model.eval()

    for example in tqdm(test_data, desc=f"Processing on {device}", unit="example", leave=False):
        result = run_inference(
            data_example=example,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            delta_percentile_threshold=delta_percentile_threshold,
            min_positive_delta=min_positive_delta,
        )
        processed_examples.append(result)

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
) -> Dict[str, float]:
    """
    Evaluate the model on the test data, adapting to available GPUs.
    """
    num_gpus = torch.cuda.device_count()
    processed_examples = []

    model_weights_path = os.path.join(model_path, "pytorch_model.bin")
    if not os.path.exists(model_weights_path):
        raise FileNotFoundError(f"Model weights not found at {model_weights_path}")

    if num_gpus == 0:
        print("No GPUs detected. Running on CPU.")
        device = torch.device("cpu")

        model = model_class()
        model.load_state_dict(torch.load(model_weights_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()

        processed_examples = evaluate_subset(
            test_data=test_data,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            delta_percentile_threshold=delta_percentile_threshold,
            min_positive_delta=min_positive_delta,
        )

    elif num_gpus == 1:
        print("One GPU detected. Running on cuda:0.")
        device = torch.device("cuda:0")

        model = model_class()
        model.load_state_dict(torch.load(model_weights_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()

        processed_examples = evaluate_subset(
            test_data=test_data,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            delta_percentile_threshold=delta_percentile_threshold,
            min_positive_delta=min_positive_delta,
        )

    else: # num_gpus >= 2
        print(f"{num_gpus} GPUs detected. Using cuda:0 and cuda:1 for parallel processing.")

        mid_index = len(test_data) // 2
        test_data_part1 = test_data[:mid_index]
        test_data_part2 = test_data[mid_index:]

        device1 = torch.device("cuda:0")
        device2 = torch.device("cuda:1")

        model1 = model_class()
        model1.load_state_dict(torch.load(model_weights_path, map_location=device1, weights_only=True))

        model2 = model_class()
        model2.load_state_dict(torch.load(model_weights_path, map_location=device2, weights_only=True))

        with ProcessPoolExecutor(max_workers=2) as executor:
            print("Submitting tasks to process pool...")
            future1 = executor.submit(evaluate_subset, test_data_part1, model1, tokenizer, device1, max_length, delta_percentile_threshold, min_positive_delta)
            future2 = executor.submit(evaluate_subset, test_data_part2, model2, tokenizer, device2, max_length, delta_percentile_threshold, min_positive_delta)

            print("Waiting for results from process pool...")
            processed_examples_part1 = future1.result()
            processed_examples_part2 = future2.result()
            print("Results received.")

        processed_examples = processed_examples_part1 + processed_examples_part2

    all_true_labels = []
    all_predicted_labels = []

    for result in processed_examples:
        for sentence in result["sentences"]:
            true_label = 1 if sentence["label"] == "yes" else 0
            pred_label = 1 if sentence["predicted"] == "yes" else 0

            all_true_labels.append(true_label)
            all_predicted_labels.append(pred_label)

    if output_predictions_path:
        try:
            with open(output_predictions_path, "w", encoding="utf-8") as f:
                json.dump(processed_examples, f, indent=2)
            print(f"Saved predictions to {output_predictions_path}")
        except IOError as e:
            print(f"Error saving predictions to {output_predictions_path}: {e}")

    metrics = {}

    if not all_true_labels or not all_predicted_labels:
        print("Warning: No labels found for metric calculation.")
        metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "error": "No labels for calculation"}

    elif len(set(all_true_labels)) <= 1 and len(set(all_predicted_labels)) <= 1 and all_true_labels[0] == all_predicted_labels[0]:
        metrics["accuracy"] = accuracy_score(all_true_labels, all_predicted_labels)
        metrics["precision"] = precision_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)
        metrics["recall"] = recall_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)
        metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, zero_division=0, average='binary' if len(set(all_true_labels)) > 1 else None)
        if metrics["precision"] is None:
             metrics["precision"] = 1.0 if sum(all_predicted_labels) > 0 and all_true_labels[0] == 1 else 0.0
             metrics["recall"] = 1.0 if sum(all_true_labels) > 0 and all_predicted_labels[0] == 1 else 0.0
             metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, zero_division=0, pos_label=all_true_labels[0])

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

    if all_true_labels and all_predicted_labels:
        unique_labels = np.unique(all_true_labels + all_predicted_labels)
        if len(unique_labels) < 2:
            if 1 in unique_labels:
                tp = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 1 and p == 1)
                fp = 0
                tn = 0
                fn = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 1 and p == 0)
            elif 0 in unique_labels:
                tn = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 0 and p == 0)
                fp = sum(1 for t, p in zip(all_true_labels, all_predicted_labels) if t == 0 and p == 1)
                tp = 0
                fn = 0
            else:
                tn, fp, fn, tp = 0,0,0,0

        else:
            cm = confusion_matrix(all_true_labels, all_predicted_labels, labels=[0, 1])
            if cm.size == 1:
                if all_true_labels[0] == 0 :
                    tn = cm[0][0]
                    fp, fn, tp = 0,0,0
                else:
                    tp = cm[0][0]
                    tn, fp, fn = 0,0,0
            else:
                 tn, fp, fn, tp = cm.ravel()

        metrics["true_positives"] = int(tp)
        metrics["false_positives"] = int(fp)
        metrics["true_negatives"] = int(tn)
        metrics["false_negatives"] = int(fn)

    metrics["total_sentences_processed_for_metrics"] = len(all_true_labels)
    if len(all_true_labels) > 0:
        metrics["positive_sentences_in_truth"] = sum(all_true_labels)
        metrics["negative_sentences_in_truth"] = len(all_true_labels) - sum(all_true_labels)

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate sentence importance model")
    parser.add_argument("model_path", type=str, help="Path to the model checkpoint directory")
    parser.add_argument("data_path", type=str, help="Path to the input JSON data file")
    parser.add_argument("--output", type=str, default="./results", help="Directory to save results and predictions")
    parser.add_argument("--p_threshold", type=float, default=75.0, help="Percentile threshold for delta scores")
    parser.add_argument("--min_delta", type=float, default=0.01, help="Minimum positive delta required")
    parser.add_argument("--max_length", type=int, default=1930, help="Maximum sequence length for tokenization")
    parser.add_argument("--split", type=float, default=0.9, help="Train/test split ratio")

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
    output_predictions_path = os.path.join(args.output, "predictions.json")

    metrics = evaluate_model(
        test_data=test_data,
        model_class=TextProbNet,
        model_path=args.model_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        delta_percentile_threshold=args.p_threshold,
        min_positive_delta=args.min_delta,
        output_predictions_path=output_predictions_path,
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

    print("=" * 50)
    if output_predictions_path and os.path.exists(output_predictions_path):
         print(f"Predictions saved to: {output_predictions_path}")
    elif output_predictions_path:
        print(f"Attempted to save predictions to {output_predictions_path}, but an error might have occurred or no predictions were generated.")

if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
        print("Multiprocessing start method set to 'spawn'.")
    except RuntimeError as e:
        print(f"Could not set multiprocessing start method: {e}.")

    main()

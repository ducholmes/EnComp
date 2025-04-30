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

# Import your inference function
from infer import run_inference
from tqdm import tqdm
from model2 import TextProbNet  # Import your model class


def evaluate_model(
    test_data: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int = 512,
    delta_percentile_threshold: float = 90.0,
    min_positive_delta: float = 0.0,
    output_predictions_path: str = None,
) -> Dict[str, float]:
    """
    Evaluate the model on the test data and compute metrics.

    Args:
        test_data: List of test examples
        model: The trained model
        tokenizer: The tokenizer
        device: The device to run inference on
        max_length: Maximum sequence length for tokenization
        delta_percentile_threshold: Percentile threshold for delta scores
        min_positive_delta: Minimum positive delta required
        output_predictions_path: Path to save predictions (optional)

    Returns:
        Dictionary containing evaluation metrics
    """
    all_true_labels = []
    all_predicted_labels = []
    processed_examples = []

    # Process each example in the test set with a progress bar
    for i, example in enumerate(tqdm(test_data, desc="Processing examples", unit="example")):

        # Run inference on the example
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

        # Extract true and predicted labels for evaluation
        for sentence in result["sentences"]:
            true_label = 1 if sentence["label"] == "yes" else 0
            pred_label = 1 if sentence["predicted"] == "yes" else 0

            all_true_labels.append(true_label)
            all_predicted_labels.append(pred_label)

    # Save predictions if output path is provided
    if output_predictions_path:
        with open(output_predictions_path, "w", encoding="utf-8") as f:
            json.dump(processed_examples, f, indent=2)
        print(f"Saved predictions to {output_predictions_path}")

    # Calculate metrics
    metrics = {}

    # Handle edge case where no positive labels exist
    if (
        len(all_true_labels) == 0
        or sum(all_true_labels) == 0
        or sum(all_predicted_labels) == 0
    ):
        print("Warning: No positive examples found in ground truth or predictions!")
        metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    else:
        metrics["accuracy"] = accuracy_score(all_true_labels, all_predicted_labels)
        metrics["precision"] = precision_score(
            all_true_labels, all_predicted_labels, zero_division=0
        )
        metrics["recall"] = recall_score(
            all_true_labels, all_predicted_labels, zero_division=0
        )
        metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, zero_division=0)

        # Compute confusion matrix
        cm = confusion_matrix(all_true_labels, all_predicted_labels)

        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        metrics["true_positives"] = int(tp)
        metrics["false_positives"] = int(fp)
        metrics["true_negatives"] = int(tn)
        metrics["false_negatives"] = int(fn)
        metrics["total_sentences"] = len(all_true_labels)
        metrics["positive_sentences"] = sum(all_true_labels)
        metrics["negative_sentences"] = len(all_true_labels) - sum(all_true_labels)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate sentence importance model")
    parser.add_argument("model_path", type=str, help="Path to the model checkpoint")
    parser.add_argument("data_path", type=str, help="Path to the input JSON data file")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--percentile_threshold", type=float, default=75.0)
    parser.add_argument("--min_delta", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=1600)
    parser.add_argument("--split", type=float, default=0.9)

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model and tokenizer
    print(f"Loading model from: {args.model_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = TextProbNet()  # Initialize your model
        model.load_state_dict(
            torch.load(
                os.path.join(args.model_path, "pytorch_model.bin"), map_location=device
            )
        )
        model.to(device)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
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
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Simple train/validation split
    split_idx = int(len(raw_data) * args.split)
    train_data = raw_data[:split_idx]
    test_data = raw_data[split_idx:]
    print(f"Data split: {len(train_data)} train, {len(test_data)} test examples.")

    # Evaluate on test data
    print("\nEvaluating model on test data...")
    output_predictions_path = os.path.join(args.output_dir, "predictions.json")

    metrics = evaluate_model(
        test_data=test_data,
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=args.max_length,
        delta_percentile_threshold=args.percentile_threshold,
        min_positive_delta=args.min_delta,
        output_predictions_path=output_predictions_path,
    )

    # Save metrics
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Print metrics
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print("-" * 50)

    if "true_positives" in metrics:
        print("Confusion Matrix:")
        print(f"True Positives:  {metrics['true_positives']}")
        print(f"False Positives: {metrics['false_positives']}")
        print(f"True Negatives:  {metrics['true_negatives']}")
        print(f"False Negatives: {metrics['false_negatives']}")
        print("-" * 50)

        print("Dataset Statistics:")
        print(f"Total sentences:     {metrics['total_sentences']}")
        print(
            f"Positive sentences:  {metrics['positive_sentences']} ({metrics['positive_sentences']/metrics['total_sentences']:.2%})"
        )
        print(
            f"Negative sentences:  {metrics['negative_sentences']} ({metrics['negative_sentences']/metrics['total_sentences']:.2%})"
        )

    print("=" * 50)
    print(f"Detailed metrics saved to: {metrics_path}")
    print(f"Predictions saved to: {output_predictions_path}")


if __name__ == "__main__":
    main()

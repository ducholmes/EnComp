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

from infer_m3_b import run_enhanced_inference  # Updated import for the enhanced inference module
from tqdm import tqdm
from model3 import TextProbNet

def evaluate_subset(
    test_data: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    strategy: str = "loss_aware",
    min_positive_delta: float = 0.0,
    batch_size: int = 4,
    strategy_kwargs: dict = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate a subset of the test data on a specified device using batch processing.
    """
    processed_examples = []
    model.to(device, dtype=torch.bfloat16)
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
        with autocast(device_type='cuda', dtype=torch.bfloat16):
            batch_results = run_enhanced_inference(
                data_examples=batch_data,
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_length=max_length,
                strategy=strategy,
                min_positive_delta=min_positive_delta,
                **strategy_kwargs,
            )
        processed_examples.extend(batch_results)
    return processed_examples

def evaluate_subset_with_loading(
    test_data: List[Dict[str, Any]],
    model_path: str,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    strategy: str = "loss_aware",
    min_positive_delta: float = 0.0,
    batch_size: int = 4,
    strategy_kwargs: dict = None,
) -> List[Dict[str, Any]]:
    """
    Loads the model and evaluates a subset of the test data on a specified device.
    Designed for use in multiprocessing scenarios where models must be loaded
    within the worker process.
    """
    try:
        model = TextProbNet.from_pretrained(model_path)
        print(f"Model loaded successfully in worker for device {device}")
    except FileNotFoundError as e:
        print(f"Error in worker: Model file or custom_config.json not found in {model_path}. {e}")
        return []
    except Exception as e:
        print(f"Error loading model in worker for device {device}: {e}")
        return []

    processed_examples = []
    model.to(device)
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
        batch_results = run_enhanced_inference(
            data_examples=batch_data,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            strategy=strategy,
            min_positive_delta=min_positive_delta,
            **strategy_kwargs,
        )
        processed_examples.extend(batch_results)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return processed_examples

def evaluate_model(
    test_data: List[Dict[str, Any]],
    model_class: nn.Module,
    model_path: str,
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    min_positive_delta: float = 0.0,
    output_predictions_path: str = None,
    batch_size: int = 4,
    strategy: str = "loss_aware",
    strategy_kwargs: dict = None,
) -> Dict[str, float]:
    """
    Evaluate the model on the test data using batching, adapting to available GPUs,
    loading the model using TextProbNet.from_pretrained for robustness.
    """
    num_gpus = torch.cuda.device_count()
    processed_examples = []
    strategy_kwargs = strategy_kwargs or {}

    if num_gpus == 1:
        print("One GPU detected. Running on cuda:0.")
        device = torch.device("cuda:0")
        try:
            model = model_class.from_pretrained(model_path)
            print(f"Model loaded successfully from {model_path}")
        except FileNotFoundError as e:
            print(f"Error: Model file or custom_config.json not found in {model_path}. {e}")
            raise e

        model.to(device)
        model.eval()

        processed_examples = evaluate_subset(
            test_data=test_data,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            strategy=strategy,
            min_positive_delta=min_positive_delta,
            batch_size=batch_size,
            strategy_kwargs=strategy_kwargs,
        )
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
                strategy,
                min_positive_delta,
                batch_size,
                strategy_kwargs,
            )
            future2 = executor.submit(
                evaluate_subset_with_loading,
                test_data_part2,
                model_path,
                tokenizer,
                device2,
                max_length,
                strategy,
                min_positive_delta,
                batch_size,
                strategy_kwargs,
            )
            print("Waiting for results from process pool...")
            processed_examples_part1 = future1.result()
            processed_examples_part2 = future2.result()
            print("Results received.")

        processed_examples = processed_examples_part1 + processed_examples_part2

    # Metric calculation remains unchanged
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

    metrics = {}

    if not all_true_labels:
        print("Warning: No labels found for metric calculation.")
        metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "error": "No labels for calculation"}
    else:
        metrics["accuracy"] = accuracy_score(all_true_labels, all_predicted_labels)
        metrics["precision"] = precision_score(all_true_labels, all_predicted_labels, zero_division=0)
        metrics["recall"] = recall_score(all_true_labels, all_predicted_labels, zero_division=0)
        metrics["f1"] = f1_score(all_true_labels, all_predicted_labels, zero_division=0)

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate sentence importance model with batching and strategy selection")
    parser.add_argument("model_path", type=str, help="Path to the model checkpoint directory")
    parser.add_argument("data_path", type=str, help="Path to the input JSON data file")
    parser.add_argument("--output", type=str, default="./results", help="Directory to save results and predictions")
    parser.add_argument("--min_delta", type=float, default=0.01, help="Minimum positive delta required")
    parser.add_argument("--max_length", type=int, default=1930, help="Maximum sequence length for tokenization")
    parser.add_argument("--batch_size", type=int, default=6, help="Batch size for inference")
    parser.add_argument("--strategy", type=str, default="loss_aware", choices=["loss_aware", "multi_scale", "dynamic", "hierarchical", "ensemble_v2"], help="Inference strategy to use")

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

    split_idx = int(len(raw_data) * 0.9)
    test_data = raw_data[split_idx:]

    print("\nEvaluating model on test data...")

    metrics = evaluate_model(
        test_data=test_data,
        model_class=TextProbNet,
        model_path=args.model_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        min_positive_delta=args.min_delta,
        batch_size=args.batch_size,
        strategy=args.strategy,
    )

    metrics_path = os.path.join(args.output, "metrics.json")
    try:
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nDetailed metrics saved to: {metrics_path}")
    except IOError as e:
        print(f"Error saving metrics to {metrics_path}: {e}")

if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
        print("Multiprocessing start method set to 'spawn'.")
    except RuntimeError as e:
        print(f"Could not set multiprocessing start method: {e}. If using CUDA with multiprocessing, this may cause issues.")
    main()
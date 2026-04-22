#!/usr/bin/env python3
"""Tune sentence-compression inference parameters on a labeled dev set.

This is the single evaluation/tuning entry point for M3 checkpoints. It can:

1. Compute and cache per-sentence deltas plus document logits.
2. Search DocFirst `t_doc` and `min_delta` for `adaptive` or `recall_adaptive`.
3. Optionally run the older sentence-strategy/min_delta search used during
   earlier experiments.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.amp import autocast
from tqdm import tqdm
from transformers import AutoTokenizer

from amortized_data import (
    build_amortized_student_batch,
    build_title_context_text,
    resolve_example_title,
)
from infer_m3 import (
    DEFAULT_COMPRESS_STRATEGY,
    DEFAULT_HARD_GATE,
    DEFAULT_MIN_DELTA,
    DEFAULT_RECALL_MAX_KEEP_RATIO,
    DEFAULT_RECALL_MIN_KEEP,
    DEFAULT_RECALL_MIN_KEEP_RATIO,
    DEFAULT_T_DOC,
    STRATEGY_CHOICES,
    AdaptiveThresholdStrategy,
    DynamicThresholdStrategy,
    HierarchicalStrategy,
    MarginBasedStrategy,
    NormAbsAdaptiveThreshStrategy,
    build_doc_first_strategy,
)
from model3 import TextProbNet


DEFAULT_SENTENCE_STRATEGIES = ("dynamic", "hierarchical", "adaptive", "margin", "norm_adaptive")
DEFAULT_SENTENCE_COUNT_RANGES = ((3, 10), (11, 20), (21, 40), (41, float("inf")))


def scalar(value: Any) -> float:
    """Convert a scalar-ish tensor/list/array/model output to float."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
    array = np.asarray(value, dtype=np.float32)
    return float(array.reshape(-1)[0])


def inclusive_float_range(start: float, stop: float, step: float) -> List[float]:
    """Create a stable inclusive float grid."""
    if step <= 0:
        raise ValueError("step must be positive")
    values = np.arange(start, stop + step / 2.0, step, dtype=np.float64)
    return [round(float(value), 10) for value in values]


def parse_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load either a JSON list or a JSONL file."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    try:
        loaded = json.loads(text)
        if isinstance(loaded, list):
            return loaded
        raise ValueError("Top-level JSON must be a list of examples.")
    except json.JSONDecodeError:
        examples = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
        return examples


def select_eval_split(
    examples: List[Dict[str, Any]],
    split: float,
    max_examples: Optional[int],
) -> List[Dict[str, Any]]:
    if not examples:
        return []
    split_idx = int(len(examples) * split)
    selected = examples[split_idx:]
    if max_examples is not None:
        selected = selected[:max_examples]
    return selected


def load_tokenizer(model_path: Path) -> AutoTokenizer:
    """Load tokenizer from checkpoint, with config-model fallback."""
    try:
        return AutoTokenizer.from_pretrained(model_path, use_fast=True)
    except Exception as checkpoint_exc:
        config_path = model_path / "custom_config.json"
        if not config_path.exists():
            raise checkpoint_exc
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        model_name = config.get("model_name")
        if not model_name:
            raise checkpoint_exc
        print(f"Tokenizer load from checkpoint failed; falling back to {model_name}")
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def get_sentence_texts(example: Dict[str, Any]) -> List[str]:
    return [sentence.get("sentence", "") for sentence in example.get("sentences", [])]


def remove_sentence(full_context: str, sentence: str, all_sentences: Sequence[str], sent_idx: int) -> str:
    context_minus_sentence = full_context.replace(sentence, "").strip()
    if context_minus_sentence == full_context:
        context_minus_sentence = " ".join(
            candidate for idx, candidate in enumerate(all_sentences) if idx != sent_idx
        ).strip()
    return context_minus_sentence if context_minus_sentence else full_context


def compute_legacy_scores(
    examples: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int,
    micro_batch_size: int,
) -> List[Dict[str, Any]]:
    """Compute leave-one-out deltas for legacy checkpoints."""
    scored_examples = []
    model.to(device).eval()

    for offset in tqdm(
        range(0, len(examples), batch_size),
        desc=f"Computing legacy deltas on {device}",
        unit="batch",
        dynamic_ncols=True,
        file=sys.stdout,
    ):
        batch_examples = examples[offset : offset + batch_size]
        texts_to_tokenize: List[Tuple[str, str]] = []
        score_map: List[Tuple[int, int]] = []

        for batch_idx, example in enumerate(batch_examples):
            question = example["question"]
            title = resolve_example_title(example)
            full_context = example["full_context"]
            sentence_texts = get_sentence_texts(example)

            texts_to_tokenize.append(
                (question, build_title_context_text(title, full_context, tokenizer=tokenizer)[0])
            )
            score_map.append((batch_idx, 0))

            for sent_idx, sentence in enumerate(sentence_texts):
                context_for_score = remove_sentence(full_context, sentence, sentence_texts, sent_idx)
                texts_to_tokenize.append(
                    (question, build_title_context_text(title, context_for_score, tokenizer=tokenizer)[0])
                )
                score_map.append((batch_idx, sent_idx + 1))

        tokenized = tokenizer(
            texts_to_tokenize,
            padding="longest",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        score_batches = []
        use_bfloat16 = device.type == "cuda"
        with torch.inference_mode():
            for start in range(0, tokenized.input_ids.size(0), micro_batch_size):
                ids = tokenized["input_ids"][start : start + micro_batch_size].to(device)
                mask = tokenized["attention_mask"][start : start + micro_batch_size].to(device)
                with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                    output = model(input_ids=ids, attention_mask=mask)
                    scores = output[0] if isinstance(output, (list, tuple)) else output
                score_batches.append(scores.cpu().float())

        flat_scores = torch.cat(score_batches, dim=0).tolist()
        scores_by_example: Dict[Tuple[int, int], float] = {}
        for row_idx, score_value in enumerate(flat_scores):
            scores_by_example[score_map[row_idx]] = scalar(score_value)

        for batch_idx, example in enumerate(batch_examples):
            sentence_count = len(example.get("sentences", []))
            p0 = scores_by_example.get((batch_idx, 0), -float("inf"))
            deltas = {}
            for sent_idx in range(sentence_count):
                removed_score = scores_by_example.get((batch_idx, sent_idx + 1))
                deltas[sent_idx] = p0 - removed_score if removed_score is not None else -float("inf")

            scored_examples.append(
                {
                    "original_data": example,
                    "deltas": deltas,
                    "p0": p0,
                    "n_sentences": sentence_count,
                    "model_variant": "legacy",
                }
            )

    return scored_examples


def compute_amortized_scores(
    examples: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int,
) -> List[Dict[str, Any]]:
    """Compute deltas from the amortized single-pass model outputs."""
    if not tokenizer.is_fast:
        raise ValueError("Amortized checkpoints require a fast tokenizer.")

    scored_examples = []
    model.to(device).eval()

    for offset in tqdm(
        range(0, len(examples), batch_size),
        desc=f"Computing amortized deltas on {device}",
        unit="batch",
        dynamic_ncols=True,
        file=sys.stdout,
    ):
        batch_examples = examples[offset : offset + batch_size]
        student_examples = []
        for batch_idx, example in enumerate(batch_examples):
            sentence_texts = get_sentence_texts(example)
            student_examples.append(
                {
                    "example_id": batch_idx,
                    "question": example["question"],
                    "title": resolve_example_title(example),
                    "full_context": example["full_context"],
                    "sentence_texts": sentence_texts,
                    "sentence_count": len(sentence_texts),
                    "labels": [0] * len(sentence_texts),
                }
            )

        student_batch = build_amortized_student_batch(
            batch_of_examples=student_examples,
            tokenizer=tokenizer,
            max_length=max_length,
        )

        use_bfloat16 = device.type == "cuda"
        with torch.inference_mode():
            with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                outputs = model(
                    input_ids=student_batch["input_ids"].to(device),
                    attention_mask=student_batch["attention_mask"].to(device),
                    sentence_token_mask=student_batch["sentence_token_mask"].to(device),
                )

        chunk_logits = outputs["chunk_logits"].detach().cpu()
        sentence_deltas = outputs["sentence_deltas"].detach().cpu()
        sentence_valid_mask = outputs["sentence_valid_mask"].detach().cpu()

        for batch_idx, example in enumerate(batch_examples):
            sentence_count = len(example.get("sentences", []))
            deltas = {}
            for sent_idx in range(sentence_count):
                if sentence_valid_mask[batch_idx, sent_idx].item():
                    deltas[sent_idx] = float(sentence_deltas[batch_idx, sent_idx].item())
                else:
                    deltas[sent_idx] = -float("inf")

            scored_examples.append(
                {
                    "original_data": example,
                    "deltas": deltas,
                    "p0": float(chunk_logits[batch_idx].item()),
                    "n_sentences": sentence_count,
                    "model_variant": "amortized",
                }
            )

    return scored_examples


def compute_scores(
    examples: List[Dict[str, Any]],
    model_path: Path,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int,
    micro_batch_size: int,
    heads: int,
) -> List[Dict[str, Any]]:
    print(f"Loading model from: {model_path}")
    model = TextProbNet.from_pretrained(model_path, num_pooling_heads=heads)
    model_variant = getattr(model, "model_variant", "legacy")
    print(f"Model loaded: {model.__class__.__name__} (variant={model_variant})")

    if model_variant == "amortized":
        scored_examples = compute_amortized_scores(
            examples=examples,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
        )
    else:
        scored_examples = compute_legacy_scores(
            examples=examples,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
            micro_batch_size=micro_batch_size,
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scored_examples


def load_scores(path: Path) -> List[Dict[str, Any]]:
    print(f"Loading cached scores from: {path}")
    with path.open("rb") as handle:
        scores = pickle.load(handle)
    print(f"Loaded {len(scores)} scored examples.")
    return scores


def save_scores(scored_examples: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(scored_examples, handle)
    print(f"Saved {len(scored_examples)} scored examples to: {path}")


def get_true_label(sentence: Dict[str, Any], label_key: str) -> int:
    return 1 if str(sentence.get(label_key, "no")).lower() == "yes" else 0


def calculate_metrics(true_labels: List[int], predicted_labels: List[int]) -> Dict[str, float]:
    if not true_labels:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "precision": precision_score(true_labels, predicted_labels, zero_division=0),
        "recall": recall_score(true_labels, predicted_labels, zero_division=0),
        "f1": f1_score(true_labels, predicted_labels, zero_division=0),
    }


def labels_for_predictions(
    scored_examples: List[Dict[str, Any]],
    label_key: str,
    predict_fn,
) -> Tuple[List[int], List[int]]:
    true_labels = []
    predicted_labels = []

    for scored_example in scored_examples:
        example = scored_example["original_data"]
        sentence_rows = example.get("sentences", [])
        predictions = predict_fn(scored_example)

        for sent_idx, sentence in enumerate(sentence_rows):
            true_labels.append(get_true_label(sentence, label_key))
            prediction = predictions[sent_idx] if sent_idx < len(predictions) else "no"
            predicted_labels.append(1 if prediction == "yes" else 0)

    return true_labels, predicted_labels


def evaluate_docfirst_combination(payload: Tuple[float, float, List[Dict[str, Any]], Dict[str, Any]]) -> Tuple[float, float, Dict[str, float]]:
    t_doc, min_delta, scored_examples, settings = payload
    strategy = build_doc_first_strategy(
        strategy_name=settings["strategy"],
        t_doc=t_doc,
        min_delta_threshold=min_delta,
        hard_gate=settings["hard_gate"],
        recall_min_keep_ratio=settings["recall_min_keep_ratio"],
        recall_max_keep_ratio=settings["recall_max_keep_ratio"],
        recall_min_keep=settings["recall_min_keep"],
    )

    def predict(scored_example: Dict[str, Any]) -> List[str]:
        n_sentences = scored_example["n_sentences"]
        deltas = scored_example["deltas"]
        if not deltas:
            return ["no"] * n_sentences
        return strategy.predict_critical_sentences(
            deltas=deltas,
            p0=scored_example["p0"],
            min_positive_delta=min_delta,
        )

    true_labels, predicted_labels = labels_for_predictions(
        scored_examples=scored_examples,
        label_key=settings["label_key"],
        predict_fn=predict,
    )
    return t_doc, min_delta, calculate_metrics(true_labels, predicted_labels)


def run_docfirst_search(
    scored_examples: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    t_doc_values = inclusive_float_range(args.t_doc_min, args.t_doc_max, args.t_doc_step)
    if args.min_delta_steps:
        min_delta_values = [
            round(float(value), 10)
            for value in np.linspace(args.min_delta_min, args.min_delta_max, args.min_delta_steps)
        ]
    else:
        min_delta_values = inclusive_float_range(
            args.min_delta_min,
            args.min_delta_max,
            args.min_delta_step,
        )

    settings = {
        "strategy": args.strategy,
        "hard_gate": args.hard_gate,
        "label_key": args.label_key,
        "recall_min_keep_ratio": args.recall_min_keep_ratio,
        "recall_max_keep_ratio": args.recall_max_keep_ratio,
        "recall_min_keep": args.recall_min_keep,
    }
    combinations = [
        (t_doc, min_delta, scored_examples, settings)
        for t_doc in t_doc_values
        for min_delta in min_delta_values
    ]

    print("\n--- DocFirst Search ---")
    print(f"Strategy: {args.strategy}")
    print(f"Hard gate: {args.hard_gate}")
    print(f"T_doc values: {len(t_doc_values)}")
    print(f"min_delta values: {len(min_delta_values)}")
    print(f"Total combinations: {len(combinations)}")

    if args.num_workers > 1:
        with Pool(processes=args.num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap(evaluate_docfirst_combination, combinations),
                    total=len(combinations),
                    desc="Evaluating combinations",
                    unit="combo",
                )
            )
    else:
        results = [
            evaluate_docfirst_combination(combination)
            for combination in tqdm(combinations, desc="Evaluating combinations", unit="combo")
        ]

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    best_f1 = {"score": -1.0, "t_doc": None, "min_delta": None, "metrics": {}}
    best_f1_recall = {"score": -1.0, "t_doc": None, "min_delta": None, "metrics": {}}

    for t_doc, min_delta, metrics in results:
        all_results.setdefault(str(t_doc), {})[str(min_delta)] = metrics
        if metrics["f1"] > best_f1["score"]:
            best_f1 = {
                "score": metrics["f1"],
                "t_doc": t_doc,
                "min_delta": min_delta,
                "metrics": metrics,
            }

        f1_recall_score = (metrics["f1"] + metrics["recall"]) / 2.0
        if f1_recall_score > best_f1_recall["score"]:
            best_f1_recall = {
                "score": f1_recall_score,
                "t_doc": t_doc,
                "min_delta": min_delta,
                "metrics": metrics,
            }

    performance_by_sentence_count = analyze_by_sentence_count(
        scored_examples=scored_examples,
        t_doc=best_f1["t_doc"],
        min_delta=best_f1["min_delta"],
        settings=settings,
    )

    print("\n--- Search Complete ---")
    print(
        "Best F1: "
        f"t_doc={best_f1['t_doc']}, min_delta={best_f1['min_delta']}, "
        f"metrics={best_f1['metrics']}"
    )
    print(
        "Best (F1+Recall)/2: "
        f"t_doc={best_f1_recall['t_doc']}, min_delta={best_f1_recall['min_delta']}, "
        f"score={best_f1_recall['score']:.4f}, metrics={best_f1_recall['metrics']}"
    )

    return {
        "mode": "docfirst-search",
        "strategy": args.strategy,
        "hard_gate": args.hard_gate,
        "label_key": args.label_key,
        "best_f1": best_f1,
        "best_f1_recall_avg": best_f1_recall,
        "all_combinations_results": all_results,
        "performance_by_sentence_count": performance_by_sentence_count,
        "search_parameters": {
            "t_doc_min": args.t_doc_min,
            "t_doc_max": args.t_doc_max,
            "t_doc_step": args.t_doc_step,
            "min_delta_min": args.min_delta_min,
            "min_delta_max": args.min_delta_max,
            "min_delta_step": args.min_delta_step,
            "min_delta_steps": args.min_delta_steps,
            "recall_min_keep_ratio": args.recall_min_keep_ratio,
            "recall_max_keep_ratio": args.recall_max_keep_ratio,
            "recall_min_keep": args.recall_min_keep,
        },
    }


def analyze_by_sentence_count(
    scored_examples: List[Dict[str, Any]],
    t_doc: float,
    min_delta: float,
    settings: Dict[str, Any],
    ranges: Sequence[Tuple[int, float]] = DEFAULT_SENTENCE_COUNT_RANGES,
) -> Dict[str, Dict[str, float]]:
    strategy = build_doc_first_strategy(
        strategy_name=settings["strategy"],
        t_doc=t_doc,
        min_delta_threshold=min_delta,
        hard_gate=settings["hard_gate"],
        recall_min_keep_ratio=settings["recall_min_keep_ratio"],
        recall_max_keep_ratio=settings["recall_max_keep_ratio"],
        recall_min_keep=settings["recall_min_keep"],
    )
    results = {}

    for min_count, max_count in ranges:
        range_name = f"{min_count}-{int(max_count) if max_count != float('inf') else '+'}"
        subset = [
            scored_example
            for scored_example in scored_examples
            if min_count <= scored_example["n_sentences"] <= max_count
        ]

        def predict(scored_example: Dict[str, Any]) -> List[str]:
            return strategy.predict_critical_sentences(
                deltas=scored_example["deltas"],
                p0=scored_example["p0"],
                min_positive_delta=min_delta,
            )

        true_labels, predicted_labels = labels_for_predictions(
            scored_examples=subset,
            label_key=settings["label_key"],
            predict_fn=predict,
        )
        metrics = calculate_metrics(true_labels, predicted_labels)
        metrics["examples_count"] = len(subset)
        metrics["sentences_count"] = len(true_labels)
        results[range_name] = metrics

    return results


def build_sentence_strategy(strategy_name: str, kwargs: Dict[str, Any]):
    if strategy_name == "dynamic":
        return DynamicThresholdStrategy(**kwargs)
    if strategy_name == "hierarchical":
        return HierarchicalStrategy(**kwargs)
    if strategy_name == "adaptive":
        return AdaptiveThresholdStrategy(**kwargs)
    if strategy_name == "margin":
        return MarginBasedStrategy(**kwargs)
    if strategy_name == "norm_adaptive":
        return NormAbsAdaptiveThreshStrategy(**kwargs)
    raise ValueError(f"Unknown sentence strategy: {strategy_name}")


def run_sentence_strategy_search(
    scored_examples: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    strategies = parse_csv(args.sentence_strategies)
    if args.min_delta_steps:
        min_delta_values = [
            round(float(value), 10)
            for value in np.linspace(args.min_delta_min, args.min_delta_max, args.min_delta_steps)
        ]
    else:
        min_delta_values = inclusive_float_range(
            args.min_delta_min,
            args.min_delta_max,
            args.min_delta_step,
        )

    print("\n--- Sentence Strategy Search ---")
    print(f"Strategies: {', '.join(strategies)}")
    print(f"min_delta values: {len(min_delta_values)}")

    best = {"score": -1.0, "strategy": None, "min_delta": None, "metrics": {}}
    all_results = {}
    timing = {}

    for strategy_name in strategies:
        strategy = build_sentence_strategy(strategy_name, {})
        all_results[strategy_name] = {}
        total_time = 0.0
        total_examples = 0

        for min_delta in min_delta_values:
            start_time = time.time()

            def predict(scored_example: Dict[str, Any]) -> List[str]:
                if strategy_name == "norm_adaptive":
                    return strategy.predict_critical_sentences(
                        deltas=scored_example["deltas"],
                        p0=scored_example["p0"],
                        min_positive_delta=min_delta,
                    )
                context_info = {
                    "n_sentences": scored_example["n_sentences"],
                    "question_length": len(
                        scored_example["original_data"].get("question", "").split()
                    ),
                    "context_length": len(
                        scored_example["original_data"].get("full_context", "").split()
                    ),
                }
                return strategy.predict_critical_sentences(
                    deltas=scored_example["deltas"],
                    min_positive_delta=min_delta,
                    context_info=context_info,
                )

            true_labels, predicted_labels = labels_for_predictions(
                scored_examples=scored_examples,
                label_key=args.label_key,
                predict_fn=predict,
            )
            metrics = calculate_metrics(true_labels, predicted_labels)
            all_results[strategy_name][str(min_delta)] = metrics

            elapsed = time.time() - start_time
            total_time += elapsed
            total_examples += len(scored_examples)

            if metrics["f1"] > best["score"]:
                best = {
                    "score": metrics["f1"],
                    "strategy": strategy_name,
                    "min_delta": min_delta,
                    "metrics": metrics,
                }

        timing[strategy_name] = {
            "total_sec": total_time,
            "examples_processed": total_examples,
            "sec_per_example": total_time / total_examples if total_examples else 0.0,
        }

    print("\n--- Search Complete ---")
    print(
        f"Best sentence strategy: {best['strategy']}, "
        f"min_delta={best['min_delta']}, metrics={best['metrics']}"
    )

    return {
        "mode": "sentence-strategy-search",
        "label_key": args.label_key,
        "best": best,
        "all_combinations_results": all_results,
        "strategy_timing": timing,
        "search_parameters": {
            "strategies": strategies,
            "min_delta_min": args.min_delta_min,
            "min_delta_max": args.min_delta_max,
            "min_delta_step": args.min_delta_step,
            "min_delta_steps": args.min_delta_steps,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tune M3 compression inference on a labeled dev set."
    )
    parser.add_argument(
        "--mode",
        choices=("docfirst-search", "sentence-strategy-search"),
        default="docfirst-search",
        help="Search type. Default is the old t_doc/min_delta DocFirst tuning workflow.",
    )
    parser.add_argument("--model_path", "-m", type=Path, help="Checkpoint directory.")
    parser.add_argument("--data_path", "-d", type=Path, help="Input labeled JSON or JSONL data.")
    parser.add_argument("--scores_in", type=Path, help="Load cached scored examples from pickle.")
    parser.add_argument("--scores_out", type=Path, help="Save computed scored examples to pickle.")
    parser.add_argument("--output_dir", type=Path, default=Path("./results_search"))
    parser.add_argument("--output_name", default=None, help="Optional result JSON filename.")

    parser.add_argument("--split", type=float, default=0.9, help="Use examples after this split ratio.")
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=48, help="Example batch size for score computation.")
    parser.add_argument("--micro_batch_size", type=int, default=24, help="Legacy scorer micro-batch size.")
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--device", default=None, help="Example: cuda:0 or cpu. Defaults to cuda:0 if available.")
    parser.add_argument("--num_workers", type=int, default=1, help="CPU workers for combination evaluation.")

    parser.add_argument("--label_key", default="label", help="Sentence label key.")
    parser.add_argument("--labelf", action="store_true", help="Shortcut for --label_key label_f.")

    parser.add_argument("--strategy", choices=STRATEGY_CHOICES, default=DEFAULT_COMPRESS_STRATEGY)
    parser.add_argument("--t_doc_min", type=float, default=DEFAULT_T_DOC)
    parser.add_argument("--t_doc_max", type=float, default=DEFAULT_T_DOC)
    parser.add_argument("--t_doc_step", type=float, default=0.01)
    parser.add_argument("--min_delta_min", type=float, default=DEFAULT_MIN_DELTA)
    parser.add_argument("--min_delta_max", type=float, default=DEFAULT_MIN_DELTA)
    parser.add_argument("--min_delta_step", type=float, default=0.01)
    parser.add_argument("--min_delta_steps", type=int, default=None)
    parser.add_argument("--hard_gate", action="store_true", default=DEFAULT_HARD_GATE)
    parser.add_argument("--recall_min_keep_ratio", type=float, default=DEFAULT_RECALL_MIN_KEEP_RATIO)
    parser.add_argument("--recall_max_keep_ratio", type=float, default=DEFAULT_RECALL_MAX_KEEP_RATIO)
    parser.add_argument("--recall_min_keep", type=int, default=DEFAULT_RECALL_MIN_KEEP)

    parser.add_argument(
        "--sentence_strategies",
        default=",".join(DEFAULT_SENTENCE_STRATEGIES),
        help="Comma-separated strategies for sentence-strategy-search mode.",
    )
    return parser


def prepare_scored_examples(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.scores_in:
        return load_scores(args.scores_in)

    if not args.model_path or not args.data_path:
        raise ValueError("--model_path and --data_path are required when --scores_in is not used.")

    examples = load_json_or_jsonl(args.data_path)
    examples = select_eval_split(examples, split=args.split, max_examples=args.max_examples)
    if not examples:
        raise ValueError("No examples selected for evaluation.")

    print(f"Selected {len(examples)} examples for score computation.")
    tokenizer = load_tokenizer(args.model_path)
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    scored_examples = compute_scores(
        examples=examples,
        model_path=args.model_path,
        tokenizer=tokenizer,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        heads=args.heads,
    )

    if args.scores_out:
        save_scores(scored_examples, args.scores_out)
    return scored_examples


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.labelf:
        args.label_key = "label_f"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored_examples = prepare_scored_examples(args)
    print(f"Ready to evaluate {len(scored_examples)} scored examples.")

    if args.mode == "docfirst-search":
        results = run_docfirst_search(scored_examples=scored_examples, args=args)
        default_name = "docfirst_search_results.json"
    else:
        results = run_sentence_strategy_search(scored_examples=scored_examples, args=args)
        default_name = "sentence_strategy_search_results.json"

    output_path = args.output_dir / (args.output_name or default_name)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()

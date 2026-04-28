#!/usr/bin/env python3
from __future__ import annotations

import argparse
import functools
import gc
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import PeftModel
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from amortized_data import (  # noqa: E402
    AmortizedSentImpSet,
    build_amortized_student_batch,
)
from binary.common import (  # noqa: E402
    DEFAULT_MAX_KEEP_RATIO,
    DEFAULT_MIN_KEEP,
    DEFAULT_SENTENCE_THRESHOLD,
    select_sentence_indices_from_logits,
    write_binary_config,
)
from binary.loss_binary import BinarySentenceClassificationLoss  # noqa: E402
from train_m3_amortized import (  # noqa: E402
    build_training_model,
    get_autocast_context,
    parse_optional_bool,
    resolve_amp_dtype,
)


def count_label_distribution(data: List[Dict[str, Any]], label_tag: str) -> Tuple[int, int]:
    positive = 0
    negative = 0
    for example in data:
        for sentence in example.get("sentences", []):
            label = str(sentence.get(label_tag, "no")).lower()
            if "yes" in label:
                positive += 1
            else:
                negative += 1
    return positive, negative


def resolve_sentence_pos_weight(raw_value: str, positive: int, negative: int) -> float:
    normalized = raw_value.strip().lower()
    if normalized == "auto":
        if positive == 0:
            return 1.0
        return max(1.0, negative / max(positive, 1))
    if normalized in {"none", "off", "false"}:
        return 1.0

    value = float(raw_value)
    if value <= 0:
        raise ValueError("--sentence_pos_weight must be positive, 'auto', or 'none'.")
    return value


def _prepare_outputs_for_loss(outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        "chunk_logits": outputs["chunk_logits"].float(),
        "sentence_logits": outputs["sentence_deltas"].float(),
        "sentence_valid_mask": outputs["sentence_valid_mask"],
    }


def compute_binary_loss(
    model,
    batch: Dict[str, torch.Tensor],
    loss_criterion: BinarySentenceClassificationLoss,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    with get_autocast_context(device, amp_dtype):
        outputs = model(
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            sentence_token_mask=batch["sentence_token_mask"].to(device, non_blocking=True),
        )
    outputs = _prepare_outputs_for_loss(outputs)
    return loss_criterion(
        sentence_logits=outputs["sentence_logits"],
        sentence_valid_mask=outputs["sentence_valid_mask"],
        sentence_labels=batch["sentence_labels"].to(device, non_blocking=True),
        doc_logits=outputs["chunk_logits"],
        doc_labels=batch["doc_labels"].to(device, non_blocking=True),
    )


def validate_binary_metrics(
    model,
    val_examples: List[Dict[str, Any]],
    tokenizer,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    max_length: int,
    infer_batch_size: int,
    threshold: float,
    min_keep: int,
    max_keep_ratio: float,
) -> Dict[str, float]:
    model.eval()
    total_valid_sentences = 0
    total_predicted_positive = 0
    total_valid_critical = 0
    total_retained_critical = 0
    positive_docs = 0
    doc_positive_hits = 0
    coverage_sum = 0.0
    count_abs_error_sum = 0.0
    count_examples = 0

    progress_bar = tqdm(
        range(0, len(val_examples), infer_batch_size),
        desc="Validation (binary)",
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    )

    with torch.inference_mode():
        for start_idx in progress_bar:
            batch_examples = val_examples[start_idx : start_idx + infer_batch_size]
            batch = build_amortized_student_batch(
                batch_of_examples=batch_examples,
                tokenizer=tokenizer,
                max_length=max_length,
            )
            with get_autocast_context(device, amp_dtype):
                outputs = model(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    sentence_token_mask=batch["sentence_token_mask"].to(device, non_blocking=True),
                )
            outputs = _prepare_outputs_for_loss(outputs)
            sentence_logits = outputs["sentence_logits"].cpu()
            sentence_valid_mask = outputs["sentence_valid_mask"].cpu()
            sentence_labels = batch["sentence_labels"]

            for row_idx in range(len(batch_examples)):
                labels = sentence_labels[row_idx]
                valid_mask = sentence_valid_mask[row_idx] & (labels >= 0)
                valid_indices = valid_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
                if not valid_indices:
                    continue

                gold_critical_mask = valid_mask & (labels == 1)
                num_valid_critical = int(gold_critical_mask.sum().item())
                kept_sentence_indices = select_sentence_indices_from_logits(
                    sentence_logits[row_idx],
                    valid_indices,
                    threshold=threshold,
                    min_keep=min_keep,
                    max_keep_ratio=max_keep_ratio,
                )
                predicted_positive_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
                for sent_idx in kept_sentence_indices:
                    predicted_positive_mask[sent_idx] = True

                kept_count = int(predicted_positive_mask.sum().item())
                retained_critical = int((predicted_positive_mask & gold_critical_mask).sum().item())

                total_valid_sentences += len(valid_indices)
                total_predicted_positive += kept_count
                total_valid_critical += num_valid_critical
                total_retained_critical += retained_critical
                count_abs_error_sum += abs(kept_count - num_valid_critical)
                count_examples += 1

                if num_valid_critical > 0:
                    positive_docs += 1
                    coverage_sum += retained_critical / num_valid_critical
                    if retained_critical > 0:
                        doc_positive_hits += 1

            current_recall = (
                total_retained_critical / total_valid_critical if total_valid_critical > 0 else 0.0
            )
            current_precision = (
                total_retained_critical / total_predicted_positive if total_predicted_positive > 0 else 0.0
            )
            current_retention = (
                total_predicted_positive / total_valid_sentences if total_valid_sentences > 0 else 0.0
            )
            progress_bar.set_postfix(
                {
                    "precision": f"{current_precision:.4f}",
                    "recall": f"{current_recall:.4f}",
                    "retain": f"{current_retention:.4f}",
                }
            )

    sentence_precision = (
        total_retained_critical / total_predicted_positive if total_predicted_positive > 0 else 0.0
    )
    critical_recall = total_retained_critical / total_valid_critical if total_valid_critical > 0 else 0.0
    sentence_f1 = (
        2 * sentence_precision * critical_recall / (sentence_precision + critical_recall)
        if sentence_precision + critical_recall > 0
        else 0.0
    )
    sentence_retention_rate = (
        total_predicted_positive / total_valid_sentences if total_valid_sentences > 0 else 0.0
    )
    critical_coverage = coverage_sum / positive_docs if positive_docs > 0 else 0.0
    doc_positive_recall = doc_positive_hits / positive_docs if positive_docs > 0 else 0.0
    count_mae = count_abs_error_sum / count_examples if count_examples > 0 else 0.0

    metrics = {
        "sentence_precision": sentence_precision,
        "critical_recall": critical_recall,
        "sentence_f1": sentence_f1,
        "sentence_retention_rate": sentence_retention_rate,
        "critical_coverage": critical_coverage,
        "doc_positive_recall": doc_positive_recall,
        "count_mae": count_mae,
        "positive_docs": positive_docs,
        "valid_critical_sentences": total_valid_critical,
        "predicted_positive_sentences": total_predicted_positive,
        "valid_sentences": total_valid_sentences,
    }
    print(
        "Validation metrics: "
        f"sentence_f1={sentence_f1:.4f}, "
        f"precision={sentence_precision:.4f}, "
        f"critical_recall={critical_recall:.4f}, "
        f"coverage={critical_coverage:.4f}, "
        f"doc_positive_recall={doc_positive_recall:.4f}, "
        f"retention={sentence_retention_rate:.4f}, "
        f"count_mae={count_mae:.4f}"
    )
    return metrics


def checkpoint_selection_key(metrics: Dict[str, float]) -> Tuple[float, float, float, float]:
    return (
        metrics["sentence_f1"],
        metrics["critical_coverage"],
        metrics["critical_recall"],
        -metrics["sentence_retention_rate"],
    )


def maybe_cache_top_checkpoint(
    model,
    epoch: int,
    metrics: Dict[str, float],
    top_checkpoints: List[Dict[str, Any]],
    raw_checkpoint_dir: Path,
    top_k: int,
) -> Tuple[bool, Optional[int]]:
    if top_k <= 0:
        return False, None

    selection_key = checkpoint_selection_key(metrics)
    if len(top_checkpoints) >= top_k and selection_key <= top_checkpoints[-1]["selection_key"]:
        return False, None

    snapshot_path = raw_checkpoint_dir / f"epoch_{epoch:03d}.pt"
    torch.save(
        {
            "epoch": epoch,
            "metrics": metrics,
            "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        },
        snapshot_path,
    )

    top_checkpoints.append(
        {
            "epoch": epoch,
            "metrics": metrics,
            "selection_key": selection_key,
            "snapshot_path": snapshot_path,
        }
    )
    top_checkpoints.sort(key=lambda item: item["selection_key"], reverse=True)

    if len(top_checkpoints) > top_k:
        removed = top_checkpoints.pop(-1)
        removed_path = removed.get("snapshot_path")
        if removed_path and Path(removed_path).exists():
            Path(removed_path).unlink()

    rank = next(
        idx + 1
        for idx, item in enumerate(top_checkpoints)
        if item["epoch"] == epoch and item["selection_key"] == selection_key
    )
    return True, rank


def save_ranked_binary_checkpoints(
    top_checkpoints: List[Dict[str, Any]],
    args,
    amp_dtype: Optional[torch.dtype],
    tokenizer,
    binary_metadata: Dict[str, Any],
) -> None:
    if not args.saved_models or not top_checkpoints:
        return

    ranking_payload = []
    os.makedirs(args.saved_models, exist_ok=True)

    for rank, checkpoint in enumerate(top_checkpoints, start=1):
        snapshot = torch.load(checkpoint["snapshot_path"], map_location="cpu")
        save_model = build_training_model(args, amp_dtype, for_serialization=True)
        save_model.load_state_dict(snapshot["state_dict"], strict=True)
        if isinstance(save_model.bert, PeftModel):
            save_model.merge_lora_weights()

        output_path = Path(args.saved_models) / f"rank_{rank}_epoch_{checkpoint['epoch']}"
        output_path.mkdir(parents=True, exist_ok=True)
        save_model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        torch.save({k: v for k, v in vars(args).items()}, output_path / "training_args.bin")

        with (output_path / "selection_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(checkpoint["metrics"], handle, indent=2)
        write_binary_config(
            output_path,
            sentence_threshold=args.val_sentence_threshold,
            min_keep=args.val_min_keep,
            max_keep_ratio=args.val_max_keep_ratio,
            extra=binary_metadata,
        )

        ranking_payload.append(
            {
                "rank": rank,
                "epoch": checkpoint["epoch"],
                "metrics": checkpoint["metrics"],
                "path": str(output_path),
            }
        )
        print(f"Saved binary checkpoint #{rank} from epoch {checkpoint['epoch']} to {output_path}")

        del save_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with (Path(args.saved_models) / "checkpoint_ranking.json").open("w", encoding="utf-8") as handle:
        json.dump(ranking_payload, handle, indent=2)


def train(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    amp_dtype = resolve_amp_dtype(device, args.amp_dtype)
    print("Automatic mixed precision disabled." if amp_dtype is None else f"Using AMP dtype: {amp_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Binary baseline training requires a fast tokenizer.")

    with open(args.data_path, "r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    split_rng = random.Random(args.split_seed)
    split_rng.shuffle(raw_data)
    split_idx = int(len(raw_data) * args.train_split)
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:]
    label_tag = "label_f" if args.labelf else args.label_key
    print(f"Data split: {len(train_data)} train, {len(val_data)} validation examples.")
    print(f"Using sentence label field: {label_tag}")

    positive, negative = count_label_distribution(train_data, label_tag)
    sentence_pos_weight = resolve_sentence_pos_weight(args.sentence_pos_weight, positive, negative)
    print(
        f"Train sentence labels: positive={positive}, negative={negative}, "
        f"sentence_pos_weight={sentence_pos_weight:.4f}"
    )

    collate_wrapper = functools.partial(
        build_amortized_student_batch,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
    )
    train_dataset = AmortizedSentImpSet(train_data, label_tag=label_tag)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_batch_size,
        collate_fn=collate_wrapper,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    val_examples = None
    if val_data:
        val_dataset = AmortizedSentImpSet(val_data, label_tag=label_tag)
        val_examples = [val_dataset[idx] for idx in range(len(val_dataset))]

    model = build_training_model(args, amp_dtype)
    model.to(device)

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"Total params: {total_params}")
    print(f"Trainable params: {trainable_params} ({100 * trainable_params / total_params:.2f}%)")

    loss_criterion = BinarySentenceClassificationLoss(
        sentence_pos_weight=sentence_pos_weight,
        doc_bce_weight=args.doc_bce_weight,
        count_weight=args.count_weight,
    )
    optimizer = AdamW(
        [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}],
        lr=args.lr,
        eps=args.adam_epsilon,
    )
    grad_scaler = torch.amp.GradScaler(
        device=device.type,
        enabled=device.type == "cuda" and amp_dtype == torch.float16,
    )
    num_update_steps_per_epoch = max(1, len(train_dataloader) // args.gradient_accumulation_steps)
    total_steps = num_update_steps_per_epoch * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
    )

    raw_checkpoint_dir = None
    top_checkpoints: List[Dict[str, Any]] = []
    if args.saved_models:
        raw_checkpoint_dir = Path(args.saved_models) / "_raw_topk"
        shutil.rmtree(raw_checkpoint_dir, ignore_errors=True)
        raw_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Starting Binary Sentence Baseline Training ---")
    print(f"  Num Epochs = {args.num_epochs}")
    print(f"  Per-device Batch Size = {args.per_device_batch_size}")
    print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    print(f"  Validation threshold = {args.val_sentence_threshold}")
    print("-" * 30)

    global_step = 0
    for epoch in range(args.num_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_train_loss = 0.0

        progress_bar = tqdm(
            enumerate(train_dataloader),
            total=len(train_dataloader),
            desc=f"Epoch {epoch + 1}/{args.num_epochs} Training",
            leave=False,
            dynamic_ncols=True,
            file=sys.stdout,
        )

        for step, batch in progress_bar:
            loss = compute_binary_loss(model, batch, loss_criterion, device, amp_dtype)
            loss = loss / args.gradient_accumulation_steps
            if grad_scaler.is_enabled():
                grad_scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_dataloader):
                if grad_scaler.is_enabled():
                    grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm,
                )
                if grad_scaler.is_enabled():
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            accumulated_loss_value = loss.item() * args.gradient_accumulation_steps
            total_train_loss += accumulated_loss_value
            progress_bar.set_postfix(
                {
                    "loss": f"{accumulated_loss_value:.4f}",
                    "avg_loss": f"{total_train_loss / (step + 1):.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                    "step": global_step,
                }
            )

        avg_train_loss = total_train_loss / len(train_dataloader) if len(train_dataloader) > 0 else 0.0
        print(f"\nEpoch {epoch + 1} Average Training Loss: {avg_train_loss:.4f}")

        if val_examples:
            validation_metrics = validate_binary_metrics(
                model=model,
                val_examples=val_examples,
                tokenizer=tokenizer,
                device=device,
                amp_dtype=amp_dtype,
                max_length=args.val_max_seq_length,
                infer_batch_size=args.val_infer_batch_size,
                threshold=args.val_sentence_threshold,
                min_keep=args.val_min_keep,
                max_keep_ratio=args.val_max_keep_ratio,
            )
        else:
            validation_metrics = {
                "sentence_precision": 0.0,
                "critical_recall": 0.0,
                "sentence_f1": 0.0,
                "sentence_retention_rate": 0.0,
                "critical_coverage": 0.0,
                "doc_positive_recall": 0.0,
                "count_mae": 0.0,
                "positive_docs": 0,
                "valid_critical_sentences": 0,
                "predicted_positive_sentences": 0,
                "valid_sentences": 0,
            }

        if raw_checkpoint_dir is not None:
            kept, rank = maybe_cache_top_checkpoint(
                model=model,
                epoch=epoch + 1,
                metrics=validation_metrics,
                top_checkpoints=top_checkpoints,
                raw_checkpoint_dir=raw_checkpoint_dir,
                top_k=args.top_k_checkpoints,
            )
            if kept:
                print(f"Checkpoint from epoch {epoch + 1} entered top-{args.top_k_checkpoints} at rank {rank}.")
            else:
                print(f"Epoch {epoch + 1} did not enter the top-{args.top_k_checkpoints} checkpoint set.")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    binary_metadata = {
        "sentence_pos_weight": sentence_pos_weight,
        "doc_bce_weight": args.doc_bce_weight,
        "count_weight": args.count_weight,
        "label_key": label_tag,
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    save_ranked_binary_checkpoints(top_checkpoints, args, amp_dtype, tokenizer, binary_metadata)

    if raw_checkpoint_dir is not None:
        shutil.rmtree(raw_checkpoint_dir, ignore_errors=True)

    print("\n--- Binary Sentence Baseline Training finished. ---")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a naive binary per-sentence keep/reject baseline with ModernBERT-large."
    )
    parser.add_argument("data_path", type=str, help="Path to the JSON training data.")
    parser.add_argument("--saved_models", type=str, default="saved/binary_baseline")
    parser.add_argument("--train_split", type=float, default=0.9)
    parser.add_argument("--split_seed", type=int, default=24)
    parser.add_argument("--label_key", default="label")
    parser.add_argument("--labelf", action="store_true", help="Use label_f instead of --label_key.")
    parser.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-large")
    parser.add_argument("--max_seq_length", type=int, default=3072)
    parser.add_argument("--num_pooling_heads", type=int, default=8)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--gradient_checkpointing", nargs="?", const=True, default=False, type=parse_optional_bool)
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        choices=["none", "sdpa", "flash_attention_2", "eager"],
    )
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=6)
    parser.add_argument("--per_device_batch_size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--amp_dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "none"])
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument(
        "--sentence_pos_weight",
        default="auto",
        help="Sentence BCE positive-class weight. Use 'auto', 'none', or a positive float.",
    )
    parser.add_argument("--doc_bce_weight", type=float, default=0.0)
    parser.add_argument("--count_weight", type=float, default=0.1)
    parser.add_argument("--val_max_seq_length", type=int, default=3072)
    parser.add_argument("--val_infer_batch_size", type=int, default=24)
    parser.add_argument("--val_sentence_threshold", type=float, default=DEFAULT_SENTENCE_THRESHOLD)
    parser.add_argument("--val_min_keep", type=int, default=DEFAULT_MIN_KEEP)
    parser.add_argument("--val_max_keep_ratio", type=float, default=DEFAULT_MAX_KEEP_RATIO)
    parser.add_argument("--top_k_checkpoints", type=int, default=3)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())

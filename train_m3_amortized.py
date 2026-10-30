"""Reproducible single-pass student training with training-only counterfactuals."""

from __future__ import annotations

import argparse
import functools
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from amortized_data import (
    AmortizedSentImpSet,
    build_amortized_student_batch,
    collate_fn_amortized_sent_imp,
)
from loss_amortized import (
    AmortizedSentenceImportanceLoss,
    BinarySentenceClassificationLoss,
)
from model3 import TextProbNet
from utils import (
    file_sha256,
    question_key,
    read_records,
    split_by_question,
    write_json,
)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def amp_context(device, dtype):
    return (
        torch.autocast(device.type, dtype=dtype) if dtype is not None else nullcontext()
    )


def build_training_model(args, backbone_config=None):
    model = TextProbNet(
        model_name=args.model_name,
        model_variant="amortized",
        dropout_rate=args.dropout_rate,
        num_pooling_heads=args.num_pooling_heads,
        attn_implementation=args.attn_implementation,
        gradient_checkpointing=args.gradient_checkpointing,
        backbone_config=backbone_config,
    )
    model.bert = get_peft_model(
        model.bert,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"],
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        ),
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad = "lora_" in name or not name.startswith("bert.")
    model.training_objective = args.objective
    return model


def run_teacher_forward(model, batch, device, dtype=None, batch_size=16):
    """Stop-gradient targets from the current document scorer, in eval mode.

    Microbatch full and redacted passages to bound the training-only teacher
    memory. The teacher is the current model, not a separate frozen checkpoint.
    """
    was_training = model.training
    model.eval()
    scores = []
    try:
        with torch.no_grad(), amp_context(device, dtype):
            for start in range(0, len(batch["teacher_input_ids"]), batch_size):
                logits, _ = model(
                    batch["teacher_input_ids"][start : start + batch_size].to(device),
                    batch["teacher_attention_mask"][start : start + batch_size].to(
                        device
                    ),
                )
                scores.append(logits.float())
    finally:
        model.train(was_training)
    return torch.cat(scores)


def compute_amortized_loss(
    model, batch, criterion, device, dtype=None, teacher_batch_size=16
):
    # Reject incomplete training examples instead of assigning document targets
    # whose critical evidence was truncated out of the encoder input.
    visible = batch["sentence_token_mask"].any(-1)
    if not torch.equal(visible, batch["sentence_exists_mask"]):
        raise ValueError(
            "Training passage truncated: increase --max_seq_length or split long passages"
        )
    teacher = (
        run_teacher_forward(model, batch, device, dtype, teacher_batch_size)
        if model.training_objective == "marginal"
        else None
    )
    with amp_context(device, dtype):
        outputs = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            sentence_token_mask=batch["sentence_token_mask"].to(device),
        )
    return criterion(
        outputs["chunk_logits"].float(),
        outputs["sentence_deltas"].float(),
        outputs["sentence_valid_mask"],
        batch["sentence_labels"],
        batch["doc_labels"],
        batch["example_ids"],
        teacher,
        batch.get("teacher_origin_ids"),
        batch.get("teacher_context_indices"),
    )


def validate(model, loader, criterion, device, dtype, teacher_batch_size):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            loss = compute_amortized_loss(
                model, batch, criterion, device, dtype, teacher_batch_size
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            size = len(batch["example_ids"])
            total += float(loss) * size
            count += size
    if not count:
        raise ValueError("Empty validation loader")
    return total / count


def export_checkpoints(ranking, args, tokenizer, backbone_config):
    for rank, entry in enumerate(ranking, 1):
        snapshot = torch.load(entry["snapshot"], map_location="cpu", weights_only=True)
        model = build_training_model(args, backbone_config)
        model.load_state_dict(snapshot["model"], strict=True)
        model.merge_lora_weights()
        destination = Path(args.saved_models) / f"rank_{rank}_epoch_{entry['epoch']}"
        model.save_pretrained(destination)
        tokenizer.save_pretrained(destination)
        write_json(destination / "training_args.json", vars(args))
        write_json(
            destination / "selection_metrics.json",
            {"validation_loss": entry["validation_loss"]},
        )
        write_json(
            destination / "inference_config.json",
            {
                "t_doc": 0.12,
                "min_delta_threshold": 0.01,
                "max_keep_ratio": 1.0 if args.objective == "binary" else 0.4,
                "max_length": args.max_seq_length,
                "sentence_threshold": args.sentence_threshold,
            },
        )
        if args.objective == "binary":
            write_json(
                destination / "binary_config.json",
                {
                    "baseline_type": "binary_sentence_classifier",
                    "sentence_threshold": args.sentence_threshold,
                    "max_keep_ratio": 1.0,
                    "min_keep": 0,
                },
            )
        entry["path"] = str(destination)
        del model
    write_json(Path(args.saved_models) / "checkpoint_ranking.json", ranking)


def train(args):
    for name in (
        "per_device_batch_size",
        "teacher_batch_size",
        "gradient_accumulation_steps",
        "num_epochs",
        "top_k_checkpoints",
        "max_seq_length",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.objective == "binary" and args.augmentation:
        raise ValueError("Augmentation option applies to the marginal objective")
    output = Path(args.saved_models)
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            f"Output directory is not empty: {output}. Choose a new run directory."
        )
    records = read_records(args.data_path)
    if args.validation_data:
        train_records, validation_records = records, read_records(args.validation_data)
        overlap = {question_key(r) for r in train_records} & {
            question_key(r) for r in validation_records
        }
        if overlap:
            raise ValueError(
                f"Train/validation leakage: {len(overlap)} overlapping questions"
            )
    else:
        train_records, validation_records = split_by_question(records, args.split_seed)
    if not train_records or not validation_records:
        raise ValueError("Training and validation must both be nonempty")
    seed_everything(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dtype = None
    if device.type == "cuda" and args.amp_dtype != "none":
        dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise ValueError("bfloat16 is unavailable; use --amp_dtype float16")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    label_tag = "label_f" if args.labelf else args.label_tag
    datasets = [
        AmortizedSentImpSet(r, label_tag) for r in (train_records, validation_records)
    ]
    # Validate labels and spans before downloading/loading a large backbone.
    from amortized_data import find_sentence_spans

    for dataset in datasets:
        for index in range(len(dataset)):
            example = dataset[index]
            if not example["sentence_texts"]:
                raise ValueError("Training passages must contain at least one sentence")
            find_sentence_spans(example["full_context"], example["sentence_texts"])
    generator = torch.Generator().manual_seed(args.seed)
    loaders = [
        DataLoader(
            dataset,
            batch_size=args.per_device_batch_size,
            shuffle=(i == 0),
            num_workers=args.num_workers,
            worker_init_fn=seed_worker,
            generator=generator,
            collate_fn=functools.partial(
                collate_fn_amortized_sent_imp
                if args.objective == "marginal"
                else build_amortized_student_batch,
                tokenizer=tokenizer,
                max_length=args.max_seq_length,
                **(
                    {"augment": i == 0 and args.augmentation}
                    if args.objective == "marginal"
                    else {}
                ),
            ),
        )
        for i, dataset in enumerate(datasets)
    ]
    model = build_training_model(args).to(device)
    backbone_config = model.backbone_config
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, weight_decay=args.weight_decay, eps=args.adam_epsilon
    )
    updates_per_epoch = math.ceil(len(loaders[0]) / args.gradient_accumulation_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, args.warmup_steps, updates_per_epoch * args.num_epochs
    )
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    criterion = (
        AmortizedSentenceImportanceLoss(
            rank_margin=args.rank_margin,
            rank_weight=args.rank_weight,
            zero_anchor_weight=args.zero_anchor_weight,
            distill_weight=args.distill_weight,
            bce_weight=args.bce_weight,
            doc_pos_weight=args.doc_pos_weight,
        )
        if args.objective == "marginal"
        else BinarySentenceClassificationLoss(args.sentence_pos_weight)
    )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "training_args.json", vars(args))
    from utils import runtime_metadata

    manifest = {
        "runtime": runtime_metadata(),
        "input_sha256": file_sha256(args.data_path),
        "validation_sha256": file_sha256(args.validation_data)
        if args.validation_data
        else None,
        "train_questions": sorted({question_key(r) for r in train_records}),
        "validation_questions": sorted({question_key(r) for r in validation_records}),
        "train_passages": len(train_records),
        "validation_passages": len(validation_records),
        "selection_metric": "validation_loss",
        "seed": args.seed,
        "trainable_parameters": sum(p.numel() for p in parameters),
    }
    write_json(output / "run_manifest.json", manifest)
    ranking, history = [], []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, count = 0.0, 0
        accumulated_examples = 0
        for step, batch in enumerate(tqdm(loaders[0], desc=f"Epoch {epoch}")):
            loss = compute_amortized_loss(
                model, batch, criterion, device, dtype, args.teacher_batch_size
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch}, step {step}"
                )
            size = len(batch["example_ids"])
            scaler.scale(loss * size).backward()
            accumulated_examples += size
            total += float(loss.detach()) * size
            count += size
            if (step + 1) % args.gradient_accumulation_steps == 0 or step + 1 == len(
                loaders[0]
            ):
                scaler.unscale_(optimizer)
                for parameter in parameters:
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated_examples)
                torch.nn.utils.clip_grad_norm_(
                    parameters,
                    args.max_grad_norm,
                    error_if_nonfinite=not scaler.is_enabled(),
                )
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_examples = 0
        validation_loss = validate(
            model, loaders[1], criterion, device, dtype, args.teacher_batch_size
        )
        metrics = {
            "epoch": epoch,
            "training_loss": total / count,
            "validation_loss": validation_loss,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(metrics)
        write_json(output / "history.json", history)
        print(json.dumps(metrics))
        snapshot = output / f"epoch_{epoch}.pt"
        if (
            len(ranking) < args.top_k_checkpoints
            or validation_loss < ranking[-1]["validation_loss"]
        ):
            torch.save({"model": model.state_dict(), "epoch": epoch}, snapshot)
            ranking.append(
                {
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "snapshot": str(snapshot),
                }
            )
            ranking.sort(key=lambda entry: (entry["validation_loss"], entry["epoch"]))
            if len(ranking) > args.top_k_checkpoints:
                Path(ranking.pop()["snapshot"]).unlink()
        write_json(output / "checkpoint_ranking.json", ranking)
    manifest.update(
        {
            "training_seconds": time.perf_counter() - started,
            "peak_vram_allocated_gb": torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else None,
        }
    )
    write_json(output / "run_manifest.json", manifest)
    del model, optimizer, scheduler, parameters
    if device.type == "cuda":
        torch.cuda.empty_cache()
    export_checkpoints(ranking, args, tokenizer, backbone_config)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path")
    parser.add_argument(
        "--objective", choices=["marginal", "binary"], default="marginal"
    )
    parser.add_argument(
        "--sentence_pos_weight", type=float, default=1.0, help="BCE ablation only"
    )
    parser.add_argument(
        "--sentence_threshold",
        type=float,
        default=0.5,
        help="BCE ablation inference only",
    )
    parser.add_argument("--validation_data")
    parser.add_argument("--saved_models", default="saved/encomp-release")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--model_name", default="answerdotai/ModernBERT-large")
    parser.add_argument("--device")
    parser.add_argument("--max_seq_length", type=int, default=3072)
    parser.add_argument("--teacher_batch_size", type=int, default=16)
    parser.add_argument("--num_pooling_heads", type=int, default=8)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument(
        "--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--attn_implementation", choices=["eager", "sdpa"], default="sdpa"
    )
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=6)
    parser.add_argument("--per_device_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=7e-5)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument(
        "--amp_dtype", choices=["bfloat16", "float16", "none"], default="bfloat16"
    )
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--rank_margin", type=float, default=0.35)
    parser.add_argument("--rank_weight", type=float, default=1.5)
    parser.add_argument("--zero_anchor_weight", type=float, default=1.0)
    parser.add_argument("--distill_weight", type=float, default=1.0)
    parser.add_argument("--bce_weight", type=float, default=0.6)
    parser.add_argument("--doc_pos_weight", type=float, default=5.0)
    parser.add_argument("--top_k_checkpoints", type=int, default=3)
    parser.add_argument("--label_tag", default="label")
    parser.add_argument(
        "--labelf", action="store_true", help="Legacy alias for --label_tag label_f"
    )
    parser.add_argument(
        "--augmentation", action=argparse.BooleanOptionalAction, default=False
    )
    return parser


def main(argv=None):
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()

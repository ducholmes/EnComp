import argparse
from contextlib import nullcontext
import functools
import gc
import json
import os
import random
import shutil
import sys

import torch
import torch.cuda as cuda
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from amortized_data import (
    AmortizedSentImpSet,
    build_amortized_student_batch,
    build_teacher_variant_batch,
)
from loss_amortized_conservative import ConservativeAmortizedSentenceImportanceLoss
from model3 import TextProbNet
from train_m3_amortized import (
    _prepare_student_outputs_for_loss,
    build_sentence_bucket_weights,
    build_training_model,
    build_validation_strategy,
    format_sentence_bucket_stats,
    format_sentence_bucket_weights,
    get_autocast_context,
    maybe_cache_top_checkpoint,
    parse_optional_bool,
    resolve_amp_dtype,
    resolve_example_weights,
    save_ranked_checkpoints,
    summarize_sentence_buckets,
    validate_compression_metrics,
)


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision("medium")


def load_tokenizer_with_fallback(model_path: str) -> AutoTokenizer:
    try:
        return AutoTokenizer.from_pretrained(model_path, use_fast=True)
    except Exception as checkpoint_exc:
        config_path = os.path.join(model_path, "custom_config.json")
        if not os.path.exists(config_path):
            raise checkpoint_exc
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
        model_name = config.get("model_name")
        if not model_name:
            raise checkpoint_exc
        print(f"Tokenizer load from checkpoint failed; falling back to {model_name}")
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def maybe_strip_titles(
    batch_of_examples,
    disable_title: bool,
):
    if not disable_title:
        return batch_of_examples
    return [{**example, "title": ""} for example in batch_of_examples]


def collate_fn_amortized_with_teacher(
    batch_of_examples,
    student_tokenizer,
    teacher_tokenizer,
    max_length: int,
    teacher_max_length: int,
    max_sents_for_removal: int,
    teacher_disable_title: bool,
):
    student_batch = build_amortized_student_batch(
        batch_of_examples=batch_of_examples,
        tokenizer=student_tokenizer,
        max_length=max_length,
    )
    teacher_batch = build_teacher_variant_batch(
        batch_of_examples=maybe_strip_titles(batch_of_examples, teacher_disable_title),
        tokenizer=teacher_tokenizer,
        max_length=teacher_max_length,
        max_sents_for_removal=max_sents_for_removal,
    )
    return {**student_batch, **teacher_batch}


def resolve_teacher_device(device: torch.device, teacher_device_name: str) -> torch.device:
    if teacher_device_name == "auto":
        return device
    if teacher_device_name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("teacher_device=cuda requested, but CUDA is unavailable.")
        return torch.device("cuda")
    if teacher_device_name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported teacher_device: {teacher_device_name}")


def load_frozen_teacher(
    teacher_model_path: str,
    teacher_device: torch.device,
    amp_dtype,
    attn_implementation: str,
):
    if attn_implementation == "auto":
        attn_candidates = ["flash_attention_2", "sdpa", "eager"] if teacher_device.type == "cuda" else ["eager"]
    elif attn_implementation == "none":
        attn_candidates = [None]
    else:
        attn_candidates = [attn_implementation]

    teacher_model = None
    load_errors = []
    for attn_impl in attn_candidates:
        try:
            teacher_model = TextProbNet.from_pretrained(
                teacher_model_path,
                attn_implementation=attn_impl,
            )
            print(
                "Teacher model loaded successfully "
                f"(attn_implementation={attn_impl}, variant={getattr(teacher_model, 'model_variant', 'legacy')})."
            )
            break
        except Exception as exc:
            load_errors.append((attn_impl, str(exc)))
            print(f"Teacher model load failed with attn_implementation={attn_impl}: {exc}")

    if teacher_model is None:
        raise RuntimeError(f"Could not load teacher model: {load_errors}")

    if getattr(teacher_model, "model_variant", "legacy") != "legacy":
        raise ValueError(
            f"Teacher checkpoint must be a legacy leave-one-out scorer, got variant={teacher_model.model_variant}."
        )

    for param in teacher_model.parameters():
        param.requires_grad = False

    teacher_model.to(teacher_device)
    if teacher_device.type == "cuda" and amp_dtype is not None:
        teacher_model.to(dtype=amp_dtype)
    teacher_model.eval()
    return teacher_model


def run_teacher_forward(
    teacher_model,
    batch,
    teacher_device: torch.device,
    amp_dtype=None,
    micro_batch_size: int = 16,
):
    teacher_scores = []
    input_ids = batch["teacher_input_ids"]
    attention_mask = batch["teacher_attention_mask"]

    with torch.inference_mode():
        for start_idx in range(0, input_ids.size(0), micro_batch_size):
            ids = input_ids[start_idx : start_idx + micro_batch_size].to(
                teacher_device,
                non_blocking=teacher_device.type == "cuda",
            )
            mask = attention_mask[start_idx : start_idx + micro_batch_size].to(
                teacher_device,
                non_blocking=teacher_device.type == "cuda",
            )
            with get_autocast_context(teacher_device, amp_dtype):
                logits, _ = teacher_model(input_ids=ids, attention_mask=mask)
            teacher_scores.append(logits.float().cpu())
            del ids, mask, logits

    if not teacher_scores:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(teacher_scores, dim=0)


def compute_conservative_amortized_loss(
    student_model,
    teacher_model,
    batch,
    loss_criterion,
    device,
    teacher_device,
    student_amp_dtype=None,
    teacher_amp_dtype=None,
    teacher_micro_batch_size: int = 16,
    sentence_bucket_weights=None,
):
    teacher_scores = run_teacher_forward(
        teacher_model=teacher_model,
        batch=batch,
        teacher_device=teacher_device,
        amp_dtype=teacher_amp_dtype,
        micro_batch_size=teacher_micro_batch_size,
    )

    with get_autocast_context(device, student_amp_dtype):
        student_outputs = student_model(
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            sentence_token_mask=batch["sentence_token_mask"].to(device, non_blocking=True),
        )
    student_outputs = _prepare_student_outputs_for_loss(student_outputs)

    example_weights = None
    if sentence_bucket_weights is not None:
        example_weights = resolve_example_weights(batch["sentence_counts"], sentence_bucket_weights, device)

    loss = loss_criterion(
        student_chunk_logits=student_outputs["chunk_logits"],
        student_sentence_deltas=student_outputs["sentence_deltas"],
        sentence_valid_mask=student_outputs["sentence_valid_mask"],
        sentence_labels=batch["sentence_labels"].to(device, non_blocking=True),
        doc_labels=batch["doc_labels"].to(device, non_blocking=True),
        example_ids=batch["example_ids"],
        teacher_scores=teacher_scores,
        teacher_origin_ids=batch["teacher_origin_ids"],
        teacher_context_indices=batch["teacher_context_indices"],
        example_weights=example_weights,
    )
    return loss


def train(args):
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    amp_dtype = resolve_amp_dtype(device, args.amp_dtype)
    if amp_dtype is None:
        print("Automatic mixed precision disabled.")
    else:
        print(f"Using AMP dtype: {amp_dtype}")

    teacher_device = resolve_teacher_device(device, args.teacher_device)
    teacher_amp_dtype = amp_dtype if teacher_device.type == "cuda" else None
    teacher_max_length = args.teacher_max_seq_length or args.max_seq_length

    print(f"Loading student tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Amortized training requires a fast tokenizer with offset mappings.")

    print(f"Loading teacher tokenizer: {args.teacher_model_path}")
    teacher_tokenizer = load_tokenizer_with_fallback(args.teacher_model_path)

    print(f"Loading data from: {args.data_path}")
    with open(args.data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    split_rng = random.Random(args.split_seed)
    split_rng.shuffle(raw_data)
    print(f"Shuffled data before split with seed={args.split_seed}.")

    split_idx = int(len(raw_data) * 0.9)
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:]
    print(f"Data split: {len(train_data)} train, {len(val_data)} validation examples.")
    sentence_bucket_weights = build_sentence_bucket_weights()
    print(f"Train sentence buckets: {format_sentence_bucket_stats(summarize_sentence_buckets(train_data))}")
    print(f"Train bucket loss weights: {format_sentence_bucket_weights(sentence_bucket_weights)}")

    label_tag = "label_f" if args.labelf else "label"
    if args.labelf:
        print("Using label_f for hard+soft labels.")

    collate_wrapper = functools.partial(
        collate_fn_amortized_with_teacher,
        student_tokenizer=tokenizer,
        teacher_tokenizer=teacher_tokenizer,
        max_length=args.max_seq_length,
        teacher_max_length=teacher_max_length,
        max_sents_for_removal=args.max_sents_for_removal,
        teacher_disable_title=args.teacher_disable_title,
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

    student_model = build_training_model(args, amp_dtype)
    teacher_model = load_frozen_teacher(
        teacher_model_path=args.teacher_model_path,
        teacher_device=teacher_device,
        amp_dtype=teacher_amp_dtype,
        attn_implementation=args.teacher_attn_implementation,
    )

    total_params = sum(param.numel() for param in student_model.parameters())
    trainable_params = sum(param.numel() for param in student_model.parameters() if param.requires_grad)
    print(f"Student total params: {total_params}")
    print(f"Student trainable params: {trainable_params} ({100 * trainable_params / total_params:.2f}%)")

    student_model.to(device)

    loss_criterion = ConservativeAmortizedSentenceImportanceLoss(
        m1=args.margin_m1,
        m2=args.margin_m2,
        m3=args.margin_m3,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        distill_weight=args.distill_weight,
        no_answer_zero_weight=args.no_answer_zero_weight,
        bce_weight=args.bce_weight,
        bce_pos_weight=args.bce_pos_weight,
        distill_on_unanswerable=args.distill_on_unanswerable,
        reduction="mean",
    )

    optimizer = AdamW(
        [{"params": [p for p in student_model.parameters() if p.requires_grad], "lr": args.lr}],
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

    print("\n--- Starting Conservative Amortized LoRA Training ---")
    print(f"  Num Epochs = {args.num_epochs}")
    print(f"  Per-device Batch Size = {args.per_device_batch_size}")
    print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    print(f"  Effective Batch Size = {args.per_device_batch_size * args.gradient_accumulation_steps}")
    print(f"  Total Optimization Steps = {total_steps}")
    print(f"  Student max length = {args.max_seq_length}")
    print(f"  Teacher max length = {teacher_max_length}")
    print(f"  Teacher device = {teacher_device}")
    print(f"  Teacher micro-batch size = {args.teacher_micro_batch_size}")
    print(f"  Teacher title disabled = {args.teacher_disable_title}")
    print(f"  Max sentences for teacher redaction = {args.max_sents_for_removal}")
    print(f"  Validation selection: t_doc={args.val_t_doc}, min_delta={args.val_min_delta}, hard_gate={args.val_hard_gate}")
    print(f"  Top-K checkpoints = {args.top_k_checkpoints}")
    print("-" * 30)

    global_step = 0
    top_checkpoints = []
    validation_strategy = build_validation_strategy(args)
    raw_checkpoint_dir = None

    if args.saved_models:
        os.makedirs(args.saved_models, exist_ok=True)
        raw_checkpoint_dir = os.path.join(args.saved_models, "_raw_topk")
        shutil.rmtree(raw_checkpoint_dir, ignore_errors=True)
        os.makedirs(raw_checkpoint_dir, exist_ok=True)

    for epoch in range(args.num_epochs):
        student_model.train()
        optimizer.zero_grad(set_to_none=True)
        total_train_loss = 0.0
        peak_vram_gb = 0.0

        progress_bar = tqdm(
            enumerate(train_dataloader),
            total=len(train_dataloader),
            desc=f"Epoch {epoch + 1}/{args.num_epochs} Training",
            leave=False,
            dynamic_ncols=True,
            file=sys.stdout,
        )

        for step, batch in progress_bar:
            try:
                loss = compute_conservative_amortized_loss(
                    student_model=student_model,
                    teacher_model=teacher_model,
                    batch=batch,
                    loss_criterion=loss_criterion,
                    device=device,
                    teacher_device=teacher_device,
                    student_amp_dtype=amp_dtype,
                    teacher_amp_dtype=teacher_amp_dtype,
                    teacher_micro_batch_size=args.teacher_micro_batch_size,
                    sentence_bucket_weights=sentence_bucket_weights,
                )
            except Exception as exc:
                print(f"\nError during conservative amortized forward/loss pass at step {step}: {exc}")
                continue

            loss = loss / args.gradient_accumulation_steps
            if grad_scaler.is_enabled():
                grad_scaler.scale(loss).backward()
            else:
                loss.backward()

            current_vram_gb = cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0.0
            peak_vram_gb = max(peak_vram_gb, current_vram_gb)

            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_dataloader):
                if grad_scaler.is_enabled():
                    grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in student_model.parameters() if p.requires_grad],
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
                    "vram": f"{current_vram_gb:.1f}GB",
                }
            )

        avg_train_loss = total_train_loss / len(train_dataloader) if len(train_dataloader) > 0 else 0.0
        print(f"\nEpoch {epoch + 1} Average Training Loss: {avg_train_loss:.4f}")
        print(f"Epoch {epoch + 1} Peak VRAM Usage: {peak_vram_gb:.2f}GB")

        if val_examples:
            validation_metrics = validate_compression_metrics(
                student_model,
                val_examples,
                tokenizer,
                device,
                amp_dtype,
                args.val_max_seq_length,
                args.val_infer_batch_size,
                validation_strategy,
            )
            kept, rank = maybe_cache_top_checkpoint(
                model=student_model,
                epoch=epoch + 1,
                metrics=validation_metrics,
                top_checkpoints=top_checkpoints,
                raw_checkpoint_dir=raw_checkpoint_dir,
                top_k=args.top_k_checkpoints,
            )
            if kept:
                print(
                    f"Checkpoint from epoch {epoch + 1} entered top-{args.top_k_checkpoints} at rank {rank}."
                )
            else:
                print(
                    f"Epoch {epoch + 1} did not enter the top-{args.top_k_checkpoints} checkpoint set."
                )
        elif args.saved_models and args.top_k_checkpoints > 0 and epoch + 1 == args.num_epochs:
            kept, rank = maybe_cache_top_checkpoint(
                model=student_model,
                epoch=epoch + 1,
                metrics={
                    "critical_coverage": 0.0,
                    "doc_positive_recall": 0.0,
                    "critical_recall": 0.0,
                    "sentence_precision": 0.0,
                    "sentence_retention_rate": 0.0,
                    "positive_docs": 0,
                    "valid_critical_sentences": 0,
                    "predicted_positive_sentences": 0,
                    "valid_sentences": 0,
                },
                top_checkpoints=top_checkpoints,
                raw_checkpoint_dir=raw_checkpoint_dir,
                top_k=args.top_k_checkpoints,
            )
            if kept:
                print(f"Cached final epoch {epoch + 1} because no validation split was available.")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del teacher_model
    del student_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    save_ranked_checkpoints(top_checkpoints, args, amp_dtype, tokenizer)

    if raw_checkpoint_dir is not None:
        shutil.rmtree(raw_checkpoint_dir, ignore_errors=True)

    print("\n--- Conservative Amortized LoRA Training finished. ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train amortized single-pass sentence importance model with a frozen legacy LOO teacher."
    )
    parser.add_argument("data_path", type=str, help="Path to the JSON data file.")
    parser.add_argument("--teacher_model_path", type=str, required=True, help="Path to a frozen legacy LOO checkpoint.")
    parser.add_argument("--saved_models", type=str, default="saved_amortized_conservative", help="Directory to save model checkpoints.")
    parser.add_argument("--split_seed", type=int, default=24, help="Random seed used to shuffle the JSON records before the train/validation split.")
    parser.add_argument("--max_seq_length", type=int, default=3072, help="Maximum student sequence length.")
    parser.add_argument("--teacher_max_seq_length", type=int, default=None, help="Maximum teacher sequence length. Defaults to student max length.")
    parser.add_argument("--max_sents_for_removal", type=int, default=60, help="Maximum number of teacher redactions per example.")
    parser.add_argument("--teacher_micro_batch_size", type=int, default=16, help="Teacher forward micro-batch size for redacted contexts.")
    parser.add_argument("--teacher_device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--teacher_attn_implementation", type=str, default="auto", choices=["auto", "none", "sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--teacher_disable_title", action="store_true", help="Strip titles from teacher inputs if the legacy checkpoint was trained without titles.")
    parser.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-large", help="Base HuggingFace model for the student.")
    parser.add_argument("--num_pooling_heads", type=int, default=8, help="Number of pooling heads.")
    parser.add_argument("--dropout_rate", type=float, default=0.1, help="Dropout rate for custom heads.")
    parser.add_argument("--lora_r", type=int, default=64, help="LoRA attention dimension (rank).")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha scaling parameter.")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout probability.")
    parser.add_argument("--gradient_checkpointing", nargs="?", const=True, default=False, type=parse_optional_bool, help="Enable gradient checkpointing in the base model. Defaults to off")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2", choices=["none", "sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=6, help="Number of training epochs.")
    parser.add_argument("--per_device_batch_size", type=int, default=24, help="Batch size per GPU.")
    parser.add_argument("--val_infer_batch_size", type=int, default=24, help="Batch size for compressor-style validation inference.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument("--amp_dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "none"], help="Autocast dtype for CUDA. 'auto' prefers bfloat16 when supported.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-8, help="AdamW epsilon.")
    parser.add_argument("--warmup_steps", type=int, default=100, help="Linear warmup steps.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm.")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--margin_m1", type=float, default=0.4, help="Critical-vs-noncritical ranking margin.")
    parser.add_argument("--margin_m2", type=float, default=0.4, help="Minimum critical delta margin.")
    parser.add_argument("--margin_m3", type=float, default=0.02, help="Maximum non-critical delta slack before penalty.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Weight for ranking loss.")
    parser.add_argument("--beta", type=float, default=1.0, help="Weight for critical-delta loss.")
    parser.add_argument("--gamma", type=float, default=1.0, help="Weight for non-critical delta loss.")
    parser.add_argument("--distill_weight", type=float, default=1.0, help="Weight for frozen-teacher delta distillation.")
    parser.add_argument("--no_answer_zero_weight", type=float, default=1.0, help="Weight for zero-anchoring deltas on clue-free chunks.")
    parser.add_argument("--distill_on_unanswerable", action="store_true", help="Also distill no-answer teacher deltas instead of relying only on zero-anchor.")
    parser.add_argument("--bce_weight", type=float, default=0.75)
    parser.add_argument("--bce_pos_weight", type=float, default=6.0)
    parser.add_argument("--val_max_seq_length", type=int, default=3072)
    parser.add_argument("--val_t_doc", type=float, default=0.08)
    parser.add_argument("--val_min_delta", type=float, default=0.01)
    parser.add_argument("--val_hard_gate", nargs="?", const=True, default=True, type=parse_optional_bool)
    parser.add_argument("--top_k_checkpoints", type=int, default=3)
    parser.add_argument("--labelf", action="store_true")

    train(parser.parse_args())

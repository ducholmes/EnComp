import argparse
from contextlib import nullcontext
import functools
import gc
import json
import os
import random
import shutil
import sys
import warnings

import torch
import torch.cuda as cuda
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from amortized_data import AmortizedSentImpSet, build_amortized_student_batch, collate_fn_amortized_sent_imp
from infer_m3 import AdaptiveThresholdStrategy, DocFirstInferenceStrategy
from loss_amortized import AmortizedSentenceImportanceLoss
from model3 import TextProbNet


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision("medium")

SENTENCE_BUCKET_ORDER = ("under_3", "3_8", "9_15", "16_plus")
SENTENCE_BUCKET_WEIGHTS = {
    "under_3": 1.0,
    "3_8": 1.0,
    "9_15": 1.2,
    "16_plus": 1.1,
}


def resolve_amp_dtype(device, amp_dtype_name):
    if device.type != "cuda" or amp_dtype_name == "none":
        return None

    if amp_dtype_name == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if amp_dtype_name == "bfloat16":
        return torch.bfloat16
    if amp_dtype_name == "float16":
        return torch.float16

    raise ValueError(f"Unsupported amp_dtype: {amp_dtype_name}")


def parse_optional_bool(value):
    if value is None or isinstance(value, bool):
        return True if value is None else value
    return value.strip().lower() not in {"0", "false", "no", "off"}


def get_sentence_bucket(sentence_count):
    if sentence_count < 3:
        return "under_3"
    if sentence_count <= 8:
        return "3_8"
    if sentence_count <= 15:
        return "9_15"
    return "16_plus"


def build_sentence_bucket_weights():
    for bucket_name, weight in SENTENCE_BUCKET_WEIGHTS.items():
        if weight <= 0:
            raise ValueError(f"Bucket weight for {bucket_name} must be > 0, got {weight}.")
    return dict(SENTENCE_BUCKET_WEIGHTS)


def summarize_sentence_buckets(data):
    bucket_counts = {bucket_name: 0 for bucket_name in SENTENCE_BUCKET_ORDER}
    for example in data:
        bucket_counts[get_sentence_bucket(len(example.get("sentences", [])))] += 1
    return bucket_counts


def format_sentence_bucket_stats(bucket_counts):
    total = sum(bucket_counts.values())
    parts = []
    for bucket_name in SENTENCE_BUCKET_ORDER:
        count = bucket_counts[bucket_name]
        share = (100.0 * count / total) if total > 0 else 0.0
        parts.append(f"{bucket_name}={count} ({share:.1f}%)")
    return ", ".join(parts)


def format_sentence_bucket_weights(bucket_weights):
    return ", ".join(f"{bucket_name}={bucket_weights[bucket_name]:.2f}" for bucket_name in SENTENCE_BUCKET_ORDER)


def resolve_example_weights(sentence_counts, bucket_weights, device):
    weights = [bucket_weights[get_sentence_bucket(int(sentence_count))] for sentence_count in sentence_counts.tolist()]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def get_autocast_context(device, amp_dtype):
    if device.type != "cuda" or amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def _prepare_student_outputs_for_loss(student_outputs):
    return {
        "chunk_logits": student_outputs["chunk_logits"].float(),
        "sentence_deltas": student_outputs["sentence_deltas"].float(),
        "sentence_valid_mask": student_outputs["sentence_valid_mask"],
    }


def resolve_model_runtime(args, amp_dtype, for_serialization=False):
    effective_attn_implementation = args.attn_implementation if args.attn_implementation != "none" else None
    effective_gradient_checkpointing = args.gradient_checkpointing
    model_torch_dtype = None

    if for_serialization:
        effective_attn_implementation = "eager"
        effective_gradient_checkpointing = False
        model_torch_dtype = amp_dtype
    else:
        if effective_attn_implementation == "flash_attention_2" and amp_dtype is None:
            warnings.warn(
                "flash_attention_2 requires CUDA mixed precision. Falling back to eager attention."
            )
            effective_attn_implementation = "eager"
        model_torch_dtype = amp_dtype if effective_attn_implementation == "flash_attention_2" else None

    return effective_attn_implementation, effective_gradient_checkpointing, model_torch_dtype


def build_training_model(args, amp_dtype, for_serialization=False):
    effective_attn_implementation, effective_gradient_checkpointing, model_torch_dtype = resolve_model_runtime(
        args,
        amp_dtype,
        for_serialization=for_serialization,
    )

    model = TextProbNet(
        model_name=args.model_name,
        dropout_rate=args.dropout_rate,
        num_pooling_heads=args.num_pooling_heads,
        model_variant="amortized",
        attn_implementation=effective_attn_implementation,
        gradient_checkpointing=effective_gradient_checkpointing,
        torch_dtype=model_torch_dtype,
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"],
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    model.bert = get_peft_model(model.bert, lora_config)

    for name, param in model.named_parameters():
        if "lora_" in name or not name.startswith("bert."):
            param.requires_grad = True
        else:
            param.requires_grad = False

    return model


def run_teacher_forward(model, batch, device, amp_dtype=None):
    was_training = model.training
    model.eval()
    with torch.no_grad():
        with get_autocast_context(device, amp_dtype):
            teacher_scores, _ = model(
                input_ids=batch["teacher_input_ids"].to(device, non_blocking=True),
                attention_mask=batch["teacher_attention_mask"].to(device, non_blocking=True),
            )
    if was_training:
        model.train()
    return teacher_scores.float()


def compute_amortized_loss(model, batch, loss_criterion, device, amp_dtype=None, sentence_bucket_weights=None):
    teacher_scores = run_teacher_forward(model, batch, device, amp_dtype=amp_dtype)

    with get_autocast_context(device, amp_dtype):
        student_outputs = model(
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
        teacher_scores=teacher_scores.detach(),
        teacher_origin_ids=batch["teacher_origin_ids"],
        teacher_context_indices=batch["teacher_context_indices"],
        example_weights=example_weights,
    )

    return loss


def build_validation_strategy(args):
    base_strategy = AdaptiveThresholdStrategy(min_delta_threshold=args.val_min_delta)
    return DocFirstInferenceStrategy(
        base_strategy=base_strategy,
        T_doc=args.val_t_doc,
        hard_gate=args.val_hard_gate,
    )


def validate_compression_metrics(
    model,
    val_examples,
    tokenizer,
    device,
    amp_dtype,
    max_length,
    infer_batch_size,
    strategy,
):
    model.eval()
    total_valid_sentences = 0
    total_predicted_positive = 0
    total_valid_critical = 0
    total_retained_critical = 0
    positive_docs = 0
    doc_positive_hits = 0
    coverage_sum = 0.0

    progress_bar = tqdm(
        range(0, len(val_examples), infer_batch_size),
        desc="Validation (compressor)",
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    )

    with torch.inference_mode():
        for start_idx in progress_bar:
            batch_examples = val_examples[start_idx : start_idx + infer_batch_size]
            try:
                batch = build_amortized_student_batch(
                    batch_of_examples=batch_examples,
                    tokenizer=tokenizer,
                    max_length=max_length,
                )
                with get_autocast_context(device, amp_dtype):
                    student_outputs = model(
                        input_ids=batch["input_ids"].to(device, non_blocking=True),
                        attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                        sentence_token_mask=batch["sentence_token_mask"].to(device, non_blocking=True),
                    )
                student_outputs = _prepare_student_outputs_for_loss(student_outputs)
                chunk_logits = student_outputs["chunk_logits"].cpu()
                sentence_deltas = student_outputs["sentence_deltas"].cpu()
                sentence_valid_mask = student_outputs["sentence_valid_mask"].cpu()
                sentence_labels = batch["sentence_labels"]

                for row_idx in range(len(batch_examples)):
                    labels = sentence_labels[row_idx]
                    valid_mask = sentence_valid_mask[row_idx] & (labels >= 0)
                    valid_indices = valid_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
                    if not valid_indices:
                        continue

                    total_valid_sentences += len(valid_indices)

                    gold_critical_mask = valid_mask & (labels == 1)
                    num_valid_critical = int(gold_critical_mask.sum().item())

                    dense_deltas = {
                        dense_idx: float(sentence_deltas[row_idx, original_idx].item())
                        for dense_idx, original_idx in enumerate(valid_indices)
                    }
                    dense_predictions = strategy.predict_critical_sentences(
                        deltas=dense_deltas,
                        p0=float(chunk_logits[row_idx].item()),
                    )

                    predicted_positive_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
                    for dense_idx, original_idx in enumerate(valid_indices):
                        if dense_idx < len(dense_predictions) and dense_predictions[dense_idx] == "yes":
                            predicted_positive_mask[original_idx] = True

                    kept_count = int(predicted_positive_mask.sum().item())
                    retained_critical = int((predicted_positive_mask & gold_critical_mask).sum().item())

                    total_predicted_positive += kept_count
                    total_valid_critical += num_valid_critical
                    total_retained_critical += retained_critical

                    if num_valid_critical > 0:
                        positive_docs += 1
                        coverage_sum += retained_critical / num_valid_critical
                        if retained_critical > 0:
                            doc_positive_hits += 1

                current_coverage = coverage_sum / positive_docs if positive_docs > 0 else 0.0
                current_doc_recall = doc_positive_hits / positive_docs if positive_docs > 0 else 0.0
                current_retention = (
                    total_predicted_positive / total_valid_sentences if total_valid_sentences > 0 else 0.0
                )
                progress_bar.set_postfix(
                    {
                        "coverage": f"{current_coverage:.4f}",
                        "doc_recall": f"{current_doc_recall:.4f}",
                        "retain": f"{current_retention:.4f}",
                    }
                )
            except Exception as exc:
                print(f"\nError during validation: {exc}")
                progress_bar.set_postfix({"metrics": "Error"})

    critical_coverage = coverage_sum / positive_docs if positive_docs > 0 else 0.0
    doc_positive_recall = doc_positive_hits / positive_docs if positive_docs > 0 else 0.0
    critical_recall = total_retained_critical / total_valid_critical if total_valid_critical > 0 else 0.0
    sentence_retention_rate = total_predicted_positive / total_valid_sentences if total_valid_sentences > 0 else 0.0
    sentence_precision = total_retained_critical / total_predicted_positive if total_predicted_positive > 0 else 0.0

    metrics = {
        "critical_coverage": critical_coverage,
        "doc_positive_recall": doc_positive_recall,
        "critical_recall": critical_recall,
        "sentence_precision": sentence_precision,
        "sentence_retention_rate": sentence_retention_rate,
        "positive_docs": positive_docs,
        "valid_critical_sentences": total_valid_critical,
        "predicted_positive_sentences": total_predicted_positive,
        "valid_sentences": total_valid_sentences,
    }
    print(
        "Validation metrics: "
        f"critical_coverage={critical_coverage:.4f}, "
        f"doc_positive_recall={doc_positive_recall:.4f}, "
        f"critical_recall={critical_recall:.4f}, "
        f"sentence_precision={sentence_precision:.4f}, "
        f"sentence_retention_rate={sentence_retention_rate:.4f}"
    )
    return metrics


def get_checkpoint_selection_key(metrics):
    return (
        metrics["critical_coverage"],
        metrics["doc_positive_recall"],
        metrics["critical_recall"],
        -metrics["sentence_retention_rate"],
    )


def maybe_cache_top_checkpoint(model, epoch, metrics, top_checkpoints, raw_checkpoint_dir, top_k):
    selection_key = get_checkpoint_selection_key(metrics)

    if top_k <= 0:
        return False, None

    if len(top_checkpoints) >= top_k and selection_key <= top_checkpoints[-1]["selection_key"]:
        return False, None

    snapshot_path = None
    if raw_checkpoint_dir is not None:
        snapshot_path = os.path.join(raw_checkpoint_dir, f"epoch_{epoch:03d}.pt")
        torch.save(
            {
                "epoch": epoch,
                "metrics": metrics,
                "state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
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
        if removed.get("snapshot_path") and os.path.exists(removed["snapshot_path"]):
            os.remove(removed["snapshot_path"])

    rank = next(
        idx + 1
        for idx, item in enumerate(top_checkpoints)
        if item["epoch"] == epoch and item["selection_key"] == selection_key
    )
    return True, rank


def save_ranked_checkpoints(top_checkpoints, args, amp_dtype, tokenizer):
    if not args.saved_models or not top_checkpoints:
        return

    ranking_payload = []

    for rank, checkpoint in enumerate(top_checkpoints, start=1):
        snapshot = torch.load(checkpoint["snapshot_path"], map_location="cpu")
        save_model = build_training_model(args, amp_dtype, for_serialization=True)
        save_model.load_state_dict(snapshot["state_dict"], strict=True)
        save_model.merge_lora_weights()

        output_path = os.path.join(args.saved_models, f"rank_{rank}_epoch_{checkpoint['epoch']}")
        os.makedirs(output_path, exist_ok=True)
        save_model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        torch.save({k: v for k, v in vars(args).items()}, os.path.join(output_path, "training_args.bin"))

        with open(os.path.join(output_path, "selection_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(checkpoint["metrics"], f, indent=2)

        ranking_payload.append(
            {
                "rank": rank,
                "epoch": checkpoint["epoch"],
                "metrics": checkpoint["metrics"],
                "path": output_path,
            }
        )
        print(f"Saved ranked checkpoint #{rank} from epoch {checkpoint['epoch']} to {output_path}")

        del save_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(os.path.join(args.saved_models, "checkpoint_ranking.json"), "w", encoding="utf-8") as f:
        json.dump(ranking_payload, f, indent=2)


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

    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Amortized training requires a fast tokenizer with offset mappings.")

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

    if args.labelf:
        print("Using label_f for hard+soft labels.")
        label_tag = "label_f"
    else:
        label_tag = "label"

    collate_wrapper = functools.partial(
        collate_fn_amortized_sent_imp,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
        max_sents_for_removal=args.max_sents_for_removal,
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

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"Total params: {total_params}")
    print(f"Trainable params: {trainable_params} ({100 * trainable_params / total_params:.2f}%)")

    model.to(device)

    loss_criterion = AmortizedSentenceImportanceLoss(
        rank_margin=args.rank_margin,
        rank_weight=args.rank_weight,
        zero_anchor_weight=args.zero_anchor_weight,
        distill_weight=args.distill_weight,
        bce_weight=args.bce_weight,
        reduction="mean",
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

    print("\n--- Starting Amortized LoRA Training ---")
    print(f"  Num Epochs = {args.num_epochs}")
    print(f"  Per-device Batch Size = {args.per_device_batch_size}")
    print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    print(f"  Effective Batch Size = {args.per_device_batch_size * args.gradient_accumulation_steps}")
    print(f"  Total Optimization Steps = {total_steps}")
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
        model.train()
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
                loss = compute_amortized_loss(
                    model,
                    batch,
                    loss_criterion,
                    device,
                    amp_dtype=amp_dtype,
                    sentence_bucket_weights=sentence_bucket_weights,
                )
            except Exception as exc:
                print(f"\nError during amortized forward/loss pass at step {step}: {exc}")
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
                    "vram": f"{current_vram_gb:.1f}GB",
                }
            )

        avg_train_loss = total_train_loss / len(train_dataloader) if len(train_dataloader) > 0 else 0.0
        print(f"\nEpoch {epoch + 1} Average Training Loss: {avg_train_loss:.4f}")
        print(f"Epoch {epoch + 1} Peak VRAM Usage: {peak_vram_gb:.2f}GB")

        if val_examples:
            validation_metrics = validate_compression_metrics(
                model,
                val_examples,
                tokenizer,
                device,
                amp_dtype,
                args.val_max_seq_length,
                args.val_infer_batch_size,
                validation_strategy,
            )
            kept, rank = maybe_cache_top_checkpoint(
                model=model,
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

            if top_checkpoints:
                current_best = top_checkpoints[0]
                best_metrics = current_best["metrics"]
                print(
                    "Current best checkpoint: "
                    f"epoch={current_best['epoch']}, "
                    f"critical_coverage={best_metrics['critical_coverage']:.4f}, "
                    f"doc_positive_recall={best_metrics['doc_positive_recall']:.4f}, "
                    f"critical_recall={best_metrics['critical_recall']:.4f}, "
                    f"sentence_retention_rate={best_metrics['sentence_retention_rate']:.4f}"
                )
        elif args.saved_models and args.top_k_checkpoints > 0 and epoch + 1 == args.num_epochs:
            kept, rank = maybe_cache_top_checkpoint(
                model=model,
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

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    save_ranked_checkpoints(top_checkpoints, args, amp_dtype, tokenizer)

    if raw_checkpoint_dir is not None:
        shutil.rmtree(raw_checkpoint_dir, ignore_errors=True)

    print("\n--- Amortized LoRA Training finished. ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train amortized single-pass sentence importance model with LoRA")
    parser.add_argument("data_path", type=str, help="Path to the JSON data file.")
    parser.add_argument("--saved_models", type=str, default="saved_amortized", help="Directory to save model checkpoints.")
    parser.add_argument("--split_seed", type=int, default=24, help="Random seed used to shuffle the JSON records before the train/validation split.")
    parser.add_argument("--max_seq_length", type=int, default=3072, help="Maximum sequence length.")
    parser.add_argument("--max_sents_for_removal", type=int, default=60, help="Maximum number of teacher redactions per example.")
    parser.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-large", help="Base HuggingFace model.")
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
    parser.add_argument("--rank_margin", type=float, default=0.35, help="Margin between critical and non-critical sentence deltas.")
    parser.add_argument("--rank_weight", type=float, default=1.5, help="Weight for pairwise ranking between critical and non-critical deltas.")
    parser.add_argument("--zero_anchor_weight", type=float, default=1.0, help="Weight for pulling non-critical or clue-free sentence deltas toward zero.")
    parser.add_argument("--distill_weight", type=float, default=1.0)
    parser.add_argument("--bce_weight", type=float, default=0.6)
    parser.add_argument("--val_max_seq_length", type=int, default=3072)
    parser.add_argument("--val_t_doc", type=float, default=0.08)
    parser.add_argument("--val_min_delta", type=float, default=0.01)
    parser.add_argument("--val_hard_gate", nargs="?", const=True, default=True, type=parse_optional_bool)
    parser.add_argument("--top_k_checkpoints", type=int, default=3)
    parser.add_argument("--labelf", action="store_true")

    train(parser.parse_args())

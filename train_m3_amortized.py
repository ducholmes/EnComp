import argparse
import functools
import gc
import json
import os
import sys

import torch
import torch.cuda as cuda
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from amortized_data import AmortizedSentImpSet, collate_fn_amortized_sent_imp
from loss_amortized import AmortizedSentenceImportanceLoss
from model3 import TextProbNet


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision("medium")


def run_teacher_forward(model, batch, device):
    was_training = model.training
    model.eval()
    with torch.no_grad():
        teacher_scores, _ = model(
            input_ids=batch["teacher_input_ids"].to(device, non_blocking=True),
            attention_mask=batch["teacher_attention_mask"].to(device, non_blocking=True),
        )
    if was_training:
        model.train()
    return teacher_scores


def compute_amortized_loss(model, batch, loss_criterion, device):
    teacher_scores = run_teacher_forward(model, batch, device)

    student_outputs = model(
        input_ids=batch["input_ids"].to(device, non_blocking=True),
        attention_mask=batch["attention_mask"].to(device, non_blocking=True),
        sentence_token_mask=batch["sentence_token_mask"].to(device, non_blocking=True),
    )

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
    )

    return loss


def validate_model(model, val_dataloader, loss_criterion, device):
    model.eval()
    total_val_loss = 0.0
    progress_bar = tqdm(
        val_dataloader,
        desc="Validation",
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    )

    with torch.no_grad():
        for batch in progress_bar:
            try:
                student_outputs = model(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    sentence_token_mask=batch["sentence_token_mask"].to(device, non_blocking=True),
                )
                teacher_scores, _ = model(
                    input_ids=batch["teacher_input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["teacher_attention_mask"].to(device, non_blocking=True),
                )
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
                )
                total_val_loss += loss.item()
                progress_bar.set_postfix({"val_loss": f"{loss.item():.4f}"})
            except Exception as exc:
                print(f"\nError during validation: {exc}")
                progress_bar.set_postfix({"val_loss": "Error"})

    avg_val_loss = total_val_loss / len(val_dataloader) if len(val_dataloader) > 0 else 0.0
    print(f"Average Validation Loss: {avg_val_loss:.4f}")
    return avg_val_loss


def train(args):
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    print(f"Loading data from: {args.data_path}")
    with open(args.data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if args.checkvram:
        print("Sorting data by context length (longest first)...")
        raw_data.sort(key=lambda x: len(x.get("full_context", "")), reverse=True)

    split_idx = int(len(raw_data) * 0.9)
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:]
    print(f"Data split: {len(train_data)} train, {len(val_data)} validation examples.")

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

    train_dataloader = DataLoader(
        AmortizedSentImpSet(train_data, label_tag=label_tag),
        batch_size=args.per_device_batch_size,
        collate_fn=collate_wrapper,
        shuffle=not args.checkvram,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    val_dataloader = None
    if val_data:
        val_dataloader = DataLoader(
            AmortizedSentImpSet(val_data, label_tag=label_tag),
            batch_size=args.per_device_batch_size,
            collate_fn=collate_wrapper,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

    model = TextProbNet(
        model_name=args.model_name,
        dropout_rate=args.dropout_rate,
        num_pooling_heads=args.num_pooling_heads,
        model_variant="amortized",
        attn_implementation=args.attn_implementation if args.attn_implementation != "none" else None,
        gradient_checkpointing=args.gradient_checkpointing,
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

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"Total params: {total_params}")
    print(f"Trainable params: {trainable_params} ({100 * trainable_params / total_params:.2f}%)")

    model.to(device)

    loss_criterion = AmortizedSentenceImportanceLoss(
        m1=args.margin_m1,
        m2=args.margin_m2,
        m3=args.margin_m3,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        distill_weight=args.distill_weight,
        bce_weight=args.bce_weight,
        clue_free_calibration_weight=args.clue_free_calibration_weight,
        reduction="mean",
    )

    optimizer = AdamW(
        [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}],
        lr=args.lr,
        eps=args.adam_epsilon,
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
    print("-" * 30)

    global_step = 0
    best_val_loss = float("inf")
    best_state_dict = None
    best_epoch = None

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
                loss = compute_amortized_loss(model, batch, loss_criterion, device)
            except Exception as exc:
                print(f"\nError during amortized forward/loss pass at step {step}: {exc}")
                continue

            loss = loss / args.gradient_accumulation_steps
            loss.backward()

            current_vram_gb = cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0.0
            peak_vram_gb = max(peak_vram_gb, current_vram_gb)

            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_dataloader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm,
                )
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

        if val_dataloader:
            avg_val_loss = validate_model(model, val_dataloader, loss_criterion, device)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch + 1
                best_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                print(f"Validation improved. Cached checkpoint state from epoch {best_epoch}.")
            else:
                print(f"Validation loss did not improve (avg_val_loss: {avg_val_loss:.4f}).")
        else:
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_epoch = epoch + 1

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.saved_models:
        os.makedirs(args.saved_models, exist_ok=True)
        output_path = os.path.join(args.saved_models, f"epoch_{best_epoch or args.num_epochs}")
        os.makedirs(output_path, exist_ok=True)

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict, strict=True)

        model.merge_lora_weights()
        model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        torch.save({k: v for k, v in vars(args).items()}, os.path.join(output_path, "training_args.bin"))
        print(f"Saved merged amortized checkpoint to {output_path}")

    print("\n--- Amortized LoRA Training finished. ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train amortized single-pass sentence importance model with LoRA")
    parser.add_argument("data_path", type=str, help="Path to the JSON data file.")
    parser.add_argument("--saved_models", type=str, default="saved_amortized", help="Directory to save model checkpoints.")
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Maximum sequence length.")
    parser.add_argument("--max_sents_for_removal", type=int, default=54, help="Maximum number of teacher redactions per example.")
    parser.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-large", help="Base HuggingFace model.")
    parser.add_argument("--num_pooling_heads", type=int, default=8, help="Number of pooling heads.")
    parser.add_argument("--dropout_rate", type=float, default=0.1, help="Dropout rate for custom heads.")
    parser.add_argument("--lora_r", type=int, default=64, help="LoRA attention dimension (rank).")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha scaling parameter.")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout probability.")
    parser.add_argument("--gradient_checkpointing", default=True, help="Enable gradient checkpointing in base model.")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2", choices=["none", "sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--per_device_batch_size", type=int, default=1, help="Batch size per GPU.")
    parser.add_argument("--lr", type=float, default=8e-5, help="Learning rate.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-8, help="AdamW epsilon.")
    parser.add_argument("--warmup_steps", type=int, default=100, help="Linear warmup steps.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm.")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--margin_m1", type=float, default=0.35)
    parser.add_argument("--margin_m2", type=float, default=0.25)
    parser.add_argument("--margin_m3", type=float, default=0.06)
    parser.add_argument("--alpha", type=float, default=1.5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--distill_weight", type=float, default=1.0)
    parser.add_argument("--bce_weight", type=float, default=0.75)
    parser.add_argument("--clue_free_calibration_weight", type=float, default=0.25)
    parser.add_argument("--labelf", action="store_true", help="Train against sentence field 'label_f' instead of 'label'.")
    parser.add_argument("--checkvram", action="store_true")

    train(parser.parse_args())

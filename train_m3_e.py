import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)
import json
import functools
import argparse
from tqdm.auto import tqdm
import os, sys
import gc
import random

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from data_load_a import (
    SentImpSet,
    collate_fn_sent_imp,
)
from loss_capped import SentenceImportanceLoss
from model3 import TextProbNet

def get_stage_and_loss_params(epoch):
    """Gets the training stage and loss parameters for a given epoch."""
    # Epoch is 0-based
    if epoch < 2:
        # Stage 1: Focus on basic ranking and separation
        return 1, dict(m1=0.3, m2=0.2, m3=0.06, alpha=1.5, beta=2.0, gamma=0.4)
    elif epoch < 4:
        # Stage 2: Increase margins and penalties
        return 2, dict(m1=0.4, m2=0.3, m3=0.08, alpha=2.0, beta=2.0, gamma=0.5)
    else:
        # Stage 3: Fine-tuning with stricter constraints
        return 3, dict(m1=0.5, m2=0.35, m3=0.1, alpha=2.0, beta=2.5, gamma=0.6)

def create_length_based_dataloaders(train_data, tokenizer, args, collate_wrapper):
    length_bins = [
        (0, 250, 16),
        (250, 500, 8),
        (500, 1000, 4),
        (1000, 2000, 1)
    ]
    binned_data = [[] for _ in length_bins]
    for example in train_data:
        context_length = len(example.get('full_context', ''))
        assigned = False
        for i, (min_len, max_len, _) in enumerate(length_bins):
            if min_len <= context_length < max_len:
                binned_data[i].append(example)
                assigned = True
                break
        if not assigned:
            binned_data[-1].append(example)
    dataloaders = []
    for i in reversed(range(len(length_bins))):
        min_len, max_len, batch_size = length_bins[i]
        if len(binned_data[i]) > 0:
            dataset = SentImpSet(binned_data[i], tokenizer)
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                collate_fn=collate_wrapper,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=True if torch.cuda.is_available() else False,
            )
            dataloaders.append((dataloader, f"Bin_{i+1}_{min_len}-{max_len}"))
            print(f"  Created dataloader for bin {i+1}: {len(dataset)} examples, {len(dataloader)} batches")
    return dataloaders

def validate_model(model, val_dataloader, loss_criterion, device):
    model.eval()
    total_val_loss = 0.0
    val_progress_bar = tqdm(val_dataloader, desc="Validation", leave=False, dynamic_ncols=True, file=sys.stdout)
    with torch.no_grad():
        for batch in val_progress_bar:
            try:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                origin_ids = batch["origin_ids"]
                context_indices = batch["context_indices"]
                labels_map = batch["labels_map"]
                with autocast(device_type='cuda'):
                    probabilities, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = loss_criterion(
                        model_outputs=probabilities,
                        origin_ids=origin_ids,
                        context_indices=context_indices,
                        labels_map=labels_map,
                    )
                if isinstance(loss, torch.Tensor):
                    total_val_loss += loss.item()
                    val_progress_bar.set_postfix({"val_loss": f"{loss.item():.4f}"})
                else:
                    val_progress_bar.set_postfix({"val_loss": "N/A"})
            except Exception as e:
                print(f"\nError during validation forward/loss pass: {e}")
                val_progress_bar.set_postfix({"val_loss": "Error"})
            finally:
                del input_ids, attention_mask, probabilities, loss, batch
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
    pt_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using precision: {pt_dtype}")

    print(f"Loading tokenizer: {args.model_name}")
    try:
        if "deberta" in args.model_name.lower():
            tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
            print(f"Using slow tokenizer for DeBERTa model: {args.model_name}")
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    except Exception as e:
        print(f"Error loading tokenizer '{args.model_name}': {e}")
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

    split_idx = int(len(raw_data) * 0.9)
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:]
    print(f"Data split: {len(train_data)} train, {len(val_data)} validation examples.")

    if not train_data:
        print("Error: No training data after split.")
        return

    collate_wrapper = functools.partial(
        collate_fn_sent_imp,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
    )
    train_dataloaders = create_length_based_dataloaders(train_data, tokenizer, args, collate_wrapper)

    val_dataloader = None
    if val_data:
        val_dataset = SentImpSet(val_data, tokenizer)
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.per_device_batch_size,
            collate_fn=collate_wrapper,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True if device.type == "cuda" else False,
        )

    print(f"Loading base model structure: {args.model_name}")
    try:
        model = TextProbNet(
            model_name=args.model_name,
            dropout_rate=args.dropout_rate,
            num_pooling_heads=args.heads,
            attn_implementation=(
                args.attn_imp if args.attn_imp != "none" else None
            ),
            gradient_checkpointing=args.gradient_checkpointing,
        )
        print("Custom model structure loaded.")

        if "modernbert" in args.model_name.lower():
            target_modules = ["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"]
            print(f"Detected ModernBERT architecture, using target modules: {target_modules}")
        elif "deberta" in args.model_name.lower():
            target_modules = ["query_proj", "key_proj", "value_proj", "dense"]
            print(f"Detected DeBERTa architecture, using target modules: {target_modules}")
        else:
            target_modules = ["query_proj", "key_proj", "value_proj", "dense"]
            print(f"Unknown architecture for {args.model_name}, defaulting to DeBERTa target modules: {target_modules}")

        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=target_modules,
            task_type=TaskType.FEATURE_EXTRACTION
        )
        print(f"LoRA Config: r={lora_config.r}, alpha={lora_config.lora_alpha}, dropout={lora_config.lora_dropout}")

        print("Applying PEFT LoRA wrapper to the base transformer...")
        model.bert = get_peft_model(model.bert, lora_config)
        print("PEFT LoRA wrapper applied.")
        model.bert.print_trainable_parameters()

        for name, param in model.named_parameters():
            if 'lora_' not in name:
                if 'attention_pooling_head' in name or 'final_classifier' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            else:
                param.requires_grad = True

        print("Trainable parameters after explicit check:")
        total_params = 0
        trainable_params = 0
        for name, param in model.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        print(f"Total params: {total_params}")
        print(f"Trainable params: {trainable_params} ({100 * trainable_params / total_params:.2f}%)")

    except Exception as e:
        print(f"Error loading model or applying PEFT: {e}")
        import traceback
        traceback.print_exc()
        return

    model.to(device)
    print(f"Model (with LoRA) loaded to {device}.")

    total_batches_per_epoch = sum(len(dataloader) for dataloader, _ in train_dataloaders)
    num_update_steps_per_epoch = max(1, total_batches_per_epoch // args.gradient_accumulation_steps)
    total_steps = num_update_steps_per_epoch * args.num_epochs

    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad],
            "lr": args.lr,
        }
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.lr, eps=args.adam_epsilon)
    print("Optimizer created for trainable parameters (LoRA + Head).")

    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps
    )
    print("Scheduler created.")

    scaler = GradScaler()

    print("\n--- Starting LoRA Training (Staged Loss) ---")
    print(f"  Num Epochs = {args.num_epochs}")
    print(f"  Length-based binning = True")
    print(f"  Total batches per epoch = {total_batches_per_epoch}")
    print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    print(f"  Total Optimization Steps = {total_steps}")
    print(f"  Precision = {pt_dtype}")
    print(f"  Gradient Checkpointing = {args.gradient_checkpointing}")
    print(f"  Attention Implementation = {args.attn_imp}")
    print("-" * 30)

    global_step = 0
    best_val_loss_stage = {1: float("inf"), 2: float("inf"), 3: float("inf")}

    for epoch in range(args.num_epochs):
        stage, loss_params = get_stage_and_loss_params(epoch)
        print(f"\n[Stage {stage}] Epoch {epoch+1}/{args.num_epochs}: Using loss params: {loss_params}")

        loss_criterion = SentenceImportanceLoss(
            m1=loss_params["m1"], m2=loss_params["m2"], m3=loss_params["m3"],
            alpha=loss_params["alpha"], beta=loss_params["beta"], gamma=loss_params["gamma"],
            reduction="mean",
        )

        model.train()
        total_train_loss = 0.0
        total_processed_batches = 0

        shuffled_train_dataloaders = train_dataloaders.copy()
        random.shuffle(shuffled_train_dataloaders)

        for dataloader_idx, (dataloader, bin_name) in enumerate(shuffled_train_dataloaders):
            print(f"\nProcessing {bin_name} ({len(dataloader)} batches)")
            progress_bar = tqdm(
                enumerate(dataloader),
                total=len(dataloader),
                desc=f"Epoch {epoch+1}/{args.num_epochs} {bin_name}",
                leave=True, dynamic_ncols=True, file=sys.stdout
            )
            for step, batch in progress_bar:
                try:
                    input_ids = batch["input_ids"].to(device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                    origin_ids = batch["origin_ids"]
                    context_indices = batch["context_indices"]
                    labels_map = batch["labels_map"]
                except Exception as e:
                    print(f"\nError moving batch {step} data to device: {e}")
                    continue

                try:
                    with autocast(device_type='cuda'):
                        probabilities, _ = model(
                            input_ids=input_ids, attention_mask=attention_mask
                        )
                        loss = loss_criterion(
                            model_outputs=probabilities,
                            origin_ids=origin_ids,
                            context_indices=context_indices,
                            labels_map=labels_map,
                        )
                except Exception as e:
                    print(f"\nError during model forward pass (step {step}): {e}")
                    continue

                if isinstance(loss, torch.Tensor):
                    loss = loss / args.gradient_accumulation_steps
                else:
                    print(f"\nWarning: Loss is not a tensor at step {step}. Type: {type(loss)}. Skipping.")
                    continue

                scaler.scale(loss).backward()

                if (total_processed_batches + 1) % args.gradient_accumulation_steps == 0 or (
                    dataloader_idx == len(train_dataloaders) - 1 and step + 1 == len(dataloader)
                ):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        args.max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                if isinstance(loss, torch.Tensor):
                    accumulated_loss_value = loss.item() * args.gradient_accumulation_steps
                    total_train_loss += accumulated_loss_value
                    progress_bar.set_postfix({
                        "loss": f"{accumulated_loss_value:.4f}",
                        "avg_loss": f"{total_train_loss / (total_processed_batches + 1):.4f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                        "step": global_step
                    })
                else:
                    progress_bar.set_postfix({
                        "loss": "N/A",
                        "avg_loss": f"{total_train_loss / (total_processed_batches + 1):.4f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                        "step": global_step
                    })

                del input_ids, attention_mask, probabilities, loss, batch
                total_processed_batches += 1

        avg_train_loss = total_train_loss / total_processed_batches if total_processed_batches > 0 else 0.0
        print(f"\nEpoch {epoch+1} Average Training Loss: {avg_train_loss:.4f}")
        print(f"Epoch {epoch+1} Ending LR: {scheduler.get_last_lr()[0]:.2e}")

        if val_dataloader:
            avg_val_loss = validate_model(model, val_dataloader, loss_criterion, device)
            current_best_for_stage = best_val_loss_stage[stage]
            print(f"Current val loss: {avg_val_loss:.4f}, Best for Stage {stage}: {current_best_for_stage:.4f}")
            if avg_val_loss < current_best_for_stage:
                best_val_loss_stage[stage] = avg_val_loss
                if args.saved_models:
                    output_path = os.path.join(args.saved_models, f"stage{stage}_best")
                    os.makedirs(output_path, exist_ok=True)
                    print(f"Val improved for Stage {stage} (avg_val_loss: {avg_val_loss:.4f}). Saving model ckp to {output_path}")
                    try:
                        model.merge_lora_weights()
                        model.save_pretrained(output_path)
                        tokenizer.save_pretrained(output_path)
                        serializable_args = {k: v for k, v in vars(args).items()}
                        serializable_args['best_val_loss'] = avg_val_loss
                        serializable_args['stage'] = stage
                        torch.save(serializable_args, os.path.join(output_path, "training_args.bin"))
                        print(f"  - Full model, tokenizer, and training args saved to {output_path}")
                    except Exception as e:
                        print(f"Error saving checkpoint for epoch {epoch+1}: {e}")
                        import traceback
                        traceback.print_exc()
            else:
                print(f"Val loss did not improve for Stage {stage} (avg_val_loss: {avg_val_loss:.4f}). Model not saved.")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n--- LoRA Training finished. ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sentence Importance Model with LoRA (Staged Loss)")
    parser.add_argument("data_path", type=str, help="Path to the JSON data file.")
    parser.add_argument("--saved_models", type=str, default="saved", help="Directory to save model checkpoints.")
    parser.add_argument("--max_seq_length", type=int, default=2000, help="Maximum sequence length.")
    parser.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-large", help="Base HuggingFace model.")
    parser.add_argument("--dropout_rate", type=float, default=0.1, help="Dropout rate for the custom head.")
    parser.add_argument("--lora_r", type=int, default=64, help="LoRA attention dimension (rank).")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha scaling parameter.")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout probability.")
    parser.add_argument("--gradient_checkpointing", default=True, help="Enable gradient checkpointing in base model.")
    parser.add_argument("--attn_imp", type=str, default="flash_attention_2", choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--per_device_batch_size", type=int, default=1, help="Batch size for validation.")
    parser.add_argument("--lr", type=float, default=8e-5, help="Learning rate.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-8, help="AdamW epsilon.")
    parser.add_argument("--warmup_steps", type=int, default=150, help="Linear warmup steps.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm.")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--heads", type=int, default=8, help="Number of attention heads for pooling.")

    args = parser.parse_args()

    try:
        train(args)
    except Exception as e:
        print(f"\nAn unexpected error occurred during training: {e}")
        import traceback
        traceback.print_exc()
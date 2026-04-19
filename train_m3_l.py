import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
import torch.cuda as cuda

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

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision("medium")

from data_load_a import (
    SentImpSet,
    collate_fn_sent_imp,
)
from loss import SentenceImportanceLoss
from model3 import TextProbNet


def resolve_precision(precision: str, device: torch.device):
    """Resolve precision settings for a training run."""
    if device.type != "cuda" or precision == "fp32":
        return torch.float32, False, False

    if precision == "auto":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif precision == "bf16":
        amp_dtype = torch.bfloat16
    elif precision == "fp16":
        amp_dtype = torch.float16
    else:
        raise ValueError(f"Unknown precision: {precision}")

    return amp_dtype, True, amp_dtype == torch.float16


def forward_loss(model, loss_criterion, batch_tensors, device, amp_dtype, use_amp):
    input_ids, attention_mask, origin_ids, context_indices, labels_map = batch_tensors
    with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        probabilities, _ = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_criterion(
            model_outputs=probabilities,
            origin_ids=origin_ids,
            context_indices=context_indices,
            labels_map=labels_map,
        )
    return probabilities, loss


def validate_model(model, val_dataloader, loss_criterion, device, amp_dtype, use_amp):
    model.eval()
    total_val_loss = 0.0
    val_progress_bar = tqdm(val_dataloader, desc="Validation", leave=False, dynamic_ncols=True, file=sys.stdout)

    with torch.no_grad():
        for batch in val_progress_bar:
            input_ids = attention_mask = probabilities = loss = None
            try:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                origin_ids = batch["origin_ids"]
                context_indices = batch["context_indices"]
                labels_map = batch["labels_map"]

                probabilities, loss = forward_loss(
                    model=model,
                    loss_criterion=loss_criterion,
                    batch_tensors=(input_ids, attention_mask, origin_ids, context_indices, labels_map),
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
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
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    amp_dtype, use_amp, use_grad_scaler = resolve_precision(args.precision, device)
    print(f"Using precision: {amp_dtype} (autocast={use_amp}, grad_scaler={use_grad_scaler})")

    print(f"Loading tokenizer: {args.model_name}")
    try:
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

    # Sort data by full_context length if requested (longest first)
    if args.checkvram:
        print("Sorting training data by context length (longest first)...")
        raw_data.sort(key=lambda x: len(x.get("full_context", "")), reverse=True)
        print(f"Data sorted. Longest context: {len(raw_data[0].get('full_context', ''))} chars, "
              f"Shortest context: {len(raw_data[-1].get('full_context', ''))} chars")

    split_idx = int(len(raw_data) * 0.9)
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:]
    print(f"Data split: {len(train_data)} train, {len(val_data)} validation examples.")

    if not train_data:
        print("Error: No training data after split.")
        return

    label_tag = "label_f" if args.labelf else args.label_key
    if label_tag != "label":
        print(f"Using sentence label key: {label_tag}")

    collate_wrapper = functools.partial(
        collate_fn_sent_imp,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
    )

    train_dataset = SentImpSet(train_data, tokenizer, label_tag)
    
    # Disable shuffle when sorting by length
    shuffle_train = not args.checkvram
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_batch_size,
        collate_fn=collate_wrapper,
        shuffle=shuffle_train,
        num_workers=args.num_workers,
        pin_memory=True if device.type == "cuda" else False,
    )

    val_dataloader = None
    if val_data:
        val_dataset = SentImpSet(val_data, tokenizer, label_tag)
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
            attn_implementation=(
                args.attn_implementation if args.attn_implementation != "none" else None
            ),
            gradient_checkpointing=args.gradient_checkpointing,
        )
        print("Custom model structure loaded.")

        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"],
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

    loss_criterion = SentenceImportanceLoss(
        m1=args.margin_m1, m2=args.margin_m2, m3=args.margin_m3,
        alpha=args.alpha, beta=args.beta, gamma=args.gamma,
        reduction="mean",
    )
    print("Loss function created.")

    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad],
            "lr": args.lr,
        }
    ]
    optimizer = AdamW(
        optimizer_grouped_parameters,
        lr=args.lr,
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    print("Optimizer created for trainable parameters (LoRA + Head).")

    num_update_steps_per_epoch = max(1, len(train_dataloader) // args.gradient_accumulation_steps)
    total_steps = num_update_steps_per_epoch * args.num_epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps
    )
    print("Scheduler created.")

    scaler = GradScaler(device="cuda", enabled=use_grad_scaler)

    print("\n--- Starting LoRA Training ---")
    print(f"  Num Epochs = {args.num_epochs}")
    print(f"  Per-device Batch Size = {args.per_device_batch_size}")
    print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    print(f"  Effective Batch Size = {args.per_device_batch_size * args.gradient_accumulation_steps}")
    print(f"  Total Optimization Steps = {total_steps}")
    print(f"  Precision = {amp_dtype}")
    print(f"  Autocast = {use_amp}")
    print(f"  GradScaler = {use_grad_scaler}")
    print(f"  Weight decay = {args.weight_decay}")
    print(f"  Label key = {label_tag}")
    print(f"  Gradient Checkpointing = {args.gradient_checkpointing}")
    print(f"  Attention Implementation = {args.attn_implementation}")
    print(f"  Sort by length = {args.checkvram}")
    print(f"  Training shuffle = {shuffle_train}")
    print("-" * 30)

    global_step = 0
    best_val_loss = float("inf")
    
    for epoch in range(args.num_epochs):
        model.train()
        total_train_loss = 0.0
        peak_vram_gb = 0
        progress_bar = tqdm(
            enumerate(train_dataloader),
            total=len(train_dataloader),
            desc=f"Epoch {epoch+1}/{args.num_epochs} Training",
            leave=False, dynamic_ncols=True, file=sys.stdout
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
                probabilities, loss = forward_loss(
                    model=model,
                    loss_criterion=loss_criterion,
                    batch_tensors=(input_ids, attention_mask, origin_ids, context_indices, labels_map),
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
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
            current_vram_gb = cuda.memory_reserved() / 1024**3 if device.type == "cuda" else 0.0
            peak_vram_gb = max(peak_vram_gb, current_vram_gb)

            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_dataloader):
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
                    "avg_loss": f"{total_train_loss / (step + 1):.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                    "step": global_step,
                    "vram": f"{current_vram_gb:.1f}GB"
                })
            else:
                progress_bar.set_postfix({
                    "loss": "N/A",
                    "avg_loss": f"{total_train_loss / (step + 1):.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                    "step": global_step,
                    "vram": f"{current_vram_gb:.1f}GB"
                })

            del input_ids, attention_mask, probabilities, loss, batch

        avg_train_loss = total_train_loss / len(train_dataloader) if len(train_dataloader) > 0 else 0.0
        print(f"\nEpoch {epoch+1} Average Training Loss: {avg_train_loss:.4f}")
        print(f"Epoch {epoch+1} Ending LR: {scheduler.get_last_lr()[0]:.2e}")
        
        print(f"Epoch {epoch+1} Peak VRAM Usage: {peak_vram_gb:.2f}GB")

        # If validation data exists, run validation and save only if validation loss improves
        if val_dataloader:
            avg_val_loss = validate_model(
                model,
                val_dataloader,
                loss_criterion,
                device,
                amp_dtype,
                use_amp,
            )
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                if args.saved_models:
                    output_path = os.path.join(args.saved_models, f"epoch_{epoch+1}")
                    os.makedirs(output_path, exist_ok=True)
                    conf_file_path = os.path.join(output_path, "conf.txt")
                    with open(conf_file_path, "w", encoding="utf-8") as conf_file:
                        conf_file.write(f"precision: {args.precision}\n")
                        conf_file.write(f"amp_dtype: {amp_dtype}\n")
                        conf_file.write(f"label_key: {label_tag}\n")
                        conf_file.write(f"margin_m1: {args.margin_m1}\n")
                        conf_file.write(f"margin_m2: {args.margin_m2}\n")
                        conf_file.write(f"margin_m3: {args.margin_m3}\n")
                        conf_file.write(f"alpha: {args.alpha}\n")
                        conf_file.write(f"beta: {args.beta}\n")
                        conf_file.write(f"gamma: {args.gamma}\n")
                        conf_file.write(f"weight_decay: {args.weight_decay}\n")
                    print(f"Validation improved (avg_val_loss: {avg_val_loss:.4f}). Saving model checkpoint to {output_path}")
                    try:
                        # Merge LoRA weights into the base model
                        model.merge_lora_weights()
                        # Save the full model
                        model.save_pretrained(output_path)
                        tokenizer.save_pretrained(output_path)
                        serializable_args = {k: v for k, v in vars(args).items()}
                        torch.save(serializable_args, os.path.join(output_path, "training_args.bin"))
                        print(f"  - Full model, tokenizer, and training args saved to {output_path}")
                    except Exception as e:
                        print(f"Error saving checkpoint for epoch {epoch+1}: {e}")
                        import traceback
                        traceback.print_exc()
            else:
                print(f"Validation loss did not improve (avg_val_loss: {avg_val_loss:.4f}). Model not saved.")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n--- LoRA Training finished. ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sentence Importance Model with LoRA")

    parser.add_argument("data_path", type=str, help="Path to the JSON data file.")
    parser.add_argument("--saved_models", "-sm", type=str, default="saved", help="Directory to save model checkpoints.")
    parser.add_argument("--max_seq_length", type=int, default=2000, help="Maximum sequence length.")
    parser.add_argument("--model_name", "-m", type=str, default="answerdotai/ModernBERT-large", help="Base HuggingFace model.")
    parser.add_argument("--dropout_rate", type=float, default=0.1, help="Dropout rate for the custom head.")
    parser.add_argument("--lora_r", type=int, default=64, help="LoRA attention dimension (rank).")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha scaling parameter.")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout probability.")
    parser.add_argument("--gradient_checkpointing", default=True, help="Enable gradient checkpointing in base model.")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2", choices=["none", "sdpa", "flash_attention_2"])
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--per_device_batch_size", "-bs", type=int, default=1, help="Batch size per GPU (micro-batch).")
    parser.add_argument("--lr", type=float, default=8e-5, help="Learning rate.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-8, help="AdamW epsilon.")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="AdamW weight decay.")
    parser.add_argument("--warmup_steps", type=int, default=100, help="Linear warmup steps.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm.")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--precision", choices=["fp32", "auto", "bf16", "fp16"], default="fp32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label_key", type=str, default="label")
    parser.add_argument("--labelf", action="store_true", help="Shortcut for --label_key label_f.")
    parser.add_argument("--margin_m1", type=float, default=0.3)
    parser.add_argument("--margin_m2", type=float, default=0.2)
    parser.add_argument("--margin_m3", type=float, default=0.06)
    parser.add_argument("--alpha", type=float, default=1.5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.4)
    parser.add_argument("--checkvram", action="store_true")

    args = parser.parse_args()

    try:
        train(args)
    except Exception as e:
        print(f"\nAn unexpected error occurred during training: {e}")
        import traceback
        traceback.print_exc()

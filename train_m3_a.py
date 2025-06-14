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

from data_load_a import (
    SentImpSet,
    collate_fn_sent_imp,
)
from loss_a import SentenceImportanceLoss
from model3 import TextProbNet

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

def get_loss_params_for_epoch(epoch):
    """
    Returns loss parameters based on the current epoch (1-indexed).
    """
    if epoch <= 1:
        # Stage 1 (epoch 1)
        return {
            'm1': 0.3, 'm2': 0.2, 'm3': 0.06, 'm4': 0.25,
            'alpha': 1.5, 'beta': 2.5, 'gamma': 0.4, 'delta_weight': 0.8
        }
    elif epoch <= 3:  # Changed from 6 to 3
        # Stage 2 (epochs 2-3)
        return {
            'm1': 0.4, 'm2': 0.3, 'm3': 0.08, 'm4': 0.3,
            'alpha': 2.0, 'beta': 3.0, 'gamma': 0.5, 'delta_weight': 1.0
        }
    else:
        # Stage 3 (epochs 4+)
        return {
            'm1': 0.5, 'm2': 0.35, 'm3': 0.1, 'm4': 0.3,
            'alpha': 2.5, 'beta': 3.5, 'gamma': 0.5, 'delta_weight': 1.2
        }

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
        # For DeBERTa models, use slow tokenizer to avoid conversion issues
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
    if args.checkvram:
        # Sort training data by full_context length (longest first) to catch OOM early
        train_data.sort(key=lambda x: len(x.get('full_context', '')), reverse=True)

    if not train_data:
        print("Error: No training data after split.")
        return

    collate_wrapper = functools.partial(
        collate_fn_sent_imp,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
    )

    train_dataset = SentImpSet(train_data, tokenizer)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_batch_size,
        collate_fn=collate_wrapper,
        shuffle=not args.checkvram,  # Shuffle only if not checking VRAM
        num_workers=args.num_workers,
        pin_memory=True if device.type == "cuda" else False,
    )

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

        # Programmatically determine LoRA target modules based on model architecture
        if "modernbert" in args.model_name.lower():
            target_modules = ["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"]
            print(f"Detected ModernBERT architecture, using target modules: {target_modules}")
        elif "deberta" in args.model_name.lower():
            target_modules = ["query_proj", "key_proj", "value_proj", "dense"]
            print(f"Detected DeBERTa architecture, using target modules: {target_modules}")
        else:
            # Default fallback - try DeBERTa modules first, then ModernBERT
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

    # Remove the fixed loss_criterion creation - we'll create it dynamically
    
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad],
            "lr": args.lr,
        }
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.lr, eps=args.adam_epsilon)
    print("Optimizer created for trainable parameters (LoRA + Head).")

    num_update_steps_per_epoch = max(1, len(train_dataloader) // args.gradient_accumulation_steps)
    total_steps = num_update_steps_per_epoch * args.num_epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps
    )
    print("Scheduler created.")

    scaler = GradScaler()

    print("\n--- Starting LoRA Training ---")
    print(f"  Num Epochs = {args.num_epochs}")
    print(f"  Per-device Batch Size = {args.per_device_batch_size}")
    print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    print(f"  Effective Batch Size = {args.per_device_batch_size * args.gradient_accumulation_steps}")
    print(f"  Total Optimization Steps = {total_steps}")
    print(f"  Precision = {pt_dtype}")
    print(f"  Gradient Checkpointing = {args.gradient_checkpointing}")
    print(f"  Attention Implementation = {args.attn_imp}")
    print("-" * 30)

    global_step = 0
    # Track best validation loss for each stage separately
    best_val_loss_stage1 = float("inf")
    best_val_loss_stage2 = float("inf") 
    best_val_loss_stage3 = float("inf")
    current_loss_criterion = None
    
    for epoch in range(args.num_epochs):
        # Update loss parameters based on current epoch (1-indexed)
        loss_params = get_loss_params_for_epoch(epoch + 1)
        current_stage = 1 if epoch + 1 <= 1 else 2 if epoch + 1 <= 3 else 3
        
        # Update loss criterion at the beginning of each stage
        if current_loss_criterion is None or epoch == 0 or (epoch + 1) in [2, 4]:
            current_loss_criterion = SentenceImportanceLoss(
                m1=loss_params['m1'], m2=loss_params['m2'], m3=loss_params['m3'], m4=loss_params['m4'],
                alpha=loss_params['alpha'], beta=loss_params['beta'], 
                gamma=loss_params['gamma'], delta_weight=loss_params['delta_weight'],
                reduction="mean",
            )
            print(f"\nEpoch {epoch+1}: Updated loss parameters:")
            print(f"  Stage: {current_stage}")
            print(f"  Margins: m1={loss_params['m1']}, m2={loss_params['m2']}, m3={loss_params['m3']}, m4={loss_params['m4']}")
            print(f"  Weights: α={loss_params['alpha']}, β={loss_params['beta']}, γ={loss_params['gamma']}, δ={loss_params['delta_weight']}")
        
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
                with autocast(device_type='cuda'):
                    probabilities, _ = model(
                        input_ids=input_ids, attention_mask=attention_mask
                    )
                    loss = current_loss_criterion(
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
            current_vram_gb = cuda.memory_reserved() / 1024**3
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
                })
            else:
                progress_bar.set_postfix({
                    "loss": "N/A",
                    "avg_loss": f"{total_train_loss / (step + 1):.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                    "step": global_step,
                })

            del input_ids, attention_mask, probabilities, loss, batch

        avg_train_loss = total_train_loss / len(train_dataloader) if len(train_dataloader) > 0 else 0.0
        print(f"\nEpoch {epoch+1} Average Training Loss: {avg_train_loss:.4f}")
        print(f"Epoch {epoch+1} Ending LR: {scheduler.get_last_lr()[0]:.2e}")
        print(f"Epoch {epoch+1} Peak VRAM Usage: {peak_vram_gb:.2f}GB")

        # Validation and saving logic - compare within the same stage
        if val_dataloader:
            avg_val_loss = validate_model(model, val_dataloader, current_loss_criterion, device)
            
            # Get the appropriate best loss for current stage
            if current_stage == 1:
                best_val_loss_current_stage = best_val_loss_stage1
            elif current_stage == 2:
                best_val_loss_current_stage = best_val_loss_stage2
            else:
                best_val_loss_current_stage = best_val_loss_stage3
            
            print(f"Stage {current_stage} - Current val loss: {avg_val_loss:.4f}, Best for this stage: {best_val_loss_current_stage:.4f}")
            
            # Only save if validation loss improves within the current stage
            if avg_val_loss < best_val_loss_current_stage:
                # Update the best loss for current stage
                if current_stage == 1:
                    best_val_loss_stage1 = avg_val_loss
                elif current_stage == 2:
                    best_val_loss_stage2 = avg_val_loss
                else:
                    best_val_loss_stage3 = avg_val_loss
                
                if args.saved_models:
                    output_path = os.path.join(args.saved_models, f"stage{current_stage}_epoch_{epoch+1}")
                    os.makedirs(output_path, exist_ok=True)
                    print(f"Stage {current_stage} val improved (avg_val_loss: {avg_val_loss:.4f}). Saving model ckp to {output_path}")
                    try:
                        # Merge LoRA weights into the base model
                        model.merge_lora_weights()
                        # Save the full model
                        model.save_pretrained(output_path)
                        tokenizer.save_pretrained(output_path)
                        serializable_args = {k: v for k, v in vars(args).items()}
                        # Also save stage information
                        serializable_args['training_stage'] = current_stage
                        serializable_args['stage_best_val_loss'] = avg_val_loss
                        torch.save(serializable_args, os.path.join(output_path, "training_args.bin"))
                        print(f"  - Full model, tokenizer, and training args saved to {output_path}")
                    except Exception as e:
                        print(f"Error saving checkpoint for epoch {epoch+1}: {e}")
                        import traceback
                        traceback.print_exc()
            else:
                print(f"Stage {current_stage} val loss did not improve (avg_val_loss: {avg_val_loss:.4f}). Model not saved.")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n--- LoRA Training finished. ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sentence Importance Model with LoRA")

    parser.add_argument("data_path", type=str, help="Path to the JSON data file.")
    parser.add_argument("--saved_models", type=str, default="saved", help="Directory to save model checkpoints.")
    parser.add_argument("--max_seq_length", type=int, default=2000, help="Maximum sequence length.")
    parser.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-large", help="Base HuggingFace model.")
    parser.add_argument("--dropout_rate", type=float, default=0.1, help="Dropout rate for the custom head.")
    parser.add_argument("--lora_r", type=int, default=64, help="LoRA attention dimension (rank).")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha scaling parameter.")
    parser.add_argument("--lora_dropout", type=float, default=0.15, help="LoRA dropout probability.")
    parser.add_argument("--gradient_checkpointing", default=True, help="Enable gradient checkpointing in base model.")
    parser.add_argument("--attn_imp", type=str, default="flash_attention_2", choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--per_device_batch_size", type=int, default=1, help="Batch size per GPU (micro-batch).")
    parser.add_argument("--lr", type=float, default=8e-5, help="Learning rate.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-8, help="AdamW epsilon.")
    parser.add_argument("--warmup_steps", type=int, default=150, help="Linear warmup steps.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm.")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--heads", type=int, default=8, help="Number of attention heads for pooling.")
    parser.add_argument("--checkvram", action='store_true', help="check vram mode")

    args = parser.parse_args()

    try:
        train(args)
    except Exception as e:
        print(f"\nAn unexpected error occurred during training: {e}")
        import traceback
        traceback.print_exc()
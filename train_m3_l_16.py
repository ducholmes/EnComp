# train.py for model 3 - Revised for LoRA Fine-tuning with FP16

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
# --- PEFT Imports ---
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)
# --- End PEFT Imports ---

# --- Mixed Precision Training Imports ---
from torch.amp import autocast, GradScaler  # Using torch.amp instead of torch.cuda.amp
# --- End Mixed Precision Training Imports ---

import json
import functools
import argparse
from tqdm.auto import tqdm
import os
import gc

# Set environment variables
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Keep this VRAM config, it's generally useful
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# --- Import custom modules ---
from data_load import (
    SentImpSet,
    collate_fn_sent_imp,
)
from loss import SentenceImportanceLoss
# --- Use original model definition which contains the transformer ---
from model3 import TextProbNet # Using the version with AttentionPooling head


def train(args):
    """Main training function"""

    # --- Setup Device ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # --- Set PyTorch dtype for FP16 ---
    pt_dtype = torch.float16 if args.fp16 else torch.float32
    print(f"Using precision: {'fp16' if args.fp16 else 'fp32'} (PyTorch dtype: {pt_dtype})")

    # --- Initialize gradient scaler for FP16 ---
    scaler = GradScaler() if args.fp16 else None
    if args.fp16:
        print("Gradient scaler initialized for mixed precision training")

    # --- Tokenizer ---
    print(f"Loading tokenizer: {args.model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    except Exception as e:
        print(f"Error loading tokenizer '{args.model_name}': {e}")
        return

    # --- Load Data ---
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

    # Simple train/validation split
    split_idx = int(len(raw_data) * 0.9)
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:]
    print(f"Data split: {len(train_data)} train, {len(val_data)} validation examples.")

    if not train_data:
        print("Error: No training data after split.")
        return

    # --- Create Datasets and DataLoaders ---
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
        shuffle=True,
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

    # --- Model Initialization ---
    print(f"Loading base model structure: {args.model_name}")
    try:
        # Load the custom model structure which includes the base transformer
        model = TextProbNet(
            model_name=args.model_name,
            dropout_rate=args.dropout_rate,
            # Note: attn_implementation and gradient_checkpointing affect the *base* transformer
            attn_implementation=(
                args.attn_implementation if args.attn_implementation != "none" else None
            ),
            gradient_checkpointing=args.gradient_checkpointing, # Apply GC *before* PEFT wrapping if needed
        )
        print("Custom model structure loaded.")

        # --- LoRA Configuration ---
        # Use provided config values, potentially add target_modules if needed
        # Common target modules for BERT-like models: ["query", "key", "value"]
        # For ModernBERT, you might need to inspect its layer names if default doesn't work well.
        lora_config = LoraConfig(
            r=args.lora_r, # Use arg
            lora_alpha=args.lora_alpha, # Use arg
            lora_dropout=args.lora_dropout, # Use arg
            bias="none", # Common practice for LoRA
            target_modules=["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"],
            task_type=TaskType.FEATURE_EXTRACTION
        )
        print(f"LoRA Config: r={lora_config.r}, alpha={lora_config.lora_alpha}, dropout={lora_config.lora_dropout}")

        # --- Apply PEFT LoRA to the Transformer part of the model ---
        print("Applying PEFT LoRA wrapper to the base transformer...")
        # Access the base transformer within your custom model (assuming it's named 'bert')
        # Important: PEFT modifies the model in-place
        model.bert = get_peft_model(model.bert, lora_config)
        print("PEFT LoRA wrapper applied.")
        model.bert.print_trainable_parameters() # Show what's trainable (should be LoRA + maybe head)


        # --- Optional: Freeze base model parameters (already mostly done by get_peft_model) ---
        # Ensure only LoRA and potentially the custom head are trainable
        # PEFT's get_peft_model usually handles freezing the base model correctly.
        # However, we need to ensure our custom head *remains* trainable if desired.
        # By default, layers outside the PEFT-wrapped module *might* stay trainable.
        # Let's explicitly make sure only LoRA and the final layers are trained.
        for name, param in model.named_parameters():
            if 'lora_' not in name: # Keep LoRA params trainable
                # Check if the parameter belongs to the custom head layers
                if 'attention_pooling_head' in name or 'final_classifier' in name:
                     param.requires_grad = True # Keep custom head trainable
                     # print(f"Keeping head parameter trainable: {name}") # Debugging
                else:
                     param.requires_grad = False # Freeze all other non-LoRA params
            else:
                 param.requires_grad = True # Ensure LoRA params are trainable
                 # print(f"Keeping LoRA parameter trainable: {name}") # Debugging

        # Verify trainable parameters again after explicit freezing/unfreezing
        print("Trainable parameters after explicit check:")
        total_params = 0
        trainable_params = 0
        for name, param in model.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                # print(name) # Print names of trainable params for verification
        print(f"Total params: {total_params}")
        print(f"Trainable params: {trainable_params} ({100 * trainable_params / total_params:.2f}%)")


    except Exception as e:
        print(f"Error loading model or applying PEFT: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- Convert model to FP16 if needed ---
    if args.fp16:
        # Note: We don't convert the entire model to half, as that would affect stored parameters
        # Instead, we'll use autocast context during forward/backward passes
        print("Using FP16 for forward/backward passes via autocast")
    
    model.to(device)
    print(f"Model (with LoRA) loaded to {device}.")

    # --- Loss Function ---
    # No changes needed here unless loss depends on specific model outputs changed by LoRA
    loss_criterion = SentenceImportanceLoss(
        m1=args.margin_m1, m2=args.margin_m2, m3=args.margin_m3,
        alpha=args.alpha, beta=args.beta, gamma=args.gamma,
        reduction="mean",
    )
    print("Loss function created.")

    # --- Optimizer & Scheduler ---
    # Filter parameters to train only those requiring gradients (LoRA adapters + head)
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad],
            "lr": args.lr, # Apply main LR to trainable params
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

    # --- Training Loop ---
    print("\n--- Starting LoRA Training ---")
    print(f"  Num Epochs = {args.num_epochs}")
    print(f"  Per-device Batch Size = {args.per_device_batch_size}")
    print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    print(f"  Effective Batch Size = {args.per_device_batch_size * args.gradient_accumulation_steps}")
    print(f"  Total Optimization Steps = {total_steps}")
    print(f"  Precision = {'fp16' if args.fp16 else 'fp32'}")
    print(f"  Gradient Checkpointing = {args.gradient_checkpointing}") # GC is applied to base model before PEFT
    print(f"  Attention Implementation = {args.attn_implementation}")
    print("-" * 30)

    global_step = 0
    for epoch in range(args.num_epochs):
        model.train() # Ensure model is in training mode
        total_train_loss = 0.0
        progress_bar = tqdm(
            enumerate(train_dataloader),
            total=len(train_dataloader),
            desc=f"Epoch {epoch+1}/{args.num_epochs} Training",
            leave=True,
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

            # Model forward pass with autocast for FP16
            try:
                # Use autocast context manager for mixed precision with updated syntax
                with autocast(device_type='cuda' if device.type == 'cuda' else 'cpu', enabled=args.fp16):
                    # Model forward now uses the PEFT-wrapped base model implicitly
                    probabilities, _ = model(
                        input_ids=input_ids, attention_mask=attention_mask
                    )
                    
                    # Loss calculation (still inside autocast)
                    loss = loss_criterion(
                        model_outputs=probabilities,
                        origin_ids=origin_ids,
                        context_indices=context_indices,
                        labels_map=labels_map,
                    )
                    
                    # Normalize loss for gradient accumulation
                    if isinstance(loss, torch.Tensor):
                        loss = loss / args.gradient_accumulation_steps
                    else:
                        print(f"\nWarning: Loss is not a tensor at step {step}. Type: {type(loss)}. Skipping.")
                        continue
            except Exception as e:
                print(f"\nError during model forward pass (step {step}): {e}")
                continue

            # Backpropagation with scaler for FP16
            if args.fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # --- Optimizer Step ---
            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_dataloader):
                if args.fp16:
                    # For FP16, use gradient scaler
                    scaler.unscale_(optimizer)  # Unscale gradients for clipping
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], # Clip only trainable grads
                        args.max_grad_norm
                    )
                    # Update weights with scaled gradients
                    scaler.step(optimizer)
                    # Update scaler for next iteration
                    scaler.update()
                else:
                    # For FP32, use standard optimizer step
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], # Clip only trainable grads
                        args.max_grad_norm
                    )
                    optimizer.step()
                
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            # Accumulate loss for logging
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

            # Manual Cleanup
            del input_ids, attention_mask, probabilities, loss, batch

        avg_train_loss = total_train_loss / len(train_dataloader) if len(train_dataloader) > 0 else 0.0
        print(f"\nEpoch {epoch+1} Average Training Loss: {avg_train_loss:.4f}")
        print(f"Epoch {epoch+1} Ending LR: {scheduler.get_last_lr()[0]:.2e}")

        # --- Validation Loop ---
        if val_dataloader:
            model.eval() # Set model to evaluation mode
            total_val_loss = 0.0
            val_progress_bar = tqdm(val_dataloader, desc=f"Epoch {epoch+1} Validation", leave=True)
            with torch.no_grad():
                for batch in val_progress_bar:
                    try:
                        input_ids = batch["input_ids"].to(device, non_blocking=True)
                        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                        origin_ids = batch["origin_ids"]
                        context_indices = batch["context_indices"]
                        labels_map = batch["labels_map"]

                        # Use autocast for validation too with updated syntax
                        with autocast(device_type='cuda' if device.type == 'cuda' else 'cpu', enabled=args.fp16):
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
                        del input_ids, attention_mask, probabilities, loss, batch # Cleanup batch tensors

            avg_val_loss = total_val_loss / len(val_dataloader) if len(val_dataloader) > 0 else 0.0
            print(f"Epoch {epoch+1} Average Validation Loss: {avg_val_loss:.4f}")

        # --- Save Model Checkpoint (Adapter + Custom Head) ---
        if args.saved_models:
            output_path = os.path.join(args.saved_models, f"epoch_{epoch+1}")
            os.makedirs(output_path, exist_ok=True)
            print(f"Saving checkpoint to {output_path}")
            try:
                # Save the PEFT adapter weights
                # Use the PEFT model's save_pretrained method for the adapter
                model.bert.save_pretrained(os.path.join(output_path, "lora_adapter"))
                print(f"  - LoRA adapter saved to {os.path.join(output_path, 'lora_adapter')}")

                # Save the custom head weights separately
                # Extract the state dict for the custom head parts
                head_state_dict = {
                    k: v for k, v in model.state_dict().items()
                    if 'attention_pooling_head' in k or 'final_classifier' in k
                }
                if head_state_dict:
                     torch.save(head_state_dict, os.path.join(output_path, "custom_head.pth"))
                     print(f"  - Custom head weights saved to {os.path.join(output_path, 'custom_head.pth')}")
                else:
                    print("  - Warning: No custom head weights found to save.")

                # Save tokenizer and args
                tokenizer.save_pretrained(output_path)
                serializable_args = {k: v for k, v in vars(args).items()}
                torch.save(serializable_args, os.path.join(output_path, "training_args.bin"))
                print(f"  - Tokenizer and training args saved.")

            except Exception as e:
                print(f"Error saving checkpoint for epoch {epoch+1}: {e}")
                import traceback
                traceback.print_exc()


        # --- End of Epoch Cleanup ---
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n--- LoRA Training finished. ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sentence Importance Model with LoRA")

    # --- Data Args ---
    parser.add_argument("data_path", type=str, help="Path to the JSON data file.")
    parser.add_argument("--saved_models", type=str, default="./saved", help="Directory to save model checkpoints.")
    parser.add_argument("--max_seq_length", type=int, default=1930, help="Maximum sequence length.")

    # --- Model Args ---
    parser.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-large", help="Base HuggingFace model.")
    parser.add_argument("--dropout_rate", type=float, default=0.1, help="Dropout rate for the custom head.")

    # --- LoRA Args ---
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA attention dimension (rank).")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha scaling parameter.")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout probability.")

    # --- Mixed Precision Args ---
    parser.add_argument("--fp16", action="store_true", help="Use FP16/mixed precision training.")

    # --- VRAM/Speed Optimization Args ---
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Enable gradient checkpointing in base model (apply BEFORE LoRA).")
    parser.add_argument("--attn_implementation", type=str, default="sdpa", choices=["none", "sdpa", "flash_attention_2"], help="Attention implementation for base model.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=6, help="Gradient accumulation steps.")

    # --- Standard Training Args ---
    parser.add_argument("--num_epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--per_device_batch_size", type=int, default=1, help="Batch size per GPU (micro-batch).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (LoRA often uses higher LR than full fine-tuning).") # Adjusted default LR for LoRA
    parser.add_argument("--adam_epsilon", type=float, default=1e-8, help="AdamW epsilon.")
    parser.add_argument("--warmup_steps", type=int, default=100, help="Linear warmup steps.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm.")
    parser.add_argument("--num_workers", type=int, default=6, help="DataLoader workers.")

    # --- Loss Args ---
    parser.add_argument("--margin_m1", type=float, default=0.5)
    parser.add_argument("--margin_m2", type=float, default=0.2)
    parser.add_argument("--margin_m3", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)

    args = parser.parse_args()

    # --- Use Provided LoRA Config ---
    args.lora_r = 8
    args.lora_alpha = 16
    args.lora_dropout = 0.1

    # --- Enable FP16 by default ---
    args.fp16 = True  # Set FP16 to true by default for VRAM savings

    # --- Run Training ---
    try:
        train(args)
    except Exception as e:
        print(f"\nAn unexpected error occurred during training: {e}")
        import traceback
        traceback.print_exc()
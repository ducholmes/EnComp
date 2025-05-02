# train.py for model 3

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

# Removed: from torch.cuda.amp import GradScaler - Not needed for FP32
from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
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
)  # Ensure these are updated if needed
from loss import (
    SentenceImportanceLoss,
)  # Ensure this doesn't need sentence_boundaries anymore
from model3 import TextProbNet  # Using the version with AttentionPooling head


def train(args):
    """Main training function"""

    # --- Setup Device ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        # Removed: BF16 support check and precision override
    else:
        device = torch.device("cpu")
        print("Using CPU")
        # Removed: Precision override warning for CPU

    # --- Set PyTorch dtype for FP32 ---
    # Force FP32
    pt_dtype = torch.float32
    print(f"Using precision: fp32 (PyTorch dtype: {pt_dtype})")

    # --- Initialize GradScaler for FP16 ---
    # Removed: GradScaler initialization - Not needed for FP32
    # scaler = GradScaler(enabled=(args.precision == "fp16")) # REMOVED

    # --- Tokenizer ---
    print(f"Loading tokenizer: {args.model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    except Exception as e:
        print(f"Error loading tokenizer '{args.model_name}': {e}")
        return

    # Removed: Pre-calculation of period_token_ids (assuming no longer needed)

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
    # Ensure collate_fn doesn't rely on sentence boundaries if they aren't needed
    collate_wrapper = functools.partial(
        collate_fn_sent_imp,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
    )

    train_dataset = SentImpSet(train_data, tokenizer)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_batch_size,  # Use new arg
        collate_fn=collate_wrapper,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == "cuda" else False,  # Pin memory only for CUDA
    )

    val_dataloader = None
    if val_data:
        val_dataset = SentImpSet(val_data, tokenizer)
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.per_device_batch_size,  # Use same per-device batch size
            collate_fn=collate_wrapper,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True if device.type == "cuda" else False,
        )

    # --- Model ---
    print(f"Loading model: {args.model_name}")
    try:
        model = TextProbNet(
            model_name=args.model_name,
            dropout_rate=args.dropout_rate,
            attn_implementation=(
                args.attn_implementation if args.attn_implementation != "none" else None
            ),  # Pass SDPA/FlashAttention choice
            gradient_checkpointing=args.gradient_checkpointing,  # Pass GC choice
        )
    except Exception as e:
        print(f"Error loading model '{args.model_name}': {e}")
        return

    model.to(device)
    print(f"Model loaded to {device}.")

    # --- Loss Function ---
    # Ensure SentenceImportanceLoss doesn't require sentence_boundaries if they are removed
    loss_criterion = SentenceImportanceLoss(
        m1=args.margin_m1,
        m2=args.margin_m2,
        m3=args.margin_m3,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        reduction="mean",  # Loss is averaged over batch later if using accumulation
    )
    print("Loss function created.")

    # --- Optimizer & Scheduler ---
    optimizer = AdamW(model.parameters(), lr=args.lr, eps=args.adam_epsilon)

    num_update_steps_per_epoch = max(
        1, len(train_dataloader) // args.gradient_accumulation_steps
    )
    total_steps = num_update_steps_per_epoch * args.num_epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps
    )
    print("Optimizer and scheduler created.")

    # --- Training Loop ---
    print("\n--- Starting Training ---")
    print(f"  Num Epochs = {args.num_epochs}")
    print(f"  Per-device Batch Size = {args.per_device_batch_size}")
    print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    print(
        f"  Effective Batch Size = {args.per_device_batch_size * args.gradient_accumulation_steps}"
    )
    print(f"  Total Optimization Steps = {total_steps}")
    print(f"  Precision = fp32")  # Hardcoded
    print(f"  Gradient Checkpointing = {args.gradient_checkpointing}")
    print(f"  Attention Implementation = {args.attn_implementation}")
    print("-" * 30)

    global_step = 0
    for epoch in range(args.num_epochs):
        model.train()
        total_train_loss = 0.0
        progress_bar = tqdm(
            enumerate(train_dataloader),
            total=len(train_dataloader),
            desc=f"Epoch {epoch+1}/{args.num_epochs} Training",
            leave=True,  # Keep the bar after completion for the epoch
        )

        for step, batch in progress_bar:
            # Move data required by the model to the device
            # Ensure collate function outputs tensors directly if possible
            try:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                # Get other data needed by the loss function (should remain on CPU or move later)
                origin_ids = batch["origin_ids"]
                context_indices = batch["context_indices"]
                labels_map = batch["labels_map"]
            except Exception as e:
                print(f"\nError moving batch {step} data to device: {e}")
                continue  # Skip batch

            # --- Mixed Precision Context ---
            # Removed: torch.amp.autocast context manager
            # with torch.amp.autocast(device_type=device.type, dtype=pt_dtype, enabled=(args.precision != "fp32")): # REMOVED

            # Model forward pass (now runs in FP32 by default)
            # sentence_boundaries removed from call
            try:
                probabilities, _ = model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
            except Exception as e:
                print(f"\nError during model forward pass (step {step}): {e}")
                # Consider more robust error handling / debugging info here
                continue  # Skip batch

            # Loss calculation
            # Ensure loss_criterion handles device placement for its inputs if needed
            # Pass probabilities directly
            try:
                loss = loss_criterion(
                    model_outputs=probabilities,  # Still on GPU, now FP32
                    origin_ids=origin_ids,  # On CPU
                    context_indices=context_indices,  # On CPU
                    labels_map=labels_map,  # Dict of CPU tensors
                )
            except Exception as e:
                print(f"\nError during loss calculation (step {step}): {e}")
                continue  # Skip batch

            # Normalize loss for gradient accumulation
            if isinstance(
                loss, torch.Tensor
            ):  # Ensure loss is a tensor before division
                loss = loss / args.gradient_accumulation_steps
            else:
                print(
                    f"\nWarning: Loss is not a tensor at step {step}. Type: {type(loss)}. Skipping accumulation division."
                )
                # Depending on the loss function, you might need to handle non-tensor returns differently
                continue

            # Backpropagation without GradScaler
            # scaler.scale(loss).backward() # REMOVED
            loss.backward()

            # --- Optimizer Step ---
            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(
                train_dataloader
            ):
                # Removed: scaler.unscale_(optimizer) - Not needed for FP32

                # Gradient clipping (remains the same)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                # Optimizer step (without scaler)
                # scaler.step(optimizer) # REMOVED
                optimizer.step()

                # Removed: scaler.update() - Not needed for FP32

                # Update learning rate (remains the same)
                scheduler.step()

                # Reset gradients
                optimizer.zero_grad(
                    set_to_none=True
                )  # Use set_to_none=True for potentially better performance

                global_step += 1

            # Accumulate loss for logging (use .item() to detach and move to CPU)
            # Ensure loss is valid before adding
            if isinstance(loss, torch.Tensor):
                accumulated_loss_value = loss.item() * args.gradient_accumulation_steps
                total_train_loss += accumulated_loss_value

                # Update progress bar postfix
                progress_bar.set_postfix(
                    {
                        "loss": f"{accumulated_loss_value:.4f}",  # Log micro-batch loss (scaled back up)
                        "avg_loss": f"{total_train_loss / (step + 1):.4f}",  # Log running average loss
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                        "step": global_step,
                    }
                )
            else:
                # Handle case where loss wasn't a tensor (e.g., print a warning)
                progress_bar.set_postfix(
                    {
                        "loss": "N/A",
                        "avg_loss": f"{total_train_loss / (step + 1):.4f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                        "step": global_step,
                    }
                )

            # --- Manual Cleanup (optional) ---
            del input_ids, attention_mask, probabilities, loss, batch
            # if step % 100 == 0: # Only clear cache occasionally if VRAM pressure is high
            #     torch.cuda.empty_cache()

        avg_train_loss = (
            total_train_loss / len(train_dataloader)
            if len(train_dataloader) > 0
            else 0.0
        )
        print(f"\nEpoch {epoch+1} Average Training Loss: {avg_train_loss:.4f}")
        print(f"Epoch {epoch+1} Ending LR: {scheduler.get_last_lr()[0]:.2e}")

        # --- Validation Loop ---
        if val_dataloader:
            model.eval()
            total_val_loss = 0.0
            val_progress_bar = tqdm(
                val_dataloader, desc=f"Epoch {epoch+1} Validation", leave=True
            )
            with torch.no_grad():  # No gradients needed
                for batch in val_progress_bar:
                    input_ids = batch["input_ids"].to(device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(
                        device, non_blocking=True
                    )
                    origin_ids = batch["origin_ids"]
                    context_indices = batch["context_indices"]
                    labels_map = batch["labels_map"]

                    # Removed: Autocast context for validation
                    # with torch.amp.autocast(device.type, dtype=pt_dtype, enabled=(args.precision != "fp32")): # REMOVED
                    try:
                        probabilities, _ = model(
                            input_ids=input_ids, attention_mask=attention_mask
                        )
                        # Calculate loss (now runs in FP32)
                        loss = loss_criterion(
                            model_outputs=probabilities,
                            origin_ids=origin_ids,
                            context_indices=context_indices,
                            labels_map=labels_map,
                        )

                        if isinstance(loss, torch.Tensor):
                            total_val_loss += loss.item()
                            val_progress_bar.set_postfix(
                                {"val_loss": f"{loss.item():.4f}"}
                            )
                        else:
                            val_progress_bar.set_postfix({"val_loss": "N/A"})

                    except Exception as e:
                        print(f"\nError during validation forward/loss pass: {e}")
                        val_progress_bar.set_postfix({"val_loss": "Error"})
                    finally:
                        # Cleanup validation batch tensors
                        del input_ids, attention_mask, probabilities, loss, batch

            avg_val_loss = (
                total_val_loss / len(val_dataloader) if len(val_dataloader) > 0 else 0.0
            )
            print(f"Epoch {epoch+1} Average Validation Loss: {avg_val_loss:.4f}")

        # --- Save Model Checkpoint ---
        if args.saved_models:
            output_path = os.path.join(args.saved_models, f"epoch_{epoch+1}")
            os.makedirs(output_path, exist_ok=True)
            try:
                model.save_pretrained(
                    output_path
                )  # Use the method added to TextProbNet
                tokenizer.save_pretrained(output_path)
                # Save training args
                # Filter out non-serializable args if any, though typically argparse args are fine
                serializable_args = {k: v for k, v in vars(args).items()}
                torch.save(
                    serializable_args, os.path.join(output_path, "training_args.bin")
                )
                print(f"Model checkpoint saved to {output_path}")
            except Exception as e:
                print(f"Error saving checkpoint for epoch {epoch+1}: {e}")

        # --- End of Epoch Cleanup ---
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n--- Training finished. ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Sentence Importance Model (FP32 Only)"
    )

    # --- Data Args ---
    parser.add_argument("data_path", type=str, help="Path to the JSON data file.")
    parser.add_argument(
        "--saved_models",
        type=str,
        default=None,
        help="Directory to save model checkpoints. If None, checkpoints are not saved.",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=1600,
        help="Maximum sequence length for tokenizer.",
    )

    # --- Model Args ---
    parser.add_argument(
        "--model_name",
        type=str,
        default="answerdotai/ModernBERT-large",
        help="Base HuggingFace model name or path.",
    )
    parser.add_argument(
        "--dropout_rate",
        type=float,
        default=0.1,
        help="Dropout rate for the model's classification head.",
    )  # Adjusted default based on new head

    # --- VRAM/Speed Optimization Args ---
    # Removed: --precision argument
    # parser.add_argument("--precision", type=str, default="bf16", choices=["fp32", "fp16", "bf16"], help="Training precision (bf16 requires Ampere+ GPU, fp16 uses GradScaler).") # REMOVED
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing in the base model.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="sdpa",
        choices=["none", "sdpa", "flash_attention_2"],
        help="Attention implementation for base model (sdpa/flash_attention_2 require PyTorch >= 2.0). Use 'none' for default.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=6,
        help="Number of steps to accumulate gradients before optimizer update. Increases effective batch size.",
    )  # Default starting point

    # --- Standard Training Args ---
    parser.add_argument(
        "--num_epochs", type=int, default=3, help="Number of training epochs."
    )
    parser.add_argument(
        "--per_device_batch_size",
        type=int,
        default=1,
        help="Batch size *per GPU* (micro-batch size). Adjust based on memory after enabling other optimizations.",
    )
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate.")
    parser.add_argument(
        "--adam_epsilon", type=float, default=1e-8, help="AdamW epsilon."
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=50,
        help="Number of linear warmup steps for the scheduler.",
    )  # Adjusted default
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Maximum gradient norm for clipping.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=6,
        help="Number of subprocesses for data loading. Adjust based on your CPU.",
    )  # Adjusted default

    # --- Loss Args (Keep as needed by SentenceImportanceLoss) ---
    parser.add_argument("--margin_m1", type=float, default=0.5)
    parser.add_argument("--margin_m2", type=float, default=0.2)
    parser.add_argument("--margin_m3", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)

    args = parser.parse_args()

    # --- Run Training ---
    try:
        train(args)
    except Exception as e:
        print(f"\nAn unexpected error occurred during training: {e}")
        # Optional: Add more detailed error logging or traceback printing here
        import traceback

        traceback.print_exc()

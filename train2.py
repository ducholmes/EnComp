# train.py

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
import json
import functools
import argparse
from tqdm.auto import tqdm  # For progress bars
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# --- Import custom modules ---
from data_load import SentImpSet, collate_fn_sent_imp
from loss import SentenceImportanceLoss
from model import TextProbNet
from utils import detect_sent_bound


def train(args):
    """Main training function"""

    # --- Setup ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        use_amp = args.fp16
        if use_amp:
            print("Using FP16")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # --- Tokenizer ---
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    # Pre-calculate sentence ending token IDs
    period_token_ids = set()
    for punct in [".", "?", "!"]:
        token_ids = tokenizer.encode(punct, add_special_tokens=False)
        if token_ids:
            period_token_ids.add(token_ids[0])
    if not period_token_ids:
        print(
            "Warning: Could not find token IDs for standard sentence ending punctuation."
        )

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

    # Simple train/validation split (adjust as needed)
    # Ensure data is shuffled before splitting if desired
    split_idx = int(len(raw_data) * 0.9)
    train_data = raw_data[:split_idx]
    val_data = raw_data[split_idx:]
    print(f"Data split: {len(train_data)} train, {len(val_data)} validation examples.")

    if not train_data:
        print("Error: No training data after split.")
        return

    train_dataset = SentImpSet(train_data, tokenizer)
    # Use functools.partial to pass static args to collate_fn
    collate_wrapper = functools.partial(
        collate_fn_sent_imp,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,  # This is batch size of *original* examples
        collate_fn=collate_wrapper,
        shuffle=True,
        num_workers=args.num_workers,  # For parallel data loading
    )

    # Create validation loader if validation data exists
    val_dataloader = None
    if val_data:
        val_dataset = SentImpSet(val_data, tokenizer)
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,  # Use same batch size or adjust
            collate_fn=collate_wrapper,
            shuffle=False,  # No need to shuffle validation data
            num_workers=args.num_workers,
        )

    # --- Model ---
    print(f"Loading model: {args.model_name}")
    # Pass dropout rate from args
    model = TextProbNet(dropout_rate=args.dropout_rate)  #
    model.to(device)

    # --- Loss Function ---
    loss_criterion = SentenceImportanceLoss(
        m1=args.margin_m1,
        m2=args.margin_m2,
        m3=args.margin_m3,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        reduction="mean",  # Average loss over the batch
    )

    # --- Optimizer & Scheduler ---
    optimizer = AdamW(model.parameters(), lr=args.lr, eps=args.adam_epsilon)
    total_steps = len(train_dataloader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps
    )

    # --- Training Loop ---
    print("Starting training...")
    for epoch in range(args.num_epochs):
        print(f"\n--- Epoch {epoch+1}/{args.num_epochs} ---")
        model.train()  # Set model to training mode
        total_train_loss = 0
        progress_bar = tqdm(train_dataloader, desc="Training", leave=False)

        for batch in progress_bar:
            optimizer.zero_grad()

            # Detect sentence boundaries for each sequence in the batch *before* moving to device
            # This needs the tokenizer and operates on CPU tensors ideally
            all_sentence_boundaries = []
            batch_input_ids_cpu = batch["input_ids"]
            batch_attn_mask_cpu = batch["attention_mask"]
            for i in range(
                batch_input_ids_cpu.shape[0]
            ):  # Iterate through sequences in batch
                boundaries = detect_sent_bound(
                    batch_input_ids_cpu[i],
                    batch_attn_mask_cpu[i],
                    tokenizer,
                    period_token_ids,
                )
                # The model expects None if no boundaries, or a list of tuples
                all_sentence_boundaries.append(
                    boundaries if boundaries is not None else []
                )

            # Move data required by the model to the device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            # token_type_ids are not needed by ModernBERT or the provided model code

            # Model forward pass - pass boundaries here
            # Model returns probability, attentions; we only need probability for loss
            probabilities, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                sentence_boundaries=all_sentence_boundaries,  # Pass the detected boundaries
            )

            # Loss calculation using tracking info (remains on CPU for indexing is fine)
            loss = loss_criterion(
                model_outputs=probabilities.to(
                    device
                ),  # Ensure outputs are on correct device
                origin_ids=batch["origin_ids"],
                context_indices=batch["context_indices"],
                labels_map=batch[
                    "labels_map"
                ],  # Dict contains tensors, loss fn moves them
            )

            # Backpropagation
            loss.backward()

            # Gradient clipping (optional but recommended)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            # Update weights
            optimizer.step()
            scheduler.step()  # Update learning rate

            total_train_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})

        avg_train_loss = total_train_loss / len(train_dataloader)
        print(f"Average Training Loss: {avg_train_loss:.4f}")

        # --- Validation Loop ---
        if val_dataloader:
            model.eval()  # Set model to evaluation mode
            total_val_loss = 0
            val_progress_bar = tqdm(val_dataloader, desc="Validation", leave=False)
            with torch.no_grad():  # Disable gradient calculations
                for batch in val_progress_bar:
                    # Detect sentence boundaries
                    all_sentence_boundaries = []
                    batch_input_ids_cpu = batch["input_ids"]
                    batch_attn_mask_cpu = batch["attention_mask"]
                    for i in range(batch_input_ids_cpu.shape[0]):
                        boundaries = detect_sent_bound(
                            batch_input_ids_cpu[i],
                            batch_attn_mask_cpu[i],
                            tokenizer,
                            period_token_ids,
                        )
                        all_sentence_boundaries.append(
                            boundaries if boundaries is not None else []
                        )

                    # Move data to device
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)

                    # Forward pass
                    probabilities, _ = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        sentence_boundaries=all_sentence_boundaries,
                    )

                    # Calculate loss
                    loss = loss_criterion(
                        model_outputs=probabilities.to(device),
                        origin_ids=batch["origin_ids"],
                        context_indices=batch["context_indices"],
                        labels_map=batch["labels_map"],
                    )
                    total_val_loss += loss.item()
                    val_progress_bar.set_postfix({"val_loss": loss.item()})

            avg_val_loss = total_val_loss / len(val_dataloader)
            print(f"Average Validation Loss: {avg_val_loss:.4f}")

        # --- Save Model Checkpoint ---
        if args.saved_models:
            output_path = os.path.join(args.saved_models, f"epoch_{epoch+1}")
            os.makedirs(output_path, exist_ok=True)
            model.save_pretrained(output_path)  # Saves config and model weights
            tokenizer.save_pretrained(output_path)  # Save tokenizer too
            print(f"Model checkpoint saved to {output_path}")

    print("Training finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sentence Importance Model")

    # --- Data Args ---
    parser.add_argument("data_path", type=str, help="Path to the JSON file.")
    parser.add_argument(
        "--saved_models",
        type=str,
        default=None,
    )
    parser.add_argument("--max_seq_length", type=int, default=2048)

    # --- Model Args ---
    parser.add_argument(
        "--model_name",
        type=str,
        default="answerdotai/ModernBERT-large",
    )
    parser.add_argument(
        "--dropout_rate",
        type=float,
        default=0.2,
    )

    # --- Training Args ---
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Max gradient norm for clipping.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Num of subprocesses for dataload.",
    )
    parser.add_argument("--fp16", action="store_true")

    parser.add_argument(
        "--margin_m1",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--margin_m2",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--margin_m3",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    train(args)

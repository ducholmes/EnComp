import json
import torch
from datasets import Dataset

# Use AutoModelForCausalLM for decoder-only models like Gemma
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig
from trl import GRPOTrainer, GRPOConfig
import argparse
import logging

import wandb


# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --- Data Loading and Preprocessing (Keep original simple functions) ---
def load_data(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def preprocess_data(data):
    prompts = [item["prompt"] for item in data]
    labels = [item["label"] for item in data]
    soft_labels = [item["soft"] for item in data]
    return Dataset.from_dict({"prompt": prompts, "label": labels, "soft": soft_labels})


# --- Reward Function---
def compute_reward(prompts, completions, **kwargs):
    # Extract references and soft_labels from kwargs
    references = kwargs.get("label", [])
    soft_labels = kwargs.get("soft", [])

    rewards = []
    # Basic handling for string comparison
    predictions = [str(c).lower().strip() if c is not None else "" for c in completions]
    references = [str(r).lower().strip() for r in references]
    soft_labels = [str(s).lower().strip() for s in soft_labels]

    for pred, ref, soft in zip(predictions, references, soft_labels):
        if ref == "yes":
            if pred == "yes":
                rewards.append(1.0)
            else:
                rewards.append(-1.0)
        else:  # ref == 'no'
            if pred == soft:
                rewards.append(0.5)
            else:
                rewards.append(-0.5)

    # Handle potential empty list if batch is empty or all predictions were None
    return torch.tensor(rewards) if rewards else torch.tensor([])


# --- Tokenization Function (Adapted minimally for Causal LM) ---
# Tokenizes only the prompt, sets padding correctly.
# Note: max_prompt_length in GRPOConfig will truncate prompts if
def tokenize_function(examples, tokenizer, max_length=512):
    tokenized_output = tokenizer(
        examples["prompt"],
        padding="max_length",  # Pad to max_length
        truncation=True,
        max_length=max_length,  # Max length for input tokens
        return_tensors="pt",
    )
    return tokenized_output


# --- Main Function ---
def main(json_path, output_path):
    raw_data = load_data(json_path)
    dataset = preprocess_data(raw_data)

    # 1. Model Identifier: CHANGED
    model_name = "google/gemma-3-1b-it"
    logger.info(f"Loading model: {model_name}")

    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,  # Use 8-bit quantization
        llm_int8_threshold=6.0,
        llm_int8_has_fp16_weight=False,
    )

    # --- Tokenizer Setup (Essential Changes) ---
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        logger.warning("Tokenizer missing pad token; setting to eos_token.")
        tokenizer.pad_token = tokenizer.eos_token


    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16  # Match bf16=True if used
    )
    model.gradient_checkpointing_enable()
    
    # Ensure model knows the pad token ID if set above
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # --- Tokenize Dataset ---
    token_max_len = 2560
    tokenized_datasets = dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length=token_max_len),
        batched=True,
        # <<< CORRECTION HERE: Keep 'prompt', 'label', and 'soft' >>>
        remove_columns=[
            col
            for col in dataset.column_names
            if col not in ["prompt", "label", "soft"]
        ],
    )

    # --- GRPO Config ---
    grpo_config = GRPOConfig(
        output_dir=output_path,
        learning_rate=5e-5,  # Default in TRL GRPOConfig is 1e-6, adjust if needed
        per_device_train_batch_size=2,  # Adjust based on memory
        num_train_epochs=3,
        weight_decay=0.01,
        bf16=True,  # Set to False if GPU doesn't support bf16
        logging_dir=f"{output_path}/logs",
        logging_steps=10,
        remove_unused_columns=False,  # Keep 'label', 'soft'
        num_generations=2,  # Default is 8, adjust as needed
        # --- Generation parameters (passed directly) ---
        max_prompt_length=token_max_len,  # Max length for prompts before generation
        max_completion_length=5,  # Max NEW tokens to generate (like max_new_tokens)
        temperature=0.7,  # Control randomness
        # top_k=10,  # Control token selection
        # top_p=0.9,     # Optional: another way to control token selection
        optim="adamw_torch",  # Optimizer
        # --- GRPO specific parameters ---
        beta=0.1,  # KL coefficient (default 0.04)
        # epsilon=0.2,   # Clipping parameter (default 0.2)
        # scale_rewards=True, # Whether to normalize rewards (default True)
        # Add other TrainingArguments like gradient_accumulation_steps if needed
        gradient_accumulation_steps=8,
    )

    # --- Trainer Initialization (No change needed here) ---
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=tokenized_datasets,
        processing_class=tokenizer,
        reward_funcs=compute_reward,
    )

    # --- Train and Save (Keep original) ---
    logger.info("Starting training...")
    trainer.train()
    logger.info("Training finished.")

    logger.info(f"Saving model to {output_path}")
    trainer.save_model(output_path)  # Use trainer's save method
    logger.info("Model saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a GRPO model.")
    parser.add_argument("json_path", type=str, help="Path to input JSON.")
    parser.add_argument("output_path", type=str, help="Path to save output model.")
    parser.add_argument("exp", type=str, help="Name of exp wandb")
    args = parser.parse_args()
    wandb.init(project="huggingface", name=args.exp)
    main(args.json_path, args.output_path)

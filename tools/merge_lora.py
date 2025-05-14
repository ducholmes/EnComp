# merge_lora_model.py (v2)
import torch
import os
import shutil
import argparse
from transformers import AutoConfig
from peft import PeftModel, PeftConfig # Import PeftModel and PeftConfig

# --- Import your custom model definition ---
# Make sure model3.py is in the same directory or accessible in your PYTHONPATH
try:
    from model3 import TextProbNet
except ImportError:
    print("Error: Could not import TextProbNet from model3.py.")
    print("Please ensure model3.py is in the current directory or Python path.")
    exit(1)

def merge_model(args):
    """Merges LoRA adapter and custom head back into the base model."""

    print(f"--- Starting Merge Process ---")
    print(f"Base Model: {args.base_model_name}")
    print(f"Checkpoint Path: {args.checkpoint_path}")
    print(f"Output Path: {args.output_path}")

    lora_adapter_path = os.path.join(args.checkpoint_path, "lora_adapter")
    custom_head_path = os.path.join(args.checkpoint_path, "custom_head.pth")
    tokenizer_path = args.checkpoint_path # Tokenizer files are in the main checkpoint dir
    training_args_path = os.path.join(args.checkpoint_path, "training_args.bin") # Path to training args

    # --- Sanity Checks ---
    if not os.path.isdir(lora_adapter_path):
        print(f"Error: LoRA adapter directory not found at {lora_adapter_path}")
        return
    if not os.path.isfile(custom_head_path):
        print(f"Error: Custom head weights file not found at {custom_head_path}")
        return
    if not os.path.isdir(tokenizer_path): # Check if tokenizer files exist
         print(f"Error: Tokenizer files not found in {tokenizer_path}")
         return
    training_args_found = os.path.isfile(training_args_path)
    if not training_args_found:
        print(f"Warning: training_args.bin not found at {training_args_path}")
        # Decide if this is critical. Usually needed to reconstruct model args.

    # --- Load Training Arguments (to get model parameters like dropout, pooling heads) ---
    model_init_args = {}
    if training_args_found:
        try:
            train_args_dict = torch.load(training_args_path, map_location="cpu")
            print("Loaded training arguments.")
            # Extract necessary args for TextProbNet initialization
            model_init_args = {
                "model_name": train_args_dict.get("model_name", args.base_model_name), # Prioritize train args
                "dropout_rate": train_args_dict.get("dropout_rate", 0.1), # Default if missing
                # Need num_pooling_heads. Infer from base model config if not in train_args
            }
            # Try to get num_pooling_heads from train_args or base config
            if "num_pooling_heads" in train_args_dict:
                 model_init_args["num_pooling_heads"] = train_args_dict["num_pooling_heads"]
            else:
                 print("Warning: 'num_pooling_heads' not found in training_args. Trying to infer.")
                 try:
                     base_config = AutoConfig.from_pretrained(model_init_args["model_name"])
                     hidden_dim = base_config.hidden_size
                     # Use a default or logic from your train script if possible
                     default_pooling_heads = 8 # Example default
                     if hidden_dim % default_pooling_heads == 0:
                          model_init_args["num_pooling_heads"] = default_pooling_heads
                          print(f"Inferred num_pooling_heads = {default_pooling_heads}")
                     else:
                          # Fallback if default doesn't work
                          fallback_heads = 4 if hidden_dim % 4 == 0 else 1
                          model_init_args["num_pooling_heads"] = fallback_heads
                          print(f"Warning: Could not use default pooling heads ({default_pooling_heads}). Using fallback: {fallback_heads}")
                 except Exception as e:
                     print(f"Error inferring num_pooling_heads from base config: {e}")
                     print("Cannot proceed without num_pooling_heads. Assuming 8.")
                     model_init_args["num_pooling_heads"] = 8 # Last resort guess

        except Exception as e:
            print(f"Error loading or processing training_args.bin: {e}")
            print("Attempting to proceed with defaults, but this may fail.")
            # Provide defaults if loading fails, although this is risky
            model_init_args = {
                 "model_name": args.base_model_name,
                 "dropout_rate": 0.1,
                 "num_pooling_heads": 8, # Default guess
            }
    else: # No training_args file
        print("Proceeding without training_args. Using base model name and defaults.")
        model_init_args = {
             "model_name": args.base_model_name,
             "dropout_rate": 0.1,
             "num_pooling_heads": 8, # Default guess - try to infer?
        }
        # Attempt inference even without train_args
        try:
            print("Attempting to infer num_pooling_heads from base model config...")
            base_config = AutoConfig.from_pretrained(model_init_args["model_name"])
            hidden_dim = base_config.hidden_size
            default_pooling_heads = 8
            if hidden_dim % default_pooling_heads == 0:
                 model_init_args["num_pooling_heads"] = default_pooling_heads
                 print(f"Inferred num_pooling_heads = {default_pooling_heads}")
            else:
                 fallback_heads = 4 if hidden_dim % 4 == 0 else 1
                 model_init_args["num_pooling_heads"] = fallback_heads
                 print(f"Warning: Could not use default pooling heads ({default_pooling_heads}). Using fallback: {fallback_heads}")
        except Exception as e:
            print(f"Error inferring num_pooling_heads: {e}. Using default {model_init_args['num_pooling_heads']}.")


    # --- 1. Load Base Model Structure ---
    print(f"Loading base model structure: {model_init_args['model_name']}")
    try:
        # Initialize TextProbNet using arguments from training/defaults
        model = TextProbNet(
             model_name=model_init_args['model_name'],
             dropout_rate=model_init_args['dropout_rate'],
             num_pooling_heads=model_init_args['num_pooling_heads'],
             attn_implementation=None, # Don't need optimized attention for merging
             gradient_checkpointing=False # Don't need GC for merging
        )
        model.eval() # Set to eval mode
        print("Base model structure loaded.")
    except Exception as e:
        print(f"Error initializing TextProbNet: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- 2. Load LoRA Adapters onto the base transformer part ---
    print(f"Loading LoRA adapter from: {lora_adapter_path}")
    try:
        # Apply PEFT to the 'bert' submodule of our TextProbNet instance.
        model.bert = PeftModel.from_pretrained(model.bert, lora_adapter_path)
        print("LoRA adapter loaded onto the base transformer.")
    except Exception as e:
        print(f"Error loading PEFT model: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- 3. Merge LoRA Weights ---
    print("Merging LoRA weights into the base transformer...")
    try:
        # Merge the weights and unload the adapter modules
        model.bert = model.bert.merge_and_unload()
        print("LoRA weights merged successfully.")
    except Exception as e:
        print(f"Error merging LoRA weights: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- 4. Load Custom Head Weights ---
    print(f"Loading custom head weights from: {custom_head_path}")
    try:
        head_state_dict = torch.load(custom_head_path, map_location="cpu")
        print("Custom head weights loaded.")
    except Exception as e:
        print(f"Error loading custom head state_dict: {e}")
        return

    # --- 5. Apply Head Weights ---
    print("Applying custom head weights to the model...")
    try:
        # Load the state dict for the head layers.
        # Use strict=False as we ONLY expect the head keys here.
        missing_keys, unexpected_keys = model.load_state_dict(head_state_dict, strict=False)

        # Verify:
        # - missing_keys should contain ALL keys NOT in head_state_dict (i.e., all base model keys)
        # - unexpected_keys should be EMPTY. If not, head_state_dict contains keys not in the current model definition.
        head_keys_set = set(head_state_dict.keys())
        model_keys_set = set(model.state_dict().keys())

        correctly_loaded_head_keys = head_keys_set.intersection(model_keys_set)
        unexpected_keys_in_head = set(unexpected_keys).intersection(head_keys_set) # Should be empty
        keys_in_head_not_loaded = head_keys_set - correctly_loaded_head_keys # Should be empty

        if unexpected_keys_in_head:
             print(f"ERROR: Unexpected keys found when loading head weights (these keys exist in custom_head.pth but not in the current model structure): {unexpected_keys_in_head}")
             print("This likely means the model3.py definition has changed.")
             return # Stop if head weights don't match model def

        if keys_in_head_not_loaded:
             print(f"ERROR: Some keys from custom_head.pth were NOT found in the model state_dict: {keys_in_head_not_loaded}")
             print("This likely means the model3.py definition has changed.")
             return # Stop if model def is missing expected head keys

        if not head_keys_set:
             print("Warning: The loaded custom_head.pth state dictionary was empty.")
        elif len(correctly_loaded_head_keys) == len(head_keys_set):
             print("Custom head weights applied successfully.")
        else:
            # This case should ideally be caught by the checks above, but as a fallback:
            print("Warning: There might be an issue applying custom head weights. Please double-check layer names.")


    except Exception as e:
        print(f"Error applying custom head state_dict: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- 6. Save Full Merged Model ---
    print(f"Saving merged model to: {args.output_path}")
    os.makedirs(args.output_path, exist_ok=True)
    try:
        # Get the config from the (now merged) base model
        merged_config = model.bert.config # Config from the transformer part

        # Add custom model attributes to the config for potential later use
        # Note: This doesn't make TextProbNet.from_pretrained work automatically,
        # but stores the info alongside the model.
        merged_config.custom_model_config = {
             "model_class": "TextProbNet",
             "dropout_rate": model.dropout.p, # Get actual dropout used
             "num_pooling_heads": model.num_pooling_heads, # Get actual heads used
             "base_model_name": model.model_name
        }

        # Save the config
        merged_config.save_pretrained(args.output_path)

        # Save the full state dict of the TextProbNet model
        torch.save(model.state_dict(), os.path.join(args.output_path, "pytorch_model.bin"))

        print("Merged model config and weights saved.")

    except Exception as e:
        print(f"Error saving merged model: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- 7. Copy Tokenizer and Training Args ---
    print(f"Copying auxiliary files from {tokenizer_path} to {args.output_path}")
    try:
        # Copy necessary tokenizer files
        files_to_copy = ["tokenizer.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.txt", "vocab.json", "merges.txt"]
        # Add training_args.bin to the list
        if training_args_found:
            files_to_copy.append("training_args.bin") # <-- Added training_args.bin

        copied_count = 0
        for filename in files_to_copy:
             source_file = os.path.join(tokenizer_path, filename)
             dest_file = os.path.join(args.output_path, filename)
             if os.path.exists(source_file):
                  shutil.copyfile(source_file, dest_file)
                  copied_count += 1
        print(f"Copied {copied_count} auxiliary file(s).")
    except Exception as e:
        print(f"Error copying auxiliary files: {e}")

    print(f"--- Merge Process Completed ---")
    print(f"Merged model saved in Hugging Face format at: {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge LoRA adapter and custom head into a base model.")
    parser.add_argument("base_model_name", type=str, help="Name or path of the base HuggingFace model (e.g., 'answerdotai/ModernBERT-large').")
    parser.add_argument("checkpoint_path", type=str, help="Path to the training checkpoint directory (containing lora_adapter/, custom_head.pth, tokenizer files, training_args.bin).")
    parser.add_argument("output_path", type=str, help="Path to save the merged model.")

    args = parser.parse_args()
    merge_model(args)

# Example Usage:
# python merge_lora_model.py \
#   --base_model_name "answerdotai/ModernBERT-large" \
#   --checkpoint_path "./saved/epoch_3" \
#   --output_path "./merged_model_epoch_3"
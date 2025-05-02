# model.py with Multi-Head Attention Pooling and GELU activation

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
import warnings
import math  # Import math for sqrt
import json  # Import json for config saving/loading
import os  # Import os for path operations
import shutil  # Import shutil for directory removal in test block


# --- Multi-Head Attention Pooling Module ---
class MultiHeadAttentionPooling(nn.Module):
    """
    Performs multi-head attention pooling on a sequence of embeddings.

    Args:
        hidden_dim (int): The dimension of the hidden states/embeddings.
        num_heads (int): The number of attention heads. Default: 8.
        dropout_rate (float): Dropout rate for attention weights. Default: 0.1.
    """

    def __init__(self, hidden_dim, num_heads=8, dropout_rate=0.1):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"The hidden dimension ({hidden_dim}) must be divisible by the number of heads ({num_heads})"
            )

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Linear layers for Key, Value projections for all heads
        # Note: We are pooling, so the 'Query' is effectively a learnable context vector per head.
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        # Learnable context vectors (queries), one per head
        self.query_vectors = nn.Parameter(torch.Tensor(num_heads, self.head_dim))

        self.attention_dropout = nn.Dropout(dropout_rate)

        # Output projection
        self.out_proj = nn.Linear(
            hidden_dim, hidden_dim
        )  # Project concatenated heads back to hidden_dim

        self._reset_parameters()

    def _reset_parameters(self):
        # Initialize query vectors and projection layers
        nn.init.normal_(self.query_vectors, std=0.02)  # More common init for parameters
        nn.init.xavier_uniform_(self.key_proj.weight)
        if self.key_proj.bias is not None:
            nn.init.zeros_(self.key_proj.bias)
        nn.init.xavier_uniform_(self.value_proj.weight)
        if self.value_proj.bias is not None:
            nn.init.zeros_(self.value_proj.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, sequence_output, attention_mask):
        """
        Args:
            sequence_output (torch.Tensor): Embeddings for the sequence
                (batch_size, seq_len, hidden_dim).
            attention_mask (torch.Tensor): Mask indicating non-padding tokens
                (batch_size, seq_len), 1 for real tokens, 0 for padding.

        Returns:
            torch.Tensor: Pooled representation of the sequence (batch_size, hidden_dim).
            torch.Tensor: Attention weights averaged over heads (batch_size, seq_len).
                           Note: Returning detailed per-head weights might be complex/large.
                           Returning averaged weights gives a general idea.
        """
        batch_size, seq_len, _ = sequence_output.size()

        # 1. Project inputs to Key and Value for all heads
        # (batch_size, seq_len, hidden_dim) -> (batch_size, seq_len, hidden_dim)
        keys = self.key_proj(sequence_output)
        values = self.value_proj(sequence_output)

        # 2. Reshape K, V for multi-head attention
        # (batch_size, seq_len, hidden_dim) -> (batch_size, seq_len, num_heads, head_dim)
        # -> transpose to (batch_size, num_heads, seq_len, head_dim)
        keys = keys.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(
            1, 2
        )
        values = values.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # 3. Prepare Query vectors
        # (num_heads, head_dim) -> expand for batch -> (batch_size, num_heads, 1, head_dim)
        queries = (
            self.query_vectors.unsqueeze(0).unsqueeze(2).expand(batch_size, -1, 1, -1)
        )
        # queries shape: (batch_size, num_heads, 1, head_dim)
        # keys shape:    (batch_size, num_heads, seq_len, head_dim)
        # values shape:  (batch_size, num_heads, seq_len, head_dim)

        # 4. Calculate attention scores (Scaled Dot-Product Attention)
        # (batch_size, num_heads, 1, head_dim) @ (batch_size, num_heads, head_dim, seq_len)
        # -> (batch_size, num_heads, 1, seq_len)
        attention_scores = torch.matmul(queries, keys.transpose(-2, -1))
        attention_scores = attention_scores / math.sqrt(self.head_dim)

        # 5. Apply the mask
        # attention_mask is (batch_size, seq_len). Need to expand for heads.
        # mask shape: (batch_size, 1, 1, seq_len)
        if attention_mask is not None:
            # Ensure mask has compatible dtype (float or bool for additive/multiplicative masking)
            # Additive mask: 0 for keep, -inf for pad.
            additive_mask = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(
                2
            ) * -1e9  # Or -torch.finfo(attention_scores.dtype).max
            attention_scores += additive_mask  # Use additive mask

        # 6. Compute attention weights (softmax over seq_len)
        # (batch_size, num_heads, 1, seq_len) -> (batch_size, num_heads, 1, seq_len)
        attention_weights = F.softmax(attention_scores, dim=-1)

        # Ensure weights for masked tokens are 0 post-softmax for accurate averaging/interpretation
        if attention_mask is not None:
            # Expand mask for broadcasting: (batch_size, 1, 1, seq_len)
            bool_mask = attention_mask.unsqueeze(1).unsqueeze(2) == 0
            attention_weights = attention_weights.masked_fill(bool_mask, 0.0)

        # Store average weights for potential analysis (optional)
        avg_attention_weights = attention_weights.squeeze(2).mean(
            dim=1
        )  # Avg over heads -> (batch_size, seq_len)

        attention_weights = self.attention_dropout(attention_weights)

        # 7. Compute weighted sum of Values
        # (batch_size, num_heads, 1, seq_len) @ (batch_size, num_heads, seq_len, head_dim)
        # -> (batch_size, num_heads, 1, head_dim)
        weighted_values = torch.matmul(attention_weights, values)

        # 8. Concatenate heads and project
        # Squeeze the query dim: (batch_size, num_heads, head_dim)
        weighted_values = weighted_values.squeeze(2)
        # Transpose -> (batch_size, head_dim, num_heads)? No.
        # Want (batch_size, num_heads * head_dim) = (batch_size, hidden_dim)
        # contiguous() before view is important after transpose
        concatenated_output = (
            weighted_values.transpose(1, 2).contiguous().view(batch_size, -1)
        )

        # Apply final output projection
        pooled_output = self.out_proj(concatenated_output)  # (batch_size, hidden_dim)

        return pooled_output, avg_attention_weights


# --- Revised TextProbNet ---
class TextProbNet(nn.Module):
    """
    End-to-end model using a Transformer encoder (e.g., ModernBERT)
    followed by a Multi-Head Attention Pooling head to output a score (using GELU).
    """

    def __init__(
        self,
        model_name="answerdotai/ModernBERT-large",
        dropout_rate=0.1,
        num_pooling_heads=8,  # Added parameter for pooling heads
        attn_implementation=None,
        gradient_checkpointing=False,
        **kwargs,  # Absorb potential extra kwargs from config loading
    ):
        super().__init__()
        self.model_name = model_name
        self.num_pooling_heads = num_pooling_heads  # Store this early

        # --- Load Transformer Encoder ---
        # Load config first to get hidden_dim
        try:
            config = AutoConfig.from_pretrained(
                model_name, output_attentions=False, output_hidden_states=False
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load AutoConfig for {model_name}. Check model name and internet connection. Error: {e}"
            )

        self.hidden_dim = config.hidden_size
        model_args = {"config": config}

        # Handle attn_implementation argument
        if attn_implementation and attn_implementation in ["sdpa", "flash_attention_2"]:
            if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
                print(
                    f"Attempting to load model '{model_name}' with attn_implementation='{attn_implementation}'"
                )
                model_args["attn_implementation"] = attn_implementation
            else:
                warnings.warn(
                    f"attn_implementation='{attn_implementation}' requested, but torch.nn.functional.scaled_dot_product_attention not found (requires PyTorch >= 2.0). Ignoring attn_implementation."
                )
        elif attn_implementation:
            warnings.warn(
                f"Unsupported attn_implementation value: '{attn_implementation}'. Needs to be 'sdpa' or 'flash_attention_2'. Ignoring."
            )

        # Load the base model
        try:
            self.bert = AutoModel.from_pretrained(model_name, **model_args)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load AutoModel for {model_name}. Check model name and internet connection. Error: {e}"
            )

        # --- Enable Gradient Checkpointing ---
        self.use_gradient_checkpointing = gradient_checkpointing
        if self.use_gradient_checkpointing:
            if hasattr(self.bert, "gradient_checkpointing_enable"):
                print("Enabling gradient checkpointing for the base transformer model.")
                self.bert.gradient_checkpointing_enable()
            else:
                warnings.warn(
                    "gradient_checkpointing=True requested, but model does not have 'gradient_checkpointing_enable' method. Check model compatibility."
                )
                self.use_gradient_checkpointing = False

        # --- Multi-Head Attention Pooling Head ---
        # Ensure hidden_dim is compatible with num_pooling_heads
        if self.hidden_dim % self.num_pooling_heads != 0:
            raise ValueError(
                f"Hidden dimension ({self.hidden_dim}) is not divisible by the number of pooling heads ({self.num_pooling_heads}). Please choose compatible values."
            )

        self.attention_pooling_head = MultiHeadAttentionPooling(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_pooling_heads,
            dropout_rate=dropout_rate,
        )

        # --- Final Prediction Layer ---
        self.dropout = nn.Dropout(dropout_rate)
        self.final_classifier = nn.Linear(self.hidden_dim, 1)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass of the model.

        Args:
            input_ids (torch.Tensor): Input token IDs (batch_size, seq_len).
            attention_mask (torch.Tensor): Attention mask (batch_size, seq_len).

        Returns:
            torch.Tensor: Tensor of scores (batch_size,). Activated by GELU.
            torch.Tensor: Average attention weights from the pooling layer (batch_size, seq_len).
        """
        # --- Get Transformer Embeddings ---
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            output_attentions=False,  # Explicitly False as we don't use them here
            output_hidden_states=False,  # Explicitly False
        )
        sequence_output = outputs.last_hidden_state  # (batch_size, seq_len, hidden_dim)

        # --- Apply Multi-Head Attention Pooling Head ---
        pooled_output, avg_attention_weights = self.attention_pooling_head(
            sequence_output=sequence_output,
            attention_mask=attention_mask,
        )

        # --- Final Prediction ---
        pooled_output = self.dropout(pooled_output)
        logits = self.final_classifier(pooled_output)  # (batch_size, 1)

        # --- Output Score (using GELU) ---
        scores = F.gelu(logits)  # (batch_size, 1)

        return scores.squeeze(-1), avg_attention_weights

    def save_pretrained(self, save_directory):
        """Saves model state dict and custom config."""
        if not os.path.exists(save_directory):
            os.makedirs(save_directory)
        print(
            f"Saving model state_dict to {os.path.join(save_directory, 'pytorch_model.bin')}"
        )
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))

        # Save necessary config attributes for re-loading
        custom_config = {
            "model_name": self.model_name,
            "num_pooling_heads": self.num_pooling_heads,
            # Add any other critical __init__ params derived within init or passed
            "hidden_dim": self.hidden_dim,  # Good practice to save this too
            "dropout_rate": self.dropout.p,  # Save dropout rate used
            # Note: Be careful about saving args like attn_implementation or gradient_checkpointing
            # if they affect model loading itself. Usually, they are runtime flags.
        }
        config_path = os.path.join(save_directory, "custom_config.json")
        print(f"Saving custom model config to {config_path}")
        with open(config_path, "w") as f:
            json.dump(custom_config, f, indent=2)

    @classmethod
    def from_pretrained(cls, pretrained_path, *model_args, **kwargs):
        """Loads model state dict and custom config."""
        print(f"Loading model configuration and state_dict from {pretrained_path}")

        # Load custom config first
        config_path = os.path.join(pretrained_path, "custom_config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"Custom config file not found at {config_path}. Cannot load model."
            )

        with open(config_path, "r") as f:
            custom_config = json.load(f)

        # Update kwargs with loaded config, prioritizing explicit kwargs passed to function
        config_kwargs = {k: v for k, v in custom_config.items() if k not in kwargs}
        kwargs.update(config_kwargs)

        # Ensure essential args are present (e.g., model_name needs to be in kwargs now)
        if "model_name" not in kwargs:
            raise ValueError(
                "model_name must be present in the saved custom_config.json or passed explicitly to from_pretrained."
            )
        if "num_pooling_heads" not in kwargs:
            warnings.warn(
                "num_pooling_heads not found in config or kwargs, using default value (8)."
            )
            kwargs.setdefault("num_pooling_heads", 8)  # Set default if missing

        # Instantiate the model using loaded config and provided args/kwargs
        # model_args (like potential config overrides) should be handled appropriately if used
        model = cls(*model_args, **kwargs)

        # Load state dict
        state_dict_path = os.path.join(pretrained_path, "pytorch_model.bin")
        if not os.path.exists(state_dict_path):
            raise FileNotFoundError(
                f"Model state dict file not found at {state_dict_path}. Cannot load model weights."
            )

        state_dict = torch.load(
            state_dict_path, map_location=torch.device("cpu")
        )  # Ensure map_location='cpu'
        try:
            missing_keys, unexpected_keys = model.load_state_dict(
                state_dict, strict=False
            )
            # Filter out known benign missing keys if any (e.g., from base model if only saving head)
            # Example: keys_to_ignore = {'bert.pooler.dense.weight', 'bert.pooler.dense.bias'}
            # missing_keys = [k for k in missing_keys if k not in keys_to_ignore]
            if missing_keys:
                print("Warning: Missing keys during state_dict loading:", missing_keys)
            if unexpected_keys:
                print(
                    "Warning: Unexpected keys during state_dict loading:",
                    unexpected_keys,
                )
        except Exception as e:
            print(f"Error loading state_dict: {e}")
            raise e  # Re-raise

        print("Model loaded successfully.")
        return model


# Example Usage (Commented out due to execution environment limitations)
if __name__ == "__main__":
    # Example configuration
    # Using a smaller model for quick test that is likely available
    model_name_test = "answerdotai/ModernBERT-large"

    try:
        # Check hidden dim for the test model
        test_config = AutoConfig.from_pretrained(model_name_test)
        hidden_dim_test = test_config.hidden_size  # Should be 768 for bert-base
        vocab_size_test = test_config.vocab_size

        seq_len = 64  # Shorter sequence for faster test
        batch_size = 2
        # Ensure num_pooling_heads is compatible with hidden_dim_test
        if hidden_dim_test % 12 == 0:  # 768 is divisible by 12
            num_pooling_heads_test = 12
        elif hidden_dim_test % 8 == 0:
            num_pooling_heads_test = 8
        else:
            num_pooling_heads_test = 4 if hidden_dim_test % 4 == 0 else 1
            print(
                f"Warning: Using {num_pooling_heads_test} pooling heads as 12/8 didn't match hidden dim {hidden_dim_test}"
            )

        # Create dummy input
        dummy_input_ids = torch.randint(100, vocab_size_test, (batch_size, seq_len))
        dummy_attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        # Add some padding
        dummy_attention_mask[0, -5:] = 0
        dummy_attention_mask[1, -10:] = 0

        # Instantiate the model
        model = TextProbNet(
            model_name=model_name_test,
            num_pooling_heads=num_pooling_heads_test,
            dropout_rate=0.1,  # Example dropout
            gradient_checkpointing=False,
        )
        model.eval()

        # Forward pass
        with torch.no_grad():
            scores, attn_weights = model(dummy_input_ids, dummy_attention_mask)

        print("--- Model Test ---")
        print(f"Using model: {model_name_test}")
        print(f"Hidden Dim: {model.hidden_dim}")
        print(f"Num Pooling Heads: {model.num_pooling_heads}")
        print("Input IDs shape:", dummy_input_ids.shape)
        print("Attention Mask shape:", dummy_attention_mask.shape)
        print("Output Scores shape:", scores.shape)
        print("Output Avg Attention Weights shape:", attn_weights.shape)
        print("Example Scores:", scores)

        # Test save/load
        save_dir = "./temp_model_save_mh_v2"
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)  # Clean up previous run

        model.save_pretrained(save_dir)

        # Load the model back
        # Pass required args if not fully saved/loaded via config yet, or rely on config
        loaded_model = TextProbNet.from_pretrained(
            save_dir
        )  # Relying on custom_config.json
        loaded_model.eval()
        with torch.no_grad():
            loaded_scores, loaded_attn_weights = loaded_model(
                dummy_input_ids, dummy_attention_mask
            )

        print("\n--- Loaded Model Test ---")
        print(f"Loaded model name: {loaded_model.model_name}")
        print(f"Loaded num pooling heads: {loaded_model.num_pooling_heads}")
        print("Loaded Scores shape:", loaded_scores.shape)
        print("Loaded Avg Attention Weights shape:", loaded_attn_weights.shape)
        # Check if outputs are the same
        scores_match = torch.allclose(scores, loaded_scores, atol=1e-6)
        weights_match = torch.allclose(attn_weights, loaded_attn_weights, atol=1e-6)
        print(f"Scores match: {scores_match}")
        print(f"Weights match: {weights_match}")
        if not scores_match or not weights_match:
            print("Difference in scores:", torch.abs(scores - loaded_scores).max())
            print(
                "Difference in weights:",
                torch.abs(attn_weights - loaded_attn_weights).max(),
            )

        # Clean up saved files
        shutil.rmtree(save_dir)
        print(f"\nSuccessfully tested save/load. Cleaned up {save_dir}.")

    except Exception as e:
        print(f"\n--- Error during Model Test ---")
        print(f"An error occurred: {e}")
        import traceback

        print(traceback.format_exc())
        print(
            "This might be due to environment issues (like missing CUDA/dependencies) or code errors."
        )
        # Clean up potentially created directory on error
        if "save_dir" in locals() and os.path.exists(save_dir):
            try:
                shutil.rmtree(save_dir)
                print(f"(Cleaned up {save_dir} after error)")
            except Exception as cleanup_e:
                print(f"(Error cleaning up {save_dir}: {cleanup_e})")

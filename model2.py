# model.py the simpler HEAD model

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
import warnings


# --- Attention Pooling Module ---
class AttentionPooling(nn.Module):
    """
    Performs attention pooling on a sequence of embeddings.

    Args:
        hidden_dim (int): The dimension of the hidden states.
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Layer to transform hidden states before attention score calculation
        self.attention_transform = nn.Linear(hidden_dim, hidden_dim)
        # Learnable context vector (query) used to compute attention scores
        self.context_vector = nn.Parameter(torch.Tensor(hidden_dim))
        # Initialize the context vector - good initialization is important
        nn.init.xavier_uniform_(self.context_vector.unsqueeze(1))  # Or use normal_

    def forward(self, sequence_output, attention_mask):
        """
        Args:
            sequence_output (torch.Tensor): Embeddings for the sequence
                (batch_size, seq_len, hidden_dim).
            attention_mask (torch.Tensor): Mask indicating non-padding tokens
                (batch_size, seq_len), 1 for real tokens, 0 for padding.

        Returns:
            torch.Tensor: Pooled representation of the sequence (batch_size, hidden_dim).
            torch.Tensor: Attention weights (batch_size, seq_len).
        """
        batch_size, seq_len, _ = sequence_output.size()

        # 1. Transform hidden states
        # (batch_size, seq_len, hidden_dim) -> (batch_size, seq_len, hidden_dim)
        transformed_output = torch.tanh(self.attention_transform(sequence_output))

        # 2. Compute attention scores by dot product with the context vector
        # (batch_size, seq_len, hidden_dim) * (hidden_dim) -> (batch_size, seq_len)
        # We need to match dimensions for matmul: transpose context_vector or output
        # Alternative: element-wise multiply then sum, or use einsum
        # Using matmul: (batch_size, seq_len, hidden_dim) @ (hidden_dim, 1) -> (batch_size, seq_len, 1) -> squeeze
        attention_scores = torch.matmul(
            transformed_output, self.context_vector
        )  # Check dimensions if context_vector is (hidden_dim,)
        # If context_vector is (hidden_dim,), matmul results in (batch_size, seq_len) directly.

        # 3. Apply the mask (set scores for padding tokens to a very low value)
        # attention_mask is (batch_size, seq_len), 1 for real tokens, 0 for padding
        # We want to fill where mask is 0.
        attention_scores = attention_scores.masked_fill(attention_mask == 0, -1e9)

        # 4. Compute attention weights using softmax
        # (batch_size, seq_len) -> (batch_size, seq_len)
        attention_weights = F.softmax(attention_scores, dim=1)

        # 5. Compute the weighted sum of the original sequence embeddings
        # Need weights shape (batch_size, 1, seq_len) to multiply with sequence_output (batch_size, seq_len, hidden_dim)
        # torch.bmm: (batch_size, 1, seq_len) @ (batch_size, seq_len, hidden_dim) -> (batch_size, 1, hidden_dim)
        pooled_output = torch.bmm(attention_weights.unsqueeze(1), sequence_output)
        # Squeeze the middle dimension -> (batch_size, hidden_dim)
        pooled_output = pooled_output.squeeze(1)

        return pooled_output, attention_weights


# --- Revised TextProbNet ---
class TextProbNet(nn.Module):
    """
    End-to-end model using a Transformer encoder (e.g., ModernBERT)
    followed by an Attention Pooling head to output a single probability.
    """

    def __init__(
        self,
        model_name="answerdotai/ModernBERT-large",
        dropout_rate=0.1,  # Dropout before the final linear layer
        attn_implementation=None,
        gradient_checkpointing=False,
    ):
        super().__init__()
        self.model_name = model_name

        # --- Load Transformer Encoder (same as before) ---
        config = AutoConfig.from_pretrained(
            model_name, output_attentions=False, output_hidden_states=False
        )
        self.hidden_dim = config.hidden_size
        model_args = {"config": config}
        # (attn_implementation logic remains the same)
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

        self.bert = AutoModel.from_pretrained(model_name, **model_args)

        # --- Enable Gradient Checkpointing (same as before) ---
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

        # --- Attention Pooling Head ---
        self.attention_pooling_head = AttentionPooling(self.hidden_dim)

        # --- Final Prediction Layer ---
        self.dropout = nn.Dropout(dropout_rate)
        # Single linear layer after pooling
        self.final_classifier = nn.Linear(self.hidden_dim, 1)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass of the model.

        Args:
            input_ids (torch.Tensor): Input token IDs (batch_size, seq_len).
            attention_mask (torch.Tensor): Attention mask (batch_size, seq_len).

        Returns:
            torch.Tensor: Tensor of probabilities (batch_size,).
            torch.Tensor: Attention weights from the pooling layer (batch_size, seq_len).
        """
        # --- Get Transformer Embeddings ---
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            output_attentions=False,
            output_hidden_states=False,
        )
        sequence_output = outputs.last_hidden_state  # (batch_size, seq_len, hidden_dim)

        # --- Apply Attention Pooling Head ---
        # pooled_output shape: (batch_size, hidden_dim)
        # attention_weights shape: (batch_size, seq_len)
        pooled_output, attention_weights = self.attention_pooling_head(
            sequence_output=sequence_output,
            attention_mask=attention_mask,  # Pass the mask!
        )

        # --- Final Prediction ---
        pooled_output = self.dropout(pooled_output)
        logits = self.final_classifier(pooled_output)  # (batch_size, 1)

        # --- Output Probability ---
        probability = torch.sigmoid(logits)  # (batch_size, 1)

        # Return probability squeezed and the attention weights from the head
        return probability.squeeze(-1), attention_weights

    # Optional save/load methods remain the same as previous version
    def save_pretrained(self, save_directory):
        print(f"Saving model state_dict to {save_directory}")
        torch.save(self.state_dict(), f"{save_directory}/pytorch_model.bin")
        self.bert.config.save_pretrained(save_directory)
        print(f"Model configuration saved to {save_directory}")

    @classmethod
    def from_pretrained(cls, pretrained_path, *model_args, **kwargs):
        print(f"Loading model state_dict from {pretrained_path}")
        model = cls(*model_args, **kwargs)  # Instantiate the model first
        state_dict = torch.load(
            f"{pretrained_path}/pytorch_model.bin", map_location="cpu"
        )
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print("Warning: Missing keys:", missing_keys)
        if unexpected_keys:
            print("Warning: Unexpected keys:", unexpected_keys)
        print("Model loaded successfully.")
        return model

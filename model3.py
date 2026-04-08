import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
import warnings
import math
import json
import os
import shutil
from peft import PeftModel  # Import for LoRA merging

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

        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.query_vectors = nn.Parameter(torch.Tensor(num_heads, self.head_dim))

        self.attention_dropout = nn.Dropout(dropout_rate)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.query_vectors, std=0.02)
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
        batch_size, seq_len, _ = sequence_output.size()

        keys = self.key_proj(sequence_output)
        values = self.value_proj(sequence_output)

        keys = keys.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        queries = self.query_vectors.unsqueeze(0).unsqueeze(2).expand(batch_size, -1, 1, -1)

        attention_scores = torch.matmul(queries, keys.transpose(-2, -1))
        attention_scores = attention_scores / math.sqrt(self.head_dim)

        if attention_mask is not None:
            additive_mask = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2) * -1e9
            attention_scores += additive_mask

        attention_weights = F.softmax(attention_scores, dim=-1)

        if attention_mask is not None:
            bool_mask = attention_mask.unsqueeze(1).unsqueeze(2) == 0
            attention_weights = attention_weights.masked_fill(bool_mask, 0.0)

        avg_attention_weights = attention_weights.squeeze(2).mean(dim=1)
        attention_weights = self.attention_dropout(attention_weights)

        weighted_values = torch.matmul(attention_weights, values)
        weighted_values = weighted_values.squeeze(2)
        concatenated_output = weighted_values.transpose(1, 2).contiguous().view(batch_size, -1)
        pooled_output = self.out_proj(concatenated_output)

        return pooled_output, avg_attention_weights

class SentenceDeltaHead(nn.Module):
    """Predicts contextualized per-sentence marginal contributions from one full encoding."""

    def __init__(self, hidden_dim, dropout_rate=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        self.output = nn.Linear(hidden_dim, 1)
        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.fusion:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.output.weight)
        if self.output.bias is not None:
            nn.init.zeros_(self.output.bias)

    def forward(self, sentence_embeddings, global_embedding):
        global_features = global_embedding.unsqueeze(1).expand(-1, sentence_embeddings.size(1), -1)
        fused = torch.cat(
            [
                sentence_embeddings,
                global_features,
                sentence_embeddings * global_features,
            ],
            dim=-1,
        )
        contextualized = self.fusion(fused)
        deltas = self.output(contextualized).squeeze(-1)
        return contextualized, deltas

# --- Revised TextProbNet ---
class TextProbNet(nn.Module):
    """
    End-to-end model using a Transformer encoder (e.g., ModernBERT)
    followed by a Multi-Head Attention Pooling head to output a score.
    """
    def __init__(
        self,
        model_name="answerdotai/ModernBERT-large",
        dropout_rate=0.1,
        num_pooling_heads=8,
        model_variant="legacy",
        attn_implementation=None,
        gradient_checkpointing=False,
        torch_dtype=None,
        **kwargs
    ):
        super().__init__()
        self.model_name = model_name
        self.num_pooling_heads = num_pooling_heads
        self.model_variant = model_variant

        if self.model_variant not in {"legacy", "amortized"}:
            raise ValueError(f"Unsupported model_variant: {self.model_variant}")

        try:
            config = AutoConfig.from_pretrained(
                model_name, output_attentions=False, output_hidden_states=False
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load AutoConfig for {model_name}. Error: {e}")

        self.hidden_dim = config.hidden_size
        model_args = {"config": config}

        if attn_implementation and attn_implementation in ["sdpa", "flash_attention_2", "eager"]:
            if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
                print(f"Loading model '{model_name}' with attn_implementation='{attn_implementation}'")
                model_args["attn_implementation"] = attn_implementation
            else:
                warnings.warn(
                    f"attn_implementation='{attn_implementation}' requested, but scaled_dot_product_attention not found. Ignoring."
                )
        elif attn_implementation:
            warnings.warn(
                f"Unsupported attn_implementation: '{attn_implementation}'. Ignoring."
            )

        if torch_dtype is not None:
            print(f"Loading model weights with dtype={torch_dtype}")
            model_args["dtype"] = torch_dtype

        try:
            self.bert = AutoModel.from_pretrained(model_name, **model_args)
        except Exception as e:
            raise RuntimeError(f"Failed to load AutoModel for {model_name}. Error: {e}")

        self.use_gradient_checkpointing = gradient_checkpointing
        if self.use_gradient_checkpointing:
            if hasattr(self.bert, "gradient_checkpointing_enable"):
                print("Enabling gradient checkpointing for the base transformer model.")
                self.bert.gradient_checkpointing_enable()
            else:
                warnings.warn(
                    "gradient_checkpointing=True requested, but model does not support it."
                )
                self.use_gradient_checkpointing = False

        if self.hidden_dim % self.num_pooling_heads != 0:
            raise ValueError(
                f"Hidden dimension ({self.hidden_dim}) is not divisible by num_pooling_heads ({self.num_pooling_heads})."
            )

        self.attention_pooling_head = MultiHeadAttentionPooling(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_pooling_heads,
            dropout_rate=dropout_rate,
        )

        self.dropout = nn.Dropout(dropout_rate)
        self.final_classifier = nn.Linear(self.hidden_dim, 1)
        if self.model_variant == "amortized":
            self.sentence_delta_head = SentenceDeltaHead(
                hidden_dim=self.hidden_dim,
                dropout_rate=dropout_rate,
            )

    def _pool_sentence_embeddings(self, sequence_output, sentence_token_mask):
        if sentence_token_mask is None:
            return None, None

        sentence_token_mask = sentence_token_mask.to(device=sequence_output.device, dtype=sequence_output.dtype)
        token_counts = sentence_token_mask.sum(dim=-1, keepdim=True)
        safe_counts = token_counts.clamp_min(1.0)
        sentence_embeddings = torch.einsum("bsh,bns->bnh", sequence_output, sentence_token_mask) / safe_counts
        sentence_valid_mask = token_counts.squeeze(-1) > 0
        sentence_embeddings = sentence_embeddings * sentence_valid_mask.unsqueeze(-1)
        return sentence_embeddings, sentence_valid_mask

    def forward(self, input_ids, attention_mask, sentence_token_mask=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            output_attentions=False,
            output_hidden_states=False,
        )
        sequence_output = outputs.last_hidden_state

        pooled_output, avg_attention_weights = self.attention_pooling_head(
            sequence_output=sequence_output,
            attention_mask=attention_mask,
        )

        global_embedding = pooled_output
        pooled_output = self.dropout(pooled_output)
        logits = self.final_classifier(pooled_output)

        if self.model_variant != "amortized" or sentence_token_mask is None:
            return logits.squeeze(-1), avg_attention_weights

        sentence_embeddings, sentence_valid_mask = self._pool_sentence_embeddings(
            sequence_output=sequence_output,
            sentence_token_mask=sentence_token_mask,
        )
        contextualized_sentence_embeddings, sentence_deltas = self.sentence_delta_head(
            sentence_embeddings=sentence_embeddings,
            global_embedding=global_embedding,
        )
        sentence_deltas = sentence_deltas.masked_fill(~sentence_valid_mask, 0.0)

        return {
            "chunk_logits": logits.squeeze(-1),
            "avg_attention_weights": avg_attention_weights,
            "sentence_embeddings": sentence_embeddings,
            "contextualized_sentence_embeddings": contextualized_sentence_embeddings,
            "sentence_deltas": sentence_deltas,
            "sentence_valid_mask": sentence_valid_mask,
        }

    def merge_lora_weights(self):
        """
        Merges LoRA weights into the base transformer model, converting the PEFT model
        to a standard AutoModel. Must be called before saving if the model uses LoRA.
        """
        if isinstance(self.bert, PeftModel):
            print("Merging LoRA weights into the base transformer model...")
            try:
                # Merge LoRA weights and unload the PEFT wrapper
                self.bert = self.bert.merge_and_unload()
                print("LoRA weights merged successfully.")
            except Exception as e:
                raise RuntimeError(f"Failed to merge LoRA weights: {e}")
        else:
            print("No LoRA weights detected. Skipping merge.")

    def save_pretrained(self, save_directory):
        """Saves the full model state dict and custom config."""
        if not os.path.exists(save_directory):
            os.makedirs(save_directory)

        # Save the full model state dict
        state_dict_path = os.path.join(save_directory, "pytorch_model.bin")
        print(f"Saving full model state_dict to {state_dict_path}")
        torch.save(self.state_dict(), state_dict_path)

        # Save custom config
        custom_config = {
            "model_name": self.model_name,
            "num_pooling_heads": self.num_pooling_heads,
            "hidden_dim": self.hidden_dim,
            "dropout_rate": self.dropout.p,
            "model_variant": self.model_variant,
        }
        config_path = os.path.join(save_directory, "custom_config.json")
        print(f"Saving custom model config to {config_path}")
        with open(config_path, "w") as f:
            json.dump(custom_config, f, indent=2)

    @classmethod
    def from_pretrained(cls, pretrained_path, *model_args, **kwargs):
        """
        Loads the full model from a pretrained directory.
        """
        print(f"Loading TextProbNet from {pretrained_path}")

        config_path = os.path.join(pretrained_path, "custom_config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file 'custom_config.json' not found in {pretrained_path}.")

        with open(config_path, "r") as f:
            config = json.load(f)

        init_params = {
            "model_name": config.get("model_name"),
            "num_pooling_heads": config.get("num_pooling_heads", 8),
            "dropout_rate": config.get("dropout_rate", 0.1),
            "model_variant": config.get("model_variant", "legacy"),
        }
        if not init_params["model_name"]:
            raise ValueError("'model_name' is missing from the configuration.")

        final_init_kwargs = {**init_params, **kwargs}
        constructor_args_keys = [
            "model_name",
            "dropout_rate",
            "num_pooling_heads",
            "model_variant",
            "attn_implementation",
            "gradient_checkpointing",
        ]
        actual_constructor_args = {
            key: final_init_kwargs[key] for key in constructor_args_keys if key in final_init_kwargs
        }

        print(f"Instantiating TextProbNet with: {actual_constructor_args}")
        model = cls(*model_args, **actual_constructor_args)

        state_dict_path = os.path.join(pretrained_path, "pytorch_model.bin")
        if not os.path.exists(state_dict_path):
            raise FileNotFoundError(f"Model state dict file 'pytorch_model.bin' not found at {state_dict_path}.")

        print(f"Loading state_dict from {state_dict_path}")
        state_dict = torch.load(state_dict_path, map_location=torch.device("cpu"))

        try:
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=True)
            if missing_keys:
                print(f"Warning: Missing keys: {missing_keys}")
            if unexpected_keys:
                print(f"Warning: Unexpected keys: {unexpected_keys}")
        except RuntimeError as e:
            print(f"Error loading state_dict with strict=True: {e}")
            print("Attempting to load with strict=False...")
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            print(f"Missing keys: {missing_keys if missing_keys else 'None'}")
            print(f"Unexpected keys: {unexpected_keys if unexpected_keys else 'None'}")

        print("TextProbNet model loaded successfully.")
        return model

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name_test = "answerdotai/ModernBERT-large"
    try:
        test_config = AutoConfig.from_pretrained(model_name_test)
        hidden_dim_test = test_config.hidden_size
        vocab_size_test = test_config.vocab_size

        seq_len = 64
        batch_size = 2
        num_pooling_heads_test = 12 if hidden_dim_test % 12 == 0 else 8 if hidden_dim_test % 8 == 0 else 4
        if num_pooling_heads_test == 4:
            print(f"Warning: Using {num_pooling_heads_test} pooling heads as 12/8 didn't match hidden dim {hidden_dim_test}")

        dummy_input_ids = torch.randint(100, vocab_size_test, (batch_size, seq_len)).to(device)
        dummy_attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long).to(device)
        dummy_attention_mask[0, -5:] = 0
        dummy_attention_mask[1, -10:] = 0

        model = TextProbNet(
            model_name=model_name_test,
            num_pooling_heads=num_pooling_heads_test,
            dropout_rate=0.1,
            gradient_checkpointing=False,
        ).to(device)
        model.eval()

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

        save_dir = "./temp_model_save_mh_v2"
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)

        model.save_pretrained(save_dir)

        loaded_model = TextProbNet.from_pretrained(save_dir).to(device)
        loaded_model.eval()
        with torch.no_grad():
            loaded_scores, loaded_attn_weights = loaded_model(dummy_input_ids, dummy_attention_mask)

        print("\n--- Loaded Model Test ---")
        print(f"Loaded model name: {loaded_model.model_name}")
        print(f"Loaded num pooling heads: {loaded_model.num_pooling_heads}")
        print("Loaded Scores shape:", loaded_scores.shape)
        print("Loaded Avg Attention Weights shape:", loaded_attn_weights.shape)
        scores_match = torch.allclose(scores, loaded_scores, atol=1e-6)
        weights_match = torch.allclose(attn_weights, loaded_attn_weights, atol=1e-6)
        print(f"Scores match: {scores_match}")
        print(f"Weights match: {weights_match}")
        if not scores_match or not weights_match:
            print("Difference in scores:", torch.abs(scores - loaded_scores).max())
            print("Difference in weights:", torch.abs(attn_weights - loaded_attn_weights).max())

        shutil.rmtree(save_dir)
        print(f"\nSuccessfully tested save/load. Cleaned up {save_dir}.")

    except Exception as e:
        print(f"\n--- Error during Model Test ---")
        print(f"An error occurred: {e}")
        import traceback
        print(traceback.format_exc())
        if "save_dir" in locals() and os.path.exists(save_dir):
            try:
                shutil.rmtree(save_dir)
                print(f"(Cleaned up {save_dir} after error)")
            except Exception as cleanup_e:
                print(f"(Error cleaning up {save_dir}: {cleanup_e})")

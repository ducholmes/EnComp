# -----------------------------------------------------------------------------
#  Revised TextProbNet *with LoRA-aware saving* and *flash-attention option*
#  (class names unchanged to keep backward compatibility)
# -----------------------------------------------------------------------------
#  - attn_implementation is forwarded to the HF AutoModel so you can pass
#      "flash_attention_2" (or anything supported).
#  - Utility helpers  `save_pretrained_merged`  and  `load_pretrained_merged`
#    allow you to merge LoRA adapters into the base weights when saving.
# -----------------------------------------------------------------------------

from __future__ import annotations
import os
import json
import math
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig, PreTrainedModel

# ---------------------------------------------------------------------------
#  Optional LoRA / PEFT support (won't crash if PEFT not installed)
# ---------------------------------------------------------------------------
try:
    from peft import PeftModel
except ImportError:  # pragma: no cover - PEFT not available
    PeftModel = tuple()  # empty tuple makes isinstance(x, PeftModel) -> False

# ===============================  MODEL  ====================================
class TextProbNet(nn.Module):
    """Transformer encoder - Multi-Head-Attention pooling - 2 heads:
        1. regression score  p(q | context)
        2. logit for *bag is answerable?*
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        dropout_rate: float = 0.1,
        num_pooling_heads: int = 8,
        attn_implementation: Optional[str] = None,  # e.g. "flash_attention_2"
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_pooling_heads = num_pooling_heads

        # ---- HF backbone --------------------------------------------------
        config = AutoConfig.from_pretrained(model_name)
        if attn_implementation is not None:
            # new in transformers >= 4.37
            config.attn_implementation = attn_implementation
        self.encoder: PreTrainedModel = AutoModel.from_pretrained(
            model_name,
            config=config,
            attn_implementation=attn_implementation,
        )
        self.hidden_dim = config.hidden_size

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        assert self.hidden_dim % num_pooling_heads == 0, "hidden_size must be divisible by num_pooling_heads"
        self.head_dim = self.hidden_dim // num_pooling_heads

        # learnable pooling
        self.key    = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.value  = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.query  = nn.Parameter(torch.randn(num_pooling_heads, self.head_dim) * 0.02)
        self.proj   = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.dropout = nn.Dropout(dropout_rate)
        self.final_classifier   = nn.Linear(self.hidden_dim, 1)  # regression head
        self.answerability_head = nn.Linear(self.hidden_dim, 1)  # yes / no head

    # ------------------------------------------------------------------
    def _mh_pool(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Multi-head attention pooling over the sequence."""
        bsz, seqlen, _ = seq.size()
        k = self.key(seq).view(bsz, seqlen, self.num_pooling_heads, self.head_dim).transpose(1, 2)
        v = self.value(seq).view(bsz, seqlen, self.num_pooling_heads, self.head_dim).transpose(1, 2)
        q = self.query.unsqueeze(0).unsqueeze(2)                           # (1, H, 1, D)
        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim) # (B, H, 1, L)
        if mask is not None:
            mask = (1 - mask.float()).unsqueeze(1).unsqueeze(2) * -1e4
            attn_scores = attn_scores + mask
        attn = attn_scores.softmax(dim=-1)                                # (B, H, 1, L)
        pooled = (attn @ v).squeeze(2)                                     # (B, H, D)
        pooled = pooled.transpose(1, 2).contiguous().view(bsz, -1)         # (B, H*D)
        return self.proj(pooled), attn.mean(dim=1)                         # (B, H) , (B, L)

    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
            scores      - (B,) raw regression scores
            ans_logits  - (B,) logit for answerability
            avg_attn    - (B,L) mean attention weights (optional visualisation)
        """
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        seq = enc_out.last_hidden_state                                   # (B, L, H)

        pooled, avg_attn = self._mh_pool(seq, attention_mask)
        pooled = self.dropout(pooled)

        scores     = F.gelu(self.final_classifier(pooled)).squeeze(-1)
        ans_logits = self.answerability_head(pooled).squeeze(-1)
        return scores, ans_logits, avg_attn

# =========================  LoRA-aware helpers  =============================

def _merge_if_lora(model: nn.Module) -> nn.Module:
    """If *model* is a PEFT/LoRA wrapper, merge and return the base model."""
    if isinstance(model, PeftModel):  # type: ignore[arg-type]
        return model.merge_and_unload()
    return model


def save_pretrained_merged(model: nn.Module, save_dir: str, **hf_kwargs) -> None:
    """Save a *merged* checkpoint (LoRA weights folded into base). If the model
    is not a PEFT/LoRA wrapper this is equivalent to `model.save_pretrained`.
    """
    os.makedirs(save_dir, exist_ok=True)
    base = _merge_if_lora(model)
    if hasattr(base, "save_pretrained"):
        base.save_pretrained(save_dir, **hf_kwargs)  # type: ignore[misc]
    else:
        # fallback: plain PyTorch save
        torch.save(base.state_dict(), os.path.join(save_dir, "pytorch_model.bin"))


def load_pretrained_merged(save_dir: str, **override_kwargs) -> TextProbNet:
    """Load a previously *merged* checkpoint into a fresh TextProbNet."""
    # minimal json stores the original backbone name & hyper-params
    cfg_path = os.path.join(save_dir, "textprobnet_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg: Dict = json.load(f)
    else:
        cfg = {}
    cfg.update(override_kwargs)
    model = TextProbNet(**cfg)
    bin_path = os.path.join(save_dir, "pytorch_model.bin")
    if os.path.exists(bin_path):
        state_dict = torch.load(bin_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
    else:
        # fall back to HF load_pretrained directory (Transformer-style)
        model.load_state_dict(torch.load(os.path.join(save_dir, "pytorch_model.pt")))
    return model

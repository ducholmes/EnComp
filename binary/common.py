from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from transformers import AutoTokenizer

from model3 import TextProbNet


BINARY_CONFIG_NAME = "binary_config.json"
DEFAULT_SENTENCE_THRESHOLD = 0.5
DEFAULT_MIN_KEEP = 0
DEFAULT_MAX_KEEP_RATIO = 1.0


def load_tokenizer_for_checkpoint(model_path: str | Path):
    """Load the checkpoint tokenizer, falling back to the base model tokenizer."""
    model_path = Path(model_path)
    config_path = model_path / "custom_config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        model_config = json.load(handle)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_config["model_name"], use_fast=True)

    if not tokenizer.is_fast:
        raise ValueError("The binary baseline requires a fast tokenizer with offset mappings.")
    return tokenizer


def load_textprobnet_checkpoint(
    model_path: str | Path,
    device: torch.device,
    attn_candidates: Optional[Sequence[str]] = None,
) -> TextProbNet:
    """Load a TextProbNet checkpoint with the same attention fallback pattern as root scripts."""
    model_path = Path(model_path)
    if attn_candidates is None:
        attn_candidates = ["flash_attention_2", "sdpa", "eager"] if device.type == "cuda" else ["eager"]

    last_error: Optional[BaseException] = None
    for attn_impl in attn_candidates:
        try:
            model = TextProbNet.from_pretrained(
                model_path,
                attn_implementation=attn_impl,
            )
            model.to(device)
            model.eval()
            print(f"Loaded binary baseline checkpoint with attn_implementation={attn_impl}")
            return model
        except Exception as exc:
            last_error = exc
            print(f"Binary checkpoint load failed with attn_implementation={attn_impl}: {exc}")

    raise RuntimeError(f"Failed to load checkpoint from {model_path}") from last_error


def write_binary_config(
    save_directory: str | Path,
    *,
    sentence_threshold: float = DEFAULT_SENTENCE_THRESHOLD,
    min_keep: int = DEFAULT_MIN_KEEP,
    max_keep_ratio: float = DEFAULT_MAX_KEEP_RATIO,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "baseline_type": "binary_sentence_classifier",
        "sentence_logit_field": "sentence_deltas",
        "sentence_threshold": sentence_threshold,
        "min_keep": min_keep,
        "max_keep_ratio": max_keep_ratio,
    }
    if extra:
        payload.update(extra)

    save_directory = Path(save_directory)
    with (save_directory / BINARY_CONFIG_NAME).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def read_binary_config(model_path: str | Path) -> Dict[str, Any]:
    config_path = Path(model_path) / BINARY_CONFIG_NAME
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def select_sentence_indices_from_logits(
    logits: torch.Tensor,
    valid_indices: Sequence[int],
    *,
    threshold: float = DEFAULT_SENTENCE_THRESHOLD,
    min_keep: int = DEFAULT_MIN_KEEP,
    max_keep_ratio: float = DEFAULT_MAX_KEEP_RATIO,
) -> List[int]:
    """Select original sentence indices from per-sentence binary logits."""
    if not valid_indices:
        return []
    if min_keep < 0:
        raise ValueError("min_keep must be non-negative.")
    if max_keep_ratio <= 0:
        raise ValueError("max_keep_ratio must be positive.")

    valid_indices = list(valid_indices)
    valid_logits = logits[torch.tensor(valid_indices, dtype=torch.long, device=logits.device)]
    probabilities = torch.sigmoid(valid_logits).detach().cpu()
    scored = [
        (original_idx, float(probabilities[row_idx].item()))
        for row_idx, original_idx in enumerate(valid_indices)
    ]
    scored.sort(key=lambda item: item[1], reverse=True)

    max_keep = min(
        len(scored),
        max(min_keep, int(math.ceil(len(scored) * max_keep_ratio))),
    )
    selected = [idx for idx, prob in scored if prob >= threshold]
    if len(selected) < min_keep:
        selected = [idx for idx, _ in scored[: min(min_keep, len(scored))]]
    if len(selected) > max_keep:
        selected = [idx for idx, _ in scored[:max_keep]]

    return sorted(selected)


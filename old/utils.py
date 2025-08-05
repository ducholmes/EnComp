import torch
from transformers import (
    AutoTokenizer,
)
from typing import List, Tuple, Optional, Set


def count_parameters(model):
    """
    Count the number of trainable parameters in the model

    Args:
        model: PyTorch model

    Returns:
        Total number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_tokens(text: str, model_name: str = "answerdotai/ModernBERT-base") -> int:
    """
    Count the number of tokens in a text string using ModernBERT tokenizer.
    
    Args:
        text: Input text string
        model_name: ModernBERT model name/path
        
    Returns:
        Number of tokens in the text
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokens = tokenizer.encode(text, add_special_tokens=True)
    return len(tokens)
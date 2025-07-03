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


# --- Sentence Boundary Detection Helper ---
# (Included here for completeness, you might move it to a utils.py)
def detect_sent_bound(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer: AutoTokenizer,
    period_token_ids: Set[int],
) -> Optional[List[Tuple[int, int]]]:
    """
    Helper function to detect sentence boundaries in a single tokenized sequence,
    respecting the attention mask.

    Args:
        input_ids: Input IDs tensor for a single sequence. Shape: [seq_len].
        attention_mask: Attention mask tensor for the sequence. Shape: [seq_len].
        tokenizer: The tokenizer used.
        period_token_ids: A set containing token IDs for sentence-ending punctuation.

    Returns:
        List of (start, end) token index tuples for each sentence, or None if errors occur.
        Indices are relative to the start of the sequence (including [CLS] potentially).
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 1:
        # print(f"Warning: Expected 1D Tensor for input_ids, got {type(input_ids)}")
        return None
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 1:
        # print(f"Warning: Expected 1D Tensor for attention_mask, got {type(attention_mask)}")
        return None

    # Determine actual sequence length excluding padding
    actual_seq_len = attention_mask.sum().item()
    if actual_seq_len == 0:
        return []  # Empty sequence

    # Work with the relevant part of the input_ids
    ids_list = input_ids[:actual_seq_len].tolist()

    boundaries = []
    start_idx = 0

    # Typically, we might want to ignore the initial [CLS] token for boundary detection
    # Adjust start_idx if your tokenizer adds [CLS] at the beginning
    first_token_id = tokenizer.cls_token_id
    if ids_list and ids_list[0] == first_token_id:
        start_idx = 1  # Start looking for sentences after [CLS]

    current_start = start_idx
    for i in range(start_idx, len(ids_list)):
        token_id = ids_list[i]
        # Check for period, question mark, or exclamation mark AND ensure it's not the last token
        # or handle the case where the last token is sentence ending punctuation.
        is_end_token = token_id in period_token_ids
        is_last_relevant_token = i == len(ids_list) - 1

        # If it's a sentence-ending token OR it's the very last token of the actual sequence
        if is_end_token or is_last_relevant_token:
            # Define the end index. +1 because slicing is exclusive at the end.
            end_idx = i + 1
            if end_idx > current_start:
                boundaries.append((current_start, end_idx))
            current_start = end_idx  # Start next sentence after this token

    # If the loop finishes and there's still content left (e.g., no punctuation at the end)
    # This check is partially covered by the `is_last_relevant_token` logic above,
    # but double-checking ensures robustness.
    # if current_start < len(ids_list):
    #     boundaries.append((current_start, len(ids_list)))

    # If no boundaries were found (e.g., very short text without punctuation),
    # treat the whole sequence (after potential CLS) as one sentence.
    if not boundaries and start_idx < len(ids_list):
        boundaries.append((start_idx, len(ids_list)))

    # Filter out empty spans just in case
    boundaries = [(s, e) for s, e in boundaries if e > s]

    return boundaries


def count_tokens_modernbert(text: str, model_name: str = "answerdotai/ModernBERT-base") -> int:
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


def get_sequence_length_modernbert(text: str, model_name: str = "answerdotai/ModernBERT-base") -> Tuple[int, torch.Tensor]:
    """
    Get sequence length and input_ids for a text string using ModernBERT tokenizer.
    
    Args:
        text: Input text string
        model_name: ModernBERT model name/path
        
    Returns:
        Tuple of (sequence_length, input_ids_tensor)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoding = tokenizer(text, return_tensors="pt", add_special_tokens=True)
    input_ids = encoding['input_ids'].squeeze(0)  # Remove batch dimension
    return input_ids.size(0), input_ids
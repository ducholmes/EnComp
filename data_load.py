import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase
import functools
from typing import List, Dict, Any
import json


class SentImpSet(Dataset):
    """
    PyTorch Dataset for Sentence Importance Task.

    Each item corresponds to an original example (query, full_context, sentences).
    It returns the necessary components for the collate_fn to generate
    N+1 input sequences per example.
    """

    def __init__(self, data: List[Dict[str, Any]], tokenizer: PreTrainedTokenizerBase):
        """
        Args:
            data (List[Dict[str, Any]]): A list of dictionaries, where each dict
                                         represents an example (like the sample).
        """
        self.data = data
        self.tokenizer = tokenizer  # Store tokenizer for potential use if needed

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Gets the raw data needed to generate N+1 sequences later.
        """
        example = self.data[idx]
        question = example["question"]
        sentences_data = example["sentences"]

        sentence_texts = [s_data["sentence"] for s_data in sentences_data]
        # Convert labels to numerical format (0 for 'no', 1 for 'critical')
        labels = [
            1 if "yes" in s_data["label"].lower() else 0 for s_data in sentences_data
        ]

        example_id = idx

        return {
            "example_id": example_id,
            "question": question,
            "full_context": example["full_context"],
            "sentence_texts": sentence_texts,
            "labels": labels,  # List of numerical labels [0, 1]
        }


def collate_fn_sent_imp(
    batch_of_examples: List[Dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dict[str, Any]:
    """
    Custom collate_fn for Sentence Importance Task.

    Takes a list of raw examples (from Dataset.__getitem__) and generates
    the N+1 input sequences for each example, batches them together,
    and includes tracking information.

    Args:
        batch_of_examples (List[Dict[str, Any]]): A list of outputs from
                                                   SentenceImportanceDataset.__getitem__.
        tokenizer (PreTrainedTokenizerBase): Hugging Face tokenizer instance.
        max_length (int): Maximum sequence length for truncation.

    Returns:
        Dict[str, Any]: A dictionary containing batched tensors and metadata:
            - 'input_ids': Batched input IDs.
            - 'attention_mask': Batched attention masks.
            - 'token_type_ids': Batched token type IDs (if applicable).
            - 'origin_ids': Tensor mapping each sequence in the batch back to its
                            original example ID.
            - 'context_indices': Tensor indicating context type (0=full, i+1=\\setminus s_i).
            - 'labels_map': Dict mapping original example ID to its tensor of labels.
    """
    texts_to_tokenize = []
    origin_ids = []
    context_indices = []
    labels_map = {}

    for example in batch_of_examples:
        example_id = example["example_id"]
        q = example["question"]
        sentences = example["sentence_texts"]
        labels = example["labels"]  # Already numerical [0, 1]
        n_sentences = len(sentences)

        # Store labels associated with the original example ID
        # Convert list of labels to a tensor for easier handling later
        labels_map[example_id] = torch.tensor(labels, dtype=torch.long)

        # --- Prepare N+1 variations for this example ---
        # 1. Input 0: (query, full_context)
        full_context_txt = example["full_context"]  # Use original full_context
        # Use tokenizer's recommended way to encode pairs (handles special tokens)
        texts_to_tokenize.append((q, full_context_txt))
        origin_ids.append(example_id)
        context_indices.append(0)  # 0 indicates full context

        # 2. Inputs 1 to N: (query, full_context \setminus sentence_i)
        for i in range(n_sentences):
            ctx_minus_i = full_context_txt.replace(sentences[i], "")
            # Replace multiple consecutive newlines with a single newline
            ctx_minus_i = "\n".join(
                [line for line in ctx_minus_i.splitlines() if line.strip()]
            )
            ctx_minus_i = ctx_minus_i.strip()
            texts_to_tokenize.append((q, ctx_minus_i))
            origin_ids.append(example_id)
            context_indices.append(i + 1)  # i+1 indicates context \setminus s_i

    # --- Tokenize all prepared pairs ---
    # This tokenizes pairs, adds special tokens ([CLS], [SEP]), pads, truncates
    tokenized_batch = tokenizer(
        texts_to_tokenize,
        padding="longest",  # Pad sequences to the longest sequence in this batch
        truncation=True,  # Truncate sequences longer than max_length
        max_length=max_length,
        return_tensors="pt",  # Return PyTorch tensors
    )

    # --- Prepare final batch dictionary ---
    final_batch = {
        "input_ids": tokenized_batch["input_ids"],
        "attention_mask": tokenized_batch["attention_mask"],
        # Include token_type_ids only if the tokenizer provides them (common for BERT)
        **(
            {"token_type_ids": tokenized_batch["token_type_ids"]}
            if "token_type_ids" in tokenized_batch
            else {}
        ),
        # Tracking information
        "origin_ids": torch.tensor(origin_ids, dtype=torch.long),
        "context_indices": torch.tensor(context_indices, dtype=torch.long),
        # Map from origin_id to the original labels tensor (needed for loss calc)
        "labels_map": labels_map,
    }

    return final_batch


if __name__ == "__main__":
    from transformers import AutoTokenizer

    # 1. Load Sample Data from JSON File
    json_file_path = "hqa/my_train_data.json"
    with open(json_file_path, "r", encoding="utf-8") as f:
        sample_data = json.load(f)

    # 2. Initialize Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-large")

    # 3. Create Dataset instance
    dataset = SentImpSet(sample_data, tokenizer)

    # 4. Create DataLoader with custom collate_fn
    # Need to wrap collate_fn to pass tokenizer and max_length
    collate_wrapper = functools.partial(
        collate_fn_sent_imp,
        tokenizer=tokenizer,
        max_length=2048,  # Set appropriate max length for your model
    )

    # Use a batch_size reflecting the number of *original* examples
    # The actual number of sequences in the batch will be larger (sum of N+1 for each example)
    data_loader = DataLoader(
        dataset,
        batch_size=1,  # Process 2 original examples at a time
        collate_fn=collate_wrapper,
        shuffle=True,  # Usually shuffle during training
    )

    # 5. Iterate over the entire dataset to check for errors
    try:
        for batch_idx, batch in enumerate(data_loader):
            print(f"Processing batch {batch_idx + 1}...")
            # Optionally, print batch keys or other details for debugging
            print("Batch Keys:", batch.keys())
    except Exception as e:
        print(f"Error encountered during iteration: {e}")

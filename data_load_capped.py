import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase
import functools
from typing import List, Dict, Any
import json
import random # Added for sampling

from amortized_data import build_title_context_text, resolve_example_title

# Define the maximum number of sentences to process for removal per example
MAX_SENTS_FOR_REMOVAL = 42

class SentImpSet(Dataset):
    """
    PyTorch Dataset for Sentence Importance Task.

    Each item corresponds to an original example (query, full_context, sentences).
    It returns the necessary components for the collate_fn to generate
    N+1 input sequences per example (or fewer, if sampling occurs).
    """

    def __init__(self, data: List[Dict[str, Any]], tokenizer: PreTrainedTokenizerBase):
        """
        Args:
            data (List[Dict[str, Any]]): A list of dictionaries, where each dict
                                         represents an example (like the sample).
        """
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Gets the raw data needed to generate sequences later.
        """
        example = self.data[idx]
        question = example["question"]
        sentences_data = example["sentences"]

        sentence_texts = [s_data["sentence"] for s_data in sentences_data]
        # Convert labels to numerical format (0 for 'no', 1 for 'critical')
        labels = [
            1 if "yes" in s_data["label"].lower() else 0 for s_data in sentences_data
        ]

        example_id = idx # Using actual index as example_id for simplicity

        return {
            "example_id": example_id,
            "question": question,
            "title": resolve_example_title(example),
            "full_context": example["full_context"],
            "sentence_texts": sentence_texts, # List of original sentence strings
            "labels": labels,  # List of original numerical labels [0, 1]
        }


def collate_fn_sent_imp(
    batch_of_examples: List[Dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dict[str, Any]:
    """
    Custom collate_fn for Sentence Importance Task.

    Takes a list of raw examples and generates input sequences.
    If an example has N sentences:
    - Always generates 1 sequence for (query, full_context).
    - If N > MAX_SENTS_FOR_REMOVAL (e.g., 25), it samples up to MAX_SENTS_FOR_REMOVAL sentences
      for removal, prioritizing critical sentences.
    - For each selected sentence_i for removal, generates (query, full_context minus sentence_i).
    - Batches them together and includes tracking information.
    """
    texts_to_tokenize = []
    origin_ids = []         # Maps each tokenized sequence back to its original example_id
    context_indices = []    # 0 for full_context, original_sentence_idx + 1 for context \setminus sentence_original_idx
    labels_map = {}         # Maps example_id to its *full, original* tensor of labels

    for example in batch_of_examples:
        example_id = example["example_id"]
        q = example["question"]
        title = example.get("title", "")
        original_sentence_texts = example["sentence_texts"] # List of all sentence strings
        original_labels = example["labels"]                 # List of all labels for these sentences
        n_original_sentences = len(original_sentence_texts)

        # Store the full list of original labels for this example, used by the loss function
        labels_map[example_id] = torch.tensor(original_labels, dtype=torch.long)

        # --- Determine which sentences to process for removal based on sampling logic ---
        indices_of_sentences_for_removal = [] # Stores original indices of sentences to be removed

        if n_original_sentences == 0: # Handle case with no sentences
            pass # No sentences to remove
        elif n_original_sentences <= MAX_SENTS_FOR_REMOVAL:
            # If N <= cap, process all sentences for removal
            indices_of_sentences_for_removal = list(range(n_original_sentences))
        else:
            # N > cap, apply sampling logic
            critical_indices = [i for i, label in enumerate(original_labels) if label == 1]
            non_critical_indices = [i for i, label in enumerate(original_labels) if label == 0]

            if len(critical_indices) >= MAX_SENTS_FOR_REMOVAL:
                # If critical sentences alone meet or exceed the cap, sample from them
                # print(f"Info: Example {example_id} has {len(critical_indices)} critical sentences. "
                #       f"Sampling {MAX_SENTS_FOR_REMOVAL} of them due to cap.")
                indices_of_sentences_for_removal = random.sample(critical_indices, MAX_SENTS_FOR_REMOVAL)
            else:
                # Take all critical sentences
                indices_of_sentences_for_removal.extend(critical_indices)
                
                # Calculate remaining slots to fill with non-critical sentences
                remaining_slots = MAX_SENTS_FOR_REMOVAL - len(indices_of_sentences_for_removal)
                
                if remaining_slots > 0 and non_critical_indices:
                    if len(non_critical_indices) <= remaining_slots:
                        # Take all available non-critical if they fit
                        indices_of_sentences_for_removal.extend(non_critical_indices)
                    else:
                        # Sample from non-critical to fill remaining slots
                        indices_of_sentences_for_removal.extend(random.sample(non_critical_indices, remaining_slots))
            
            # Sort for deterministic behavior if seed is set, though order of removal doesn't strictly affect delta calculation itself
            indices_of_sentences_for_removal = sorted(list(set(indices_of_sentences_for_removal)))


        # --- Prepare sequences for tokenization ---
        
        # 1. Input 0: (query, full_context) - Always included
        full_context_txt = example["full_context"]
        texts_to_tokenize.append(
            (q, build_title_context_text(title, full_context_txt, tokenizer=tokenizer)[0])
        )
        origin_ids.append(example_id)
        context_indices.append(0)  # 0 indicates full context

        # 2. Inputs for (query, full_context \setminus sentence_i)
        #    Loop through the selected original indices
        for original_idx in indices_of_sentences_for_removal:
            sentence_to_remove = original_sentence_texts[original_idx]
            
            # Create context by removing the specific sentence.
            # The original method was: full_context_txt.replace(sentence_to_remove, "")
            # This might be problematic if a sentence is a substring of another or appears multiple times.
            # However, to maintain minimal changes, we'll stick to a similar approach.
            # Using replace with count=1 is slightly safer if sentence strings might repeat.
            # If full_context is simply "\n".join(original_sentence_texts), a more robust way would be to rejoin.
            # Assuming the original replace logic was deemed sufficient for the dataset.
            ctx_minus_i = full_context_txt.replace(sentence_to_remove, "")
            
            # Clean up multiple newlines that might result from removal
            ctx_minus_i = "\n".join([line for line in ctx_minus_i.splitlines() if line.strip()])
            ctx_minus_i = ctx_minus_i.strip()
            
            texts_to_tokenize.append(
                (q, build_title_context_text(title, ctx_minus_i, tokenizer=tokenizer)[0])
            )
            origin_ids.append(example_id)
            # IMPORTANT: context_indices must refer to the *original index* of the removed sentence
            context_indices.append(original_idx + 1)

    # --- Tokenize all prepared text pairs ---
    if not texts_to_tokenize: # Should only happen if batch_of_examples is empty
        return { # Return empty tensors or handle as an error
            "input_ids": torch.empty(0, dtype=torch.long),
            "attention_mask": torch.empty(0, dtype=torch.long),
            "origin_ids": torch.empty(0, dtype=torch.long),
            "context_indices": torch.empty(0, dtype=torch.long),
            "labels_map": {},
        }

    tokenized_batch = tokenizer(
        texts_to_tokenize,
        padding="longest",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    # --- Prepare final batch dictionary ---
    final_batch = {
        "input_ids": tokenized_batch["input_ids"],
        "attention_mask": tokenized_batch["attention_mask"],
        **(
            {"token_type_ids": tokenized_batch["token_type_ids"]}
            if "token_type_ids" in tokenized_batch
            else {}
        ),
        "origin_ids": torch.tensor(origin_ids, dtype=torch.long),
        "context_indices": torch.tensor(context_indices, dtype=torch.long),
        "labels_map": labels_map,
    }

    return final_batch


if __name__ == "__main__":
    from transformers import AutoTokenizer

    # --- Mock Data for Testing ---
    sample_data_json = [
        {
            "question": "Q1",
            "full_context": "Sentence A is here.\nSentence B is critical.\nSentence C is also here.",
            "sentences": [
                {"sentence": "Sentence A is here.", "label": "no"},
                {"sentence": "Sentence B is critical.", "label": "yes"},
                {"sentence": "Sentence C is also here.", "label": "no"},
            ],
        },
        {
            "question": "Q2",
            "full_context": "\n".join([f"S{i} non-critical." for i in range(30)] + ["S_crit is vital."]),
            "sentences": 
                [{"sentence": f"S{i} non-critical.", "label": "no"} for i in range(30)] +
                [{"sentence": "S_crit is vital.", "label": "yes"}]
            ,
        },
         {
            "question": "Q3",
            "full_context": "\n".join([f"Crit{i} important!" for i in range(MAX_SENTS_FOR_REMOVAL + 5)]), # e.g., 30 critical
            "sentences": [{"sentence": f"Crit{i} important!", "label": "yes"} for i in range(MAX_SENTS_FOR_REMOVAL + 5)],
        },
        {
            "question": "Q4", # Example with 0 sentences
            "full_context": "This context has no listed sentences.",
            "sentences": [],
        }
    ]
    # To use your actual data:
    # json_file_path = "hqa/my_train_data.json"
    # with open(json_file_path, "r", encoding="utf-8") as f:
    #     sample_data_json = json.load(f)


    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased") # Using a common tokenizer for example
    dataset = SentImpSet(sample_data_json, tokenizer)

    collate_wrapper = functools.partial(
        collate_fn_sent_imp,
        tokenizer=tokenizer,
        max_length=512,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=2, # Process 2 original examples at a time
        collate_fn=collate_wrapper,
        shuffle=False, # Keep order for predictable testing
    )
    
    print(f"MAX_SENTS_FOR_REMOVAL set to: {MAX_SENTS_FOR_REMOVAL}\n")

    for batch_idx, batch in enumerate(data_loader):
        print(f"--- Processing Batch {batch_idx + 1} ---")
        print(f"  Batch Keys: {batch.keys()}")
        print(f"  Input IDs Shape: {batch['input_ids'].shape}") # (Total sequences in batch, seq_len)
        print(f"  Origin IDs: {batch['origin_ids']}")
        print(f"  Context Indices: {batch['context_indices']}")
        
        for ex_id_in_batch in torch.unique(batch['origin_ids']).tolist():
            original_example = dataset.data[ex_id_in_batch] # Accessing raw data via index
            num_original_sents = len(original_example['sentences'])
            
            mask_for_ex = batch['origin_ids'] == ex_id_in_batch
            num_seqs_for_ex = mask_for_ex.sum().item()
            
            print(f"  Example ID in Batch: {ex_id_in_batch}")
            print(f"    Original num sentences: {num_original_sents}")
            print(f"    Sequences generated for this example: {num_seqs_for_ex} (expected 1 + N_selected_for_removal)")
            print(f"    Labels from labels_map: {batch['labels_map'][ex_id_in_batch]}")
            
            # Verify context indices for this example
            ctx_indices_for_ex = batch['context_indices'][mask_for_ex]
            print(f"    Context Indices for this example: {ctx_indices_for_ex.tolist()}")
            
            # Check number of removal sequences
            num_removal_seqs = (ctx_indices_for_ex != 0).sum().item()
            if num_original_sents > MAX_SENTS_FOR_REMOVAL:
                # Check if cap is applied, considering critical sentence priority
                num_crit_original = sum(1 for s in original_example['sentences'] if "yes" in s['label'].lower())
                if num_crit_original >= MAX_SENTS_FOR_REMOVAL:
                     assert num_removal_seqs == MAX_SENTS_FOR_REMOVAL, f"Ex {ex_id_in_batch}: Expected {MAX_SENTS_FOR_REMOVAL} removal seqs, got {num_removal_seqs} (many criticals)"
                else:
                     expected_removals = min(num_original_sents, MAX_SENTS_FOR_REMOVAL)
                     assert num_removal_seqs == expected_removals, f"Ex {ex_id_in_batch}: Expected {expected_removals} removal seqs, got {num_removal_seqs}"

            elif num_original_sents > 0 : # N <= cap, but N > 0
                 assert num_removal_seqs == num_original_sents, f"Ex {ex_id_in_batch}: Expected {num_original_sents} removal seqs, got {num_removal_seqs}"
            else: # N == 0
                 assert num_removal_seqs == 0, f"Ex {ex_id_in_batch}: Expected 0 removal seqs for N=0, got {num_removal_seqs}"
        print("-" * 20)
    print("\nCollate function test finished.")

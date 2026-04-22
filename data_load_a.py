import spacy  # Import SpaCy for sentence segmentation
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase
import functools
from typing import List, Dict, Any
import random

from amortized_data import build_title_context_text, resolve_example_title

SEED_NUM = 42  # Set a fixed seed for reproducibility
random.seed(SEED_NUM)
rng = random.Random(SEED_NUM)

# Load SpaCy model for sentence segmentation
nlp = spacy.load("en_core_web_md",exclude=['tagger', 'parser', 'ner', 'lemmatizer', 'tok2vec'])
nlp.enable_pipe("senter")

# Define the maximum number of sentences to process for removal per example
MAX_SENTS_FOR_REMOVAL = 54

# Augmentation parameters - MUCH more conservative
DROP_EXTRA_CRITICAL_PROB = 0.05  # chance to drop extra non-critical when dropping critical
DROP_EXTRA_NONCRIT_PROB = 0.05   # chance to drop extra non-critical when dropping non-critical  
PUNCTUATION_INSERTION_PROB = 0.05  # chance to insert punctuation between sentences
START_END_INSERTION_PROB = 0.05   # chance to add start/end words
OVERALL_AUGMENTATION_PROB = 0.2   # Only apply augmentation to 30% of examples

# Predefined sets for augmentation (optimized lookup)
HARMLESS_PUNCTUATIONS = frozenset([',', ';', '/', '~', '•', '|', '→', '→', '※', '◦', '‣'])
START_PHRASES = frozenset([
    "Context begins:", "Reference material:", "Background info:", "Source data:",
    "Content preview:", "Material extract:", "Text excerpt:", "Data source:",
])
END_PHRASES = frozenset([
    "End of context.", "Source complete.", "Reference ends.", "Data concludes.",
    "Content finished.", "Material ends.", "Text complete.", "Information ends.",
])

class SentImpSet(Dataset):
    """
    PyTorch Dataset for Sentence Importance Task with Data Augmentation.

    Each item corresponds to an original example (query, full_context, sentences).
    It returns the necessary components for the collate_fn to generate
    N+1 input sequences per example (or fewer, if sampling occurs).
    """

    def __init__(self, data: List[Dict[str, Any]], tokenizer: PreTrainedTokenizerBase, label_tag: str = "label"):
        """
        Args:
            data (List[Dict[str, Any]]): A list of dictionaries, where each dict
                                         represents an example (like the sample).
        """
        self.data = data
        self.tokenizer = tokenizer
        self.label_tag = label_tag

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
            1 if "yes" in s_data[self.label_tag].lower() else 0 for s_data in sentences_data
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


def apply_sentence_level_augmentation(context_text: str, removed_indices: set, 
                                    original_sentence_texts: List[str], 
                                    original_labels: List[int]) -> str:
    """
    Apply sentence-level data augmentation to context after sentence removal.
    This includes the well-accepted extra sentence dropping from literature.
    
    Args:
        context_text: The context after sentence removal
        removed_indices: Set of indices that were already removed
        original_sentence_texts: Original sentence texts
        original_labels: Original labels for sentences
    
    Returns:
        Augmented context text
    """
    # Step 1: Additional sentence dropping (only for examples with >= 7 sentences)
    if len(original_sentence_texts) >= 5:
        additional_removals = set()
        
        for removed_idx in removed_indices:
            if removed_idx < len(original_labels):
                is_critical = original_labels[removed_idx] == 1
                
                if is_critical:
                    # When dropping critical, small chance to drop 1-2 random non-critical
                    if rng.random() < DROP_EXTRA_CRITICAL_PROB:
                        available_noncrit = [i for i in range(len(original_labels)) 
                                           if original_labels[i] == 0 and i not in removed_indices and i not in additional_removals]
                        if available_noncrit:
                            to_remove = rng.sample(available_noncrit, min(1, len(available_noncrit)))
                            additional_removals.update(to_remove)
                else:
                    # When dropping non-critical, small chance to drop 1 random non-critical
                    if rng.random() < DROP_EXTRA_NONCRIT_PROB:
                        available_noncrit = [i for i in range(len(original_labels)) 
                                           if original_labels[i] == 0 and i not in removed_indices and i not in additional_removals]
                        if available_noncrit:
                            to_remove = rng.choice(available_noncrit)
                            additional_removals.add(to_remove)
        
        # Apply additional removals
        if additional_removals:
            for idx in additional_removals:
                if idx < len(original_sentence_texts):
                    sentence_to_remove = original_sentence_texts[idx]
                    context_text = context_text.replace(sentence_to_remove, "", 1)
            
            # Clean up multiple newlines after additional removals
            context_text = "\n".join([line for line in context_text.splitlines() if line.strip()])
            context_text = context_text.strip()
    
    if not context_text:  # If context becomes empty, return as is
        return context_text
    
    # Step 2: Re-tokenize sentences using SpaCy for better decomposition
    doc = nlp(context_text)
    sentences = [sent.text.strip() for sent in doc.sents]
    
    if len(sentences) <= 1:
        # Skip punctuation insertion if too few sentences
        augmented_context = context_text
    else:
        # Step 3: Light punctuation insertion between sentences
        if rng.random() < PUNCTUATION_INSERTION_PROB:
            # Choose random positions to insert punctuation (between sentences)
            num_insertions = rng.randint(1, min(3, len(sentences) - 1))  # Max 2 insertions
            insertion_positions = rng.sample(range(len(sentences) - 1), num_insertions)
            
            # Insert punctuation at chosen positions
            for pos in sorted(insertion_positions, reverse=True):
                punct = rng.choice(list(HARMLESS_PUNCTUATIONS))
                # Insert punctuation between sentences[pos] and sentences[pos+1]
                if pos + 1 < len(sentences):
                    sentences[pos] += f" {punct}"
        
        augmented_context = " ".join(sentences)
    
    # Step 4: Add start/end phrases (very occasionally)
    if rng.random() < START_END_INSERTION_PROB:
        start_phrase = rng.choice(list(START_PHRASES))
        augmented_context = f"{start_phrase} {augmented_context}"
    
    if rng.random() < START_END_INSERTION_PROB:
        end_phrase = rng.choice(list(END_PHRASES))
        augmented_context = f"{augmented_context} {end_phrase}"
    
    return augmented_context


def collate_fn_sent_imp(
    batch_of_examples: List[Dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dict[str, Any]:
    """
    Custom collate_fn for Sentence Importance Task with Data Augmentation.

    Takes a list of raw examples and generates input sequences.
    If an example has N sentences:
    - Always generates 1 sequence for (query, full_context).
    - If N > MAX_SENTS_FOR_REMOVAL (e.g., 25), it samples up to MAX_SENTS_FOR_REMOVAL sentences
      for removal, prioritizing critical sentences.
    - For each selected sentence_i for removal, generates (query, full_context minus sentence_i).
    - Applies data augmentation to prevent position memorization.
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

        if n_original_sentences == 0:
            pass
        elif n_original_sentences <= MAX_SENTS_FOR_REMOVAL:
            # Take all sentences and shuffle them
            indices_of_sentences_for_removal = list(range(n_original_sentences))
            rng.shuffle(indices_of_sentences_for_removal)  # Add shuffling here
        else:
            # N > cap, apply sampling logic
            critical_indices = [i for i, label in enumerate(original_labels) if label == 1]
            non_critical_indices = [i for i, label in enumerate(original_labels) if label == 0]

            if len(critical_indices) >= MAX_SENTS_FOR_REMOVAL:
                # If critical sentences alone meet or exceed the cap, sample from them
                indices_of_sentences_for_removal = rng.sample(critical_indices, MAX_SENTS_FOR_REMOVAL)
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
                        indices_of_sentences_for_removal.extend(rng.sample(non_critical_indices, remaining_slots))
            
            # Remove the final sorting to allow random order
            # OLD: indices_of_sentences_for_removal = sorted(list(set(indices_of_sentences_for_removal)))
            # NEW: Just remove duplicates and shuffle
            indices_of_sentences_for_removal = list(set(indices_of_sentences_for_removal))
            rng.shuffle(indices_of_sentences_for_removal)  # Add shuffling here

        # --- Prepare sequences for tokenization ---
        
        # 1. Input 0: (query, full_context) - Always included, NO augmentation for baseline
        full_context_txt = example["full_context"]
        
        texts_to_tokenize.append(
            (q, build_title_context_text(title, full_context_txt, tokenizer=tokenizer)[0])
        )
        origin_ids.append(example_id)
        context_indices.append(0)  # 0 indicates full context

        # 2. Inputs for (query, full_context \setminus sentence_i) with augmentation
        #    Loop through the selected original indices
        for original_idx in indices_of_sentences_for_removal:
            sentence_to_remove = original_sentence_texts[original_idx]
            
            # Create context by removing the specific sentence.
            ctx_minus_i = full_context_txt.replace(sentence_to_remove, "")
            
            # Clean up multiple newlines that might result from removal
            ctx_minus_i = "\n".join([line for line in ctx_minus_i.splitlines() if line.strip()])
            ctx_minus_i = ctx_minus_i.strip()
            
            # Apply augmentation including extra sentence dropping from paper
            if rng.random() < OVERALL_AUGMENTATION_PROB:
                augmented_ctx_minus_i = apply_sentence_level_augmentation(
                    ctx_minus_i, {original_idx}, original_sentence_texts, original_labels
                )
            else:
                augmented_ctx_minus_i = ctx_minus_i
            
            texts_to_tokenize.append(
                (q, build_title_context_text(title, augmented_ctx_minus_i, tokenizer=tokenizer)[0])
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

    # Set seed for reproducible testing
    random.seed(42)
    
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
    
    print(f"MAX_SENTS_FOR_REMOVAL set to: {MAX_SENTS_FOR_REMOVAL}")
    print(f"Augmentation probabilities:")
    print(f"  - Extra drop when removing critical: {DROP_EXTRA_CRITICAL_PROB}")
    print(f"  - Extra drop when removing non-critical: {DROP_EXTRA_NONCRIT_PROB}")
    print(f"  - Punctuation insertion: {PUNCTUATION_INSERTION_PROB}")
    print(f"  - Start/end phrase insertion: {START_END_INSERTION_PROB}\n")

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
            
            # Show sample of augmented contexts
            example_input_ids = batch['input_ids'][mask_for_ex]
            print(f"    Sample augmented contexts:")
            for i, input_ids in enumerate(example_input_ids[:2]):  # Show first 2
                decoded = tokenizer.decode(input_ids, skip_special_tokens=True)
                ctx_idx = ctx_indices_for_ex[i].item()
                print(f"      Context {ctx_idx}: {decoded[:100]}...")
            
        print("-" * 20)
    print("\nAugmented collate function test finished.")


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

    # Set seed for reproducible testing
    random.seed(42)
    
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
    
    print(f"MAX_SENTS_FOR_REMOVAL set to: {MAX_SENTS_FOR_REMOVAL}")
    print(f"Augmentation probabilities:")
    print(f"  - Extra drop when removing critical: {DROP_EXTRA_CRITICAL_PROB}")
    print(f"  - Extra drop when removing non-critical: {DROP_EXTRA_NONCRIT_PROB}")
    print(f"  - Punctuation insertion: {PUNCTUATION_INSERTION_PROB}")
    print(f"  - Start/end phrase insertion: {START_END_INSERTION_PROB}\n")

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
            
            # Show sample of augmented contexts
            example_input_ids = batch['input_ids'][mask_for_ex]
            print(f"    Sample augmented contexts:")
            for i, input_ids in enumerate(example_input_ids[:2]):  # Show first 2
                decoded = tokenizer.decode(input_ids, skip_special_tokens=True)
                ctx_idx = ctx_indices_for_ex[i].item()
                print(f"      Context {ctx_idx}: {decoded[:100]}...")
            
        print("-" * 20)
    print("\nAugmented collate function test finished.")

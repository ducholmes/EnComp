import json
import os
import argparse
from flash_api import ask_flash
from open_ai import ask_open
import time
import spacy
from rapidfuzz import fuzz
from concurrent.futures import ThreadPoolExecutor, as_completed

NUM_THREADS = 24
FUZZY_THRESHOLD = 80

# Load spaCy model
nlp = spacy.load("en_core_web_lg",exclude=['tagger', 'parser', 'ner', 'lemmatizer', 'tok2vec'])
nlp.enable_pipe("senter")
SOFT_FLAG = None


def load_data(filepath, subset_path=None):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    try:
        # Load the full dataset
        with open(filepath, "r", encoding="utf-8") as f:
            full_data = json.load(f)

        # If no subset path provided, return full data
        if subset_path is None:
            print(f"Successfully loaded {len(full_data)} records (full dataset)")
            return full_data
        
        # If subset path provided, filter data
        if not os.path.exists(subset_path):
            raise FileNotFoundError(f"Subset file not found: {subset_path}")
            
        with open(subset_path, "r") as f:
            subset_ids = set(line.strip() for line in f if line.strip())

        subset_data = [
            record for record in full_data if record.get("_id") in subset_ids
        ]

        print(
            f"Successfully loaded {len(subset_data)} from {len(full_data)} total records"
        )
        return subset_data
    except Exception as e:
        print(f"Error loading or filtering data: {e}")
        raise


def reconstruct_and_segment_document(title, original_sentences):
    """
    Reconstruct full document from original sentences and re-segment with spaCy
    """
    # Merge original sentences back to full document
    full_document = " ".join(original_sentences)
    
    # Use spaCy to re-segment into proper sentences
    doc = nlp(full_document)
    new_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    
    return full_document, new_sentences


def map_labels_with_fuzzy_matching(original_sentences, new_sentences, supp_lookup, title):
    """
    Map original sentence labels to new spaCy sentences using fuzzy matching
    """
    sentence_labels = []
    
    for new_sent in new_sentences:
        label = "no"  # default
        
        # Check fuzzy match with each original sentence
        for orig_idx, orig_sent in enumerate(original_sentences):
            similarity = fuzz.partial_ratio(orig_sent.strip(), new_sent)
            
            # Check if original sentence is within (smaller than) the new sentence
            if similarity >= FUZZY_THRESHOLD:
                # If this original sentence was supporting, mark as yes
                if (title, orig_idx) in supp_lookup:
                    label = "yes"
                    break  # Found a supporting match, no need to check further
        
        sentence_labels.append(label)
    
    return sentence_labels


def generate_soft_labels(question, full_context, sentences):
    """
    Generate soft labels using Flash API for each sentence
    """
    soft_labels = []
    
    for sentence in sentences:
        prompt = (
            f"QUERY: `{question.strip()}`\n"
            "Don't answer this question yourself.\n"
            f"Full context:```\n{full_context}\n```\n"
            f"Instruction: Is this sentence `{sentence}` from context supporting to find the answer for the QUERY? i.e. Is this piece (even partial) critical/a hint/a cue to find the answer?\n"
            'Consider and answer "yes" or "no" at first, explain just shortly if needed.'
        )
        if SOFT_FLAG:
            soft_label = ask_open(prompt)
        else:
            soft_label = ask_flash(prompt)
        soft_labels.append(soft_label)
    
    return soft_labels


def process_single_document(title, original_sentences, question, supp_lookup):
    """
    Process a single document: reconstruct, re-segment, map labels, get soft labels
    """
    try:
        # Reconstruct and re-segment document
        full_context, new_sentences = reconstruct_and_segment_document(title, original_sentences)
        
        # Map labels using fuzzy matching
        labels = map_labels_with_fuzzy_matching(original_sentences, new_sentences, supp_lookup, title)
        
        # Generate soft labels
        soft_labels = generate_soft_labels(question, full_context, new_sentences)
        
        # Create sentences list with labels
        sentences_with_labels = []
        for sent, label, soft in zip(new_sentences, labels, soft_labels):
            sentences_with_labels.append({
                "sentence": sent,
                "label": label,
                "soft": soft
            })
        
        return {
            "question": question.strip(),
            "full_context": full_context.strip(),
            "sentences": sentences_with_labels
        }
        
    except Exception as e:
        print(f"Error processing document '{title}': {e}")
        return None


def proc_a_record(record):
    """
    Process a single HotpotQA record to generate N tuples (one per document)
    """
    ft_samples = []
    
    if not all(k in record for k in ["question", "context", "supporting_facts"]):
        return []

    question = record["question"]
    ctx_list = record["context"]
    supp_facts = record["supporting_facts"]

    try:
        supp_lookup = set((title, int(idx)) for title, idx in supp_facts)
    except (ValueError, TypeError):
        return []

    # Process each document independently
    for doc_item in ctx_list:
        if not (
            isinstance(doc_item, list)
            and len(doc_item) == 2
            and isinstance(doc_item[0], str)
            and isinstance(doc_item[1], list)
        ):
            continue

        title, original_sentences = doc_item
        
        # Validate sentences
        clean_sentences = []
        for sentence_text in original_sentences:
            if not isinstance(sentence_text, str):
                continue
            clean_sentences.append(sentence_text.strip())
        
        if not clean_sentences:
            continue
            
        # Process this document
        result = process_single_document(title, clean_sentences, question, supp_lookup)
        if result:
            ft_samples.append(result)

    return ft_samples


def make_ft_data(inp_records):
    ft_samples = []
    skipped = 0
    tot_num_rec = len(inp_records)

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = [executor.submit(proc_a_record, record) for record in inp_records]
        for future in as_completed(futures):
            try:
                result = future.result()
                ft_samples.extend(result)
            except Exception as e:
                skipped += 1
                print(f"Skipped record due to exception: {e}")

    print(f"\nFinished processing {tot_num_rec} input records.")
    print(f"Created {len(ft_samples)} document tuples.")
    if skipped > 0:
        print(f"Skipped {skipped} records due to exceptions.")
    return ft_samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process HotpotQA data for fine-tuning with spaCy re-segmentation."
    )
    parser.add_argument(
        "inp_path",
        type=str,
        help="Path to the raw HotpotQA JSON file.",
    )
    parser.add_argument(
        "out_path",
        type=str,
        help="Path to save the processed fine-tuning data.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Path to the subset.txt (optional, if not provided, processes full dataset)",
    )
    parser.add_argument(
        "--cut",
        type=str,
        default="0:10",
        help="Slice range in (e.g., '0:10', '5:', ':20')",
    )
    parser.add_argument("--mode", type=str, default="open")

    args = parser.parse_args()
    SOFT_FLAG = args.mode == "open"
    NUM_THREADS = 24 if args.mode == "open" else 12
    
    try:
        print("Loading spaCy model...")
        # Model is already loaded at module level
        
        hotpot_data = load_data(args.inp_path, args.subset)
        if ":" in args.cut:
            parts = args.cut.split(":")
            start = int(parts[0]) if parts[0] else None
            end = int(parts[1]) if parts[1] else None
            hqa_data_cut = hotpot_data[start:end]
        else:
            hqa_data_cut = hotpot_data

        start_time = time.time()
        ft_data = make_ft_data(hqa_data_cut)
        total_time = time.time() - start_time
        time_per_rec = total_time / len(hqa_data_cut)

        print(f"Time per record: {time_per_rec:.2f} s")

        with open(args.out_path, "w", encoding="utf-8") as f:
            json.dump(ft_data, f, indent=2)
        print(f"Successfully saved {len(ft_data)} document tuples to {args.out_path}")

    except FileNotFoundError as e:
        print(f"Error: {e}")

    except Exception as e:
        print(f"An unexpected error occurred during processing: {e}")
        import traceback
        traceback.print_exc()
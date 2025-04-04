import json
import os
import argparse
from flash_api import ask_flash
import time

MIN_SENTENCES = 4
NUM_THREADS = 12


def load_data(filepath, subset_path):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    if not os.path.exists(subset_path):
        raise FileNotFoundError(f"Subset file not found: {subset_path}")

    try:
        with open(subset_path, "r") as f:
            subset_ids = set(line.strip() for line in f if line.strip())

        # Load the full dataset
        with open(filepath, "r", encoding="utf-8") as f:
            full_data = json.load(f)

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


def gen_1ft_pair(title, sentences, ctx_str, query, supp_lookup):
    pairs = []
    for s_idx, sentence in enumerate(sentences):
        label = "yes" if (title, s_idx) in supp_lookup else "no"
        prompt = (
            f"Question: `{query.strip()}`\n"
            "Don't answer this question yourself.\n"
            f"Full context:```\n{ctx_str}\n```\n"
            f"Sentence: `{sentence}`\n"
            "Instruction: Is this sentence from context supporting in answering the question? i.e. Is this piece (partially) critical to find the answer?\n"
            'Answer simply "yes" or "no"\n'
        )
        soft = ask_flash(prompt)
        pairs.append({"prompt": prompt, "label": label, "soft": soft})
    return pairs


from concurrent.futures import ThreadPoolExecutor, as_completed


def proc_a_record(record):
    ft_samples = []
    if not all(k in record for k in ["question", "context", "supporting_facts"]):
        return []

    query = record["question"]
    ctx_list = record["context"]
    supp_facts = record["supporting_facts"]

    try:
        supp_lookup = set((title, int(idx)) for title, idx in supp_facts)
    except (ValueError, TypeError):
        return []

    large_docs = []
    small_docs = []

    for doc_item in ctx_list:
        if not (
            isinstance(doc_item, list)
            and len(doc_item) == 2
            and isinstance(doc_item[0], str)
            and isinstance(doc_item[1], list)
        ):
            return []

        title, doc_sens = doc_item
        clean_sens = []
        for s_idx, sentence_text in enumerate(doc_sens):
            if not isinstance(sentence_text, str):
                return []
            clean_sens.append(sentence_text.strip())

        if len(clean_sens) >= MIN_SENTENCES:
            large_docs.append((title, clean_sens))
        elif len(clean_sens) > 0:
            small_docs.append((title, clean_sens))

    for title, doc_sens in large_docs:
        ctx_str = " ".join(doc_sens)
        ft_samples.extend(gen_1ft_pair(title, doc_sens, ctx_str, query, supp_lookup))

    if small_docs:
        sm_doc_paras = []
        for title, doc_sens in small_docs:
            inner_doc_para = " ".join(doc_sens)
            sm_doc_paras.append(inner_doc_para)
        merge_sm_doc_ctx = "\n\n".join(sm_doc_paras).strip()

        for title, doc_sens in small_docs:
            ft_samples.extend(
                gen_1ft_pair(title, doc_sens, merge_sm_doc_ctx, query, supp_lookup)
            )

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

    print(f"\nFinished processing {tot_num_rec} input records.")
    print(f"Created {len(ft_samples)} examples.")
    if skipped > 0:
        print(f"Skipped {skipped} records due to exceptions.")
    return ft_samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process HotpotQA data for fine-tuning."
    )
    parser.add_argument(
        "inp_path",
        type=str,
        help="Path to the raw HotpotQA JSON file.",
    )
    parser.add_argument(
        "subset",
        type=str,
        help="Path to the subset.txt",
    )
    parser.add_argument(
        "out_path",
        type=str,
        help="Path to save the processed fine-tuning data.",
    )
    parser.add_argument(
        "--cut",
        type=str,
        default="0:16",
        help="Slice range in (e.g., '0:10', '5:', ':20')",
    )

    args = parser.parse_args()
    try:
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
        print(f"Successfully saved {len(ft_data)} examples to {args.out_path}")

    except FileNotFoundError:
        print(f"Error: Input file '{args.inp_path}' not found.")

    except Exception as e:
        print(f"An unexpected error occurred during processing: {e}")
        import traceback

        traceback.print_exc()  # Print detailed traceback for debugging

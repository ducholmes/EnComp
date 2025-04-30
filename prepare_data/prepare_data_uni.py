import json
import os
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

MIN_SENTENCES = 4
NUM_THREADS = 24


def load_data(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Successfully loaded {len(data)} records")
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        raise


def gen_1ft_pair(title, sentences, ctx_str, query, supp_lookup):
    pairs = []
    for s_idx, sentence in enumerate(sentences):
        label = "yes" if (title, s_idx) in supp_lookup else "no"
        prompt = (
            f"Question: `{query.strip()}`\n"
            f"Full context:```\n{ctx_str}\n```\n"
            f"Sentence: `{sentence}`\n"
            "Instruction: Is this sentence from context supporting in answering the question? i.e. Is this piece (partially) critical to find the answer?\n"
            'Answer simply "yes" or "no"\n'
        )
        pairs.append({"sentence": sentence, "prompt": prompt, "label": label})
    return pairs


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
        for sentence_text in doc_sens:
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


def group_samples(ft_samples):
    grouped_data = defaultdict(
        lambda: {"question": "", "full_context": "", "sentences": []}
    )

    for item in ft_samples:
        prompt = item["prompt"]
        label = item["label"]
        sentence = item["sentence"]

        question_start = prompt.find("Question: `") + len("Question: `")
        question_end = prompt.find("`", question_start)
        question = prompt[question_start:question_end]

        context_start = prompt.find("Full context:```\n") + len("Full context:```\n")
        context_end = prompt.find("\n```", context_start)
        full_context = prompt[context_start:context_end]

        key = f"{question}|{full_context}"

        if not grouped_data[key]["question"]:
            grouped_data[key]["question"] = question
            grouped_data[key]["full_context"] = full_context

        grouped_data[key]["sentences"].append({"sentence": sentence, "label": label})

    return list(grouped_data.values())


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
    print(f"Generated {len(ft_samples)} samples.")
    if skipped > 0:
        print(f"Skipped {skipped} records due to exceptions.")

    grouped_data = group_samples(ft_samples)
    print(f"Grouped into {len(grouped_data)} records.")
    return grouped_data


def main():
    parser = argparse.ArgumentParser(
        description="Process HotpotQA data for fine-tuning and group results."
    )
    parser.add_argument(
        "inp_path", type=str, help="Path to the raw HotpotQA JSON file."
    )
    parser.add_argument(
        "out_path", type=str, help="Path to save the processed grouped data."
    )

    args = parser.parse_args()
    try:
        hotpot_data = load_data(args.inp_path)
        start_time = time.time()
        grouped_data = make_ft_data(hotpot_data)
        total_time = time.time() - start_time
        time_per_rec = total_time / len(hotpot_data) if hotpot_data else 0

        print(f"Time per record: {time_per_rec:.2f} s")

        with open(args.out_path, "w", encoding="utf-8") as f:
            json.dump(grouped_data, f, indent=2, ensure_ascii=False)
        print(
            f"Successfully saved {len(grouped_data)} grouped records to {args.out_path}"
        )

    except FileNotFoundError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during processing: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()

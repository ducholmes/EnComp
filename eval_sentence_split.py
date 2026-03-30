"""
Evaluate spaCy sentence splitting accuracy using wtpsplit (SaT) as silver labels.

Usage:
    python eval_sentence_split.py -i retrieved/contriever-msmarco_HotpotQA/dev_500_recomp.json
    python eval_sentence_split.py -i retrieved/contriever-msmarco_NQ/dev_500.json -k 10
"""

import json
import argparse
import spacy
import torch
import numpy as np
from tqdm import tqdm
from wtpsplit import SaT


def load_texts(input_path: str, k: int) -> list[str]:
    """Load all context texts from a dataset JSON file (JSONL format)."""
    texts = []
    with open(input_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            for ctx in item["ctxs"][:k]:
                text = ctx["text"].strip()
                if text:
                    texts.append(text)
    return texts


def split_spacy(texts: list[str], nlp) -> list[list[str]]:
    """Sentence-split every text using spaCy (batched via pipe)."""
    results = []
    for doc in nlp.pipe(texts, batch_size=256):
        results.append([sent.text for sent in doc.sents])
    return results


def split_wtpsplit(texts: list[str], sat_model) -> list[list[str]]:
    """Sentence-split every text using wtpsplit SaT model."""
    # wtpsplit .split() accepts a list of strings and returns list of list of str
    all_splits = sat_model.split(texts, batch_size=256)
    # Each element is a list of sentence strings
    return [list(sents) for sents in all_splits]


def sentence_boundaries(sentences: list[str], original_text: str) -> set[int]:
    """
    Return the set of character offsets where a sentence boundary occurs.
    A boundary is defined as the character position right after a sentence ends
    (i.e. the start position of the next sentence in the original text).
    """
    boundaries = set()
    offset = 0
    for i, sent in enumerate(sentences):
        # Find where this sentence actually starts in the original text
        idx = original_text.find(sent, offset)
        if idx == -1:
            # Fallback: advance by len (shouldn't normally happen)
            idx = offset
        if i > 0:
            boundaries.add(idx)
        offset = idx + len(sent)
    return boundaries


def evaluate(spacy_splits: list[list[str]], wtp_splits: list[list[str]], texts: list[str]):
    """
    Compare spaCy splits against wtpsplit (silver oracle) splits.

    Metrics reported:
      - Boundary Precision: fraction of spaCy boundaries that match a wtpsplit boundary
      - Boundary Recall: fraction of wtpsplit boundaries recovered by spaCy
      - Boundary F1: harmonic mean of precision and recall
      - Exact Match: fraction of texts where spaCy and wtpsplit produce
        identical sentence boundary sets
      - Mean |#sents_spacy - #sents_wtp|: average absolute difference in
        number of sentences per text (lower is better)
    """
    total_tp = 0
    total_spacy_boundaries = 0
    total_wtp_boundaries = 0
    exact_matches = 0
    abs_diff_sents = []

    for text, sp_sents, wt_sents in zip(texts, spacy_splits, wtp_splits):
        sp_bounds = sentence_boundaries(sp_sents, text)
        wt_bounds = sentence_boundaries(wt_sents, text)

        tp = len(sp_bounds & wt_bounds)
        total_tp += tp
        total_spacy_boundaries += len(sp_bounds)
        total_wtp_boundaries += len(wt_bounds)

        if sp_bounds == wt_bounds:
            exact_matches += 1

        abs_diff_sents.append(abs(len(sp_sents) - len(wt_sents)))

    n = len(texts)
    precision = total_tp / total_spacy_boundaries if total_spacy_boundaries else 0.0
    recall = total_tp / total_wtp_boundaries if total_wtp_boundaries else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    em = exact_matches / n if n else 0.0
    mean_diff = np.mean(abs_diff_sents) if abs_diff_sents else 0.0

    return {
        "num_texts": n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": em,
        "mean_abs_sent_diff": mean_diff,
        "total_spacy_boundaries": total_spacy_boundaries,
        "total_wtp_boundaries": total_wtp_boundaries,
        "total_true_positives": total_tp,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate spaCy sentence splitting accuracy using wtpsplit SaT as silver oracle."
    )
    parser.add_argument("--input", "-i", required=True, help="Input dataset JSON (JSONL) file")
    parser.add_argument("--k", "-k", type=int, default=5, help="Top-k contexts per question to use (default: 5)")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1.  Load texts
    # ------------------------------------------------------------------
    print(f"Loading texts from {args.input} (top-{args.k} contexts per question)...")
    texts = load_texts(args.input, args.k)
    print(f"Loaded {len(texts)} text passages.")

    # ------------------------------------------------------------------
    # 2.  spaCy sentence splitting (same config as end2end.py)
    # ------------------------------------------------------------------
    print("Running spaCy sentence splitting...")
    nlp = spacy.load(
        "en_core_web_md",
        exclude=["tagger", "parser", "ner", "lemmatizer", "tok2vec", "attribute_ruler"],
    )
    nlp.enable_pipe("senter")
    spacy_splits = split_spacy(texts, nlp)
    print(f"  spaCy done — avg {np.mean([len(s) for s in spacy_splits]):.2f} sents/text")

    # ------------------------------------------------------------------
    # 3.  wtpsplit (SaT) sentence splitting — GPU if available
    # ------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading wtpsplit SaT model (sat-12l-sm) on {device}...")
    sat = SaT("sat-12l-sm")
    if device == "cuda":
        sat.half().to(device)
    wtp_splits = split_wtpsplit(texts, sat)
    print(f"  wtpsplit done — avg {np.mean([len(s) for s in wtp_splits]):.2f} sents/text")

    # ------------------------------------------------------------------
    # 4.  Evaluate
    # ------------------------------------------------------------------
    results = evaluate(spacy_splits, wtp_splits, texts)

    print()
    print("=" * 65)
    print("  spaCy Sentence Splitting Accuracy  (silver oracle: wtpsplit SaT)")
    print("=" * 65)
    print(f"  Number of text passages evaluated : {results['num_texts']}")
    print(f"  Total spaCy boundaries            : {results['total_spacy_boundaries']}")
    print(f"  Total wtpsplit boundaries (oracle) : {results['total_wtp_boundaries']}")
    print(f"  True Positive boundaries           : {results['total_true_positives']}")
    print()
    print(f"  Boundary Precision                 : {results['precision']:.4f}  ({results['precision']*100:.2f}%)")
    print(f"  Boundary Recall                    : {results['recall']:.4f}  ({results['recall']*100:.2f}%)")
    print(f"  Boundary F1                        : {results['f1']:.4f}  ({results['f1']*100:.2f}%)")
    print(f"  Exact Match (boundary sets)        : {results['exact_match']:.4f}  ({results['exact_match']*100:.2f}%)")
    print(f"  Mean |#sents_spacy - #sents_wtp|   : {results['mean_abs_sent_diff']:.4f}")
    print("=" * 65)


if __name__ == "__main__":
    main()

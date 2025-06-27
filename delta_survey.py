"""delta_survey.py

Collect empirical delta statistics to pick sensible hinge margins (m1, m2, m3)
for the Sentence‑Importance loss.  Works with *any* base model – even an
out‑of‑the‑box HF checkpoint – and the same capped dataloader your training
script uses (SentImpSet + collate_fn_sent_imp).

Usage (example):

    python delta_survey.py data.json \
        --model_name answerdotai/ModernBERT-large \
        --max_samples 5000  --batch_size 2

The script prints:
    * basic counts of Δ_crit and Δ_non collected
    * p‑value histograms of p0 for clue vs. no‑clue contexts
    * key percentiles (10/25/50/75/90) of:
        – Δ_crit
        – Δ_non
        – Δ_pair = Δ_crit − Δ_non (all pairwise diffs inside one example)

and finally suggests *initial* margins (m1, m2, m3) using the rules of thumb:
    m2  = 25‑th percentile of Δ_crit
    m3  = 25‑th percentile of |Δ_non|
    m1  = 30‑th percentile of Δ_pair

You can then plug those into SentenceImportanceLoss.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

# --- your project modules ---------------------------------------------------
from data_load_capped import SentImpSet, collate_fn_sent_imp  # noqa: E402
from model3 import TextProbNet  # noqa: E402

################################################################################
# Utility
################################################################################

def compute_percentiles(arr: np.ndarray, ps=(10, 25, 50, 75, 90)) -> Dict[int, float]:
    if arr.size == 0:
        return {p: float('nan') for p in ps}
    return {p: float(np.percentile(arr, p)) for p in ps}

################################################################################
# Main collection logic (mirrors loss_capped)
################################################################################

def collect_deltas(
    probs: torch.Tensor,
    origin_ids: torch.Tensor,
    ctx_idx: torch.Tensor,
    labels_map: Dict[int, torch.Tensor],
    out_dict: Dict[str, List[float]],
):
    """Append crit/non‑crit deltas and pair‑diffs to *out_dict* lists."""
    device = probs.device

    for ex_id in torch.unique(origin_ids).tolist():
        mask = origin_ids == ex_id
        ex_probs = probs[mask]
        ex_ctx = ctx_idx[mask]

        # full‑context score (p0)
        p0_mask = ex_ctx == 0
        if not p0_mask.any():
            continue
        p0 = ex_probs[p0_mask][0]

        labels_full = labels_map[ex_id].to(device)
        rm_mask = ex_ctx > 0
        if not rm_mask.any():
            continue

        rm_probs = ex_probs[rm_mask]
        rm_indices = (ex_ctx[rm_mask] - 1).tolist()  # original sentence indices

        deltas_crit, deltas_non = [], []
        for idx_sent, p_rm in zip(rm_indices, rm_probs):
            if idx_sent >= len(labels_full):
                continue
            delta = (p0 - p_rm).item()
            if labels_full[idx_sent] == 1:
                deltas_crit.append(delta)
            else:
                deltas_non.append(delta)

        # store p0 for baseline analysis
        if labels_full.any():
            out_dict["p0_clue"].append(p0.item())
        else:
            out_dict["p0_noclue"].append(p0.item())

        # add to global lists
        out_dict["delta_crit"].extend(deltas_crit)
        out_dict["delta_non"].extend(deltas_non)

        # pairwise Δ_pair inside this example (crit − noncrit)
        if deltas_crit and deltas_non:
            for dc in deltas_crit:
                for dn in deltas_non:
                    out_dict["delta_pair"].append(dc - dn)

################################################################################
# Script entry
################################################################################

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading data …")
    data = json.loads(Path(args.data_path).read_text(encoding="utf-8"))
    if args.max_samples and len(data) > args.max_samples:
        data = data[: args.max_samples]
        print(f"  truncated to {args.max_samples} examples for speed")

    # Load tokenizer
    tokenizer_path = args.model_path if args.model_path else args.model_name
    print(f"Tokenizer & dataset … (from {tokenizer_path})")
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    ds = SentImpSet(data, tok)
    collate = lambda batch: collate_fn_sent_imp(batch, tokenizer=tok, max_length=args.max_seq_length)
    dl = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate, shuffle=False)

    # Load model
    print("Model …")
    if args.model_path:
        print(f"Loading finetuned model from {args.model_path}")
        model = TextProbNet.from_pretrained(args.model_path)
    else:
        print(f"Loading base model from {args.model_name}")
        model = TextProbNet(model_name=args.model_name, dropout_rate=0.1)
    model.to(device).eval()

    # storage
    buckets: Dict[str, List[float]] = defaultdict(list)

    with torch.no_grad():
        for batch in tqdm(dl, desc="Collecting", leave=False):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(device, non_blocking=True)
            probs, _ = model(input_ids=input_ids, attention_mask=attn_mask)
            collect_deltas(
                probs.detach().float(),
                batch["origin_ids"],
                batch["context_indices"],
                batch["labels_map"],
                buckets,
            )

    # Convert to numpy arrays
    stats = {k: np.asarray(v) for k, v in buckets.items() if v}

    print("\n=== Summary ===")
    for name in ("delta_crit", "delta_non", "delta_pair"):
        if name not in stats:
            print(f"No {name} collected.")
            continue
        pct = compute_percentiles(stats[name])
        print(f"{name}: count={len(stats[name])}")
        print("  percentiles:")
        print("   " + ", ".join(f"p{p}:{pct[p]:.3f}" for p in pct))

    # suggested margins
    m2 = compute_percentiles(stats.get("delta_crit", np.array([])), ps=(25,)).get(25, np.nan)
    m3 = compute_percentiles(np.abs(stats.get("delta_non", np.array([]))), ps=(25,)).get(25, np.nan)
    m1 = compute_percentiles(stats.get("delta_pair", np.array([])), ps=(30,)).get(30, np.nan)

    print("\nSuggested initial margins →")
    print(f"  m1 (rank)  ≈ {m1:.3f}")
    print(f"  m2 (crit)  ≈ {m2:.3f}")
    print(f"  m3 (non)   ≈ {m3:.3f}")

    # baseline p0 histo
    for name in ("p0_clue", "p0_noclue"):
        if name in stats:
            pct = compute_percentiles(stats[name])
            print(f"{name}: count={len(stats[name])}")
            print("  percentiles:" + ", ".join(f" p{p}:{pct[p]:.3f}" for p in pct))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Survey empirical deltas for hinge‑margin selection")
    p.add_argument("data_path", type=str, help="Path to JSON training data")
    p.add_argument("--model_name", default="answerdotai/ModernBERT-large")
    p.add_argument("--model_path", type=str, default=None, help="Path to finetuned model checkpoint directory")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_seq_length", type=int, default=2000)
    p.add_argument("--max_samples", type=int, default=None, help="Truncate dataset for speed (None = all)")
    args = p.parse_args()
    main(args)

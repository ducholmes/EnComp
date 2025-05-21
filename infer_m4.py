# ===========================================================================
#  INFERENCE SCRIPT v2  (drop-in upgrade for infer_m3.py)
# ===========================================================================
"""
Key differences from v1
-----------------------
1. **Answerability first** - we now use the `answerability_head` output
   (`ans_logits`) of `TextProbNet` to decide whether the passage contains *any*
   critical sentence.  Only if `sigmoid(ans_logit) >= ans_threshold` do we go on
   to rank sentences with the delta-method; otherwise we emit "no" for every
   sentence in that example.
2. **Merged-weights loader** - uses `load_pretrained_merged(model_path)` so
   checkpoints saved with `save_pretrained_merged()` load cleanly whether or
   not LoRA was used during training.
3. Added **CLI flag `--ans_threshold`** (default 0.5).
4. Added doc-level comments to make the logic easier to follow.

Usage
~~~~~
```bash
python infer_m3_v2.py merged_ckpt_dir --data_file my_eval.json --ans_threshold 0.4
```
"""

import torch, os, json, argparse
import numpy as np
from typing import Dict, Any, List, Tuple
from transformers import AutoTokenizer

from model3 import load_pretrained_merged  # helper we added earlier

# -------------------------- Inference core ----------------------------------

def run_inference(
    data_examples: List[Dict[str, Any]],
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    delta_percentile_threshold: float = 90.0,
    min_positive_delta: float = 0.0,
    ans_threshold: float = 0.5,  # NEW - min prob to treat passage as answerable
) -> List[Dict[str, Any]]:
    """Predict critical sentences for a batch of QA-style examples.

    Steps per example
    -----------------
    1. Send *(q, full_context)* plus *n* "leave-one-out" variants through the
       model in one big batch.
    2. Read **`ans_logits`** for the full context.  If
       `sigmoid(ans_logit) < ans_threshold`, flag the entire passage as unanswerable
       and mark every sentence *no*.
    3. Otherwise compute Delta_i = s_0 - s_i and apply the percentile rule to pick the
       *yes* sentences.
    """
    model.eval().to(device)

    # --- Build batched inputs ------------------------------------------------
    texts_to_tokenize: List[Tuple[str,str]] = []  # (question, context)
    map_batched: List[Tuple[int,int]] = []       # (example_idx, context_type)
    sent_counts: List[int] = []

    for ex_idx, ex in enumerate(data_examples):
        q = ex['question']; full = ex['full_context']
        sents = [s['sentence'] for s in ex.get('sentences', [])]
        sent_counts.append(len(sents))

        # 0) full context
        texts_to_tokenize.append((q, full)); map_batched.append((ex_idx,0))

        # 1..N) leave-one-out
        for i, s in enumerate(sents):
            minus_i = full.replace(s, '', 1).strip() or full
            texts_to_tokenize.append((q, minus_i)); map_batched.append((ex_idx,i+1))

    # --- Model forward -------------------------------------------------------
    enc = tokenizer(texts_to_tokenize, padding='longest', truncation=True,
                    max_length=max_length, return_tensors='pt')
    with torch.no_grad():
        out_scores, out_logits, _ = model(enc['input_ids'].to(device), enc['attention_mask'].to(device))
        out_scores = out_scores.cpu().tolist()
        out_logits = out_logits.cpu().tolist()

    # Collect per-example data
    score_dict: Dict[Tuple[int,int], float] = {(ei,ct):sc for (ei,ct),sc in zip(map_batched,out_scores)}
    logit_dict: Dict[int,float]            = {}  # full-context only
    for (ei,ct),lg in zip(map_batched,out_logits):
        if ct==0: logit_dict[ei]=lg

    # --- Decide per example --------------------------------------------------
    processed = []
    for ex_idx, ex in enumerate(data_examples):
        out_ex = ex.copy(); sents = ex.get('sentences', [])
        n = len(sents)

        # 1. answerability
        prob_ans = torch.sigmoid(torch.tensor(logit_dict.get(ex_idx, -10.0))).item()
        if prob_ans < ans_threshold or n==0:
            for s in sents: s['predicted']='no'
            out_ex['sentences']=sents; processed.append(out_ex); continue

        # 2. deltas + percentile rule
        s0 = score_dict[(ex_idx,0)]
        deltas = [s0 - score_dict[(ex_idx,i+1)] for i in range(n)]
        pos_d = [d for d in deltas if d>min_positive_delta]
        thr   = max(np.percentile(pos_d, delta_percentile_threshold) if pos_d else 0.0,
                    min_positive_delta)
        preds = ['yes' if (d>=thr and d>min_positive_delta) else 'no' for d in deltas]
        for s,p in zip(sents,preds): s['predicted']=p
        out_ex['sentences']=sents; processed.append(out_ex)

    return processed

# ----------------------------- entry point ----------------------------------

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Inference with TextProbNet v2')
    ap.add_argument('model_dir', help='Directory with merged checkpoint + tokenizer')
    ap.add_argument('--data_file'); ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--percentile', type=float, default=75.0)
    ap.add_argument('--min_delta', type=float, default=0.01)
    ap.add_argument('--ans_threshold', type=float, default=0.5,
                    help='Sigmoid(prob) threshold for answerability')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model     = load_pretrained_merged(args.model_dir).to(device)

    # -------- load data --------
    if args.data_file:
        with open(args.data_file,'r',encoding='utf-8') as f: data = json.load(f)
    else:
        data = [{
            "question":"What are the names of the current members of American heavy metal band who wrote the music for Hurt Locker The Musical?",
            "full_context":"Metallica is an American heavy metal band based in San Rafael, California. The band was formed in 1981 in Los Angeles when vocalist/guitarist James Hetfield responded to an advertisement posted by drummer Lars Ulrich in a local newspaper. Metallica's current lineup comprises founding members Hetfield and Ulrich, longtime lead guitarist Kirk Hammett, and bassist Robert Trujillo. Guitarist Dave Mustaine (who went on to form Megadeth) and bassists Ron McGovney, Cliff Burton, and Jason Newsted are also former members of the band.",
            "sentences":[
                {"sentence":"Metallica is an American heavy metal band based in San Rafael, California.","label":"no"},
                {"sentence":"The band was formed in 1981 in Los Angeles when vocalist/guitarist James Hetfield responded to an advertisement posted by drummer Lars Ulrich in a local newspaper.","label":"no"},
                {"sentence":"Metallica's current lineup comprises founding members Hetfield and Ulrich, longtime lead guitarist Kirk Hammett, and bassist Robert Trujillo.","label":"yes"},
                {"sentence":"Guitarist Dave Mustaine (who went on to form Megadeth) and bassists Ron McGovney, Cliff Burton, and Jason Newsted are also former members of the band.","label":"no"}
            ]
        }]

    results = run_inference(
        data_examples=data,
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=args.max_len,
        delta_percentile_threshold=args.percentile,
        min_positive_delta=args.min_delta,
        ans_threshold=args.ans_threshold,
    )

    print('=== Inference results ===')
    print(json.dumps(results,indent=2,ensure_ascii=False))

# Binary Baseline

This directory contains the naive reviewer-baseline version of the compressor:
direct per-sentence keep/reject classification with the same ModernBERT-large
backbone and sentence-token masking as the amortized delta model.

It deliberately does not learn leave-one-out marginal deltas. `TextProbNet` is
reused with `model_variant="amortized"` only for the shared architecture; the
`sentence_deltas` tensor is interpreted as binary sentence logits.

Train:

```bash
python binary/train_binary.py hqa/new_train_group3_with_title.json \
  --saved_models saved/binary_baseline \
  --labelf
```

Compress retrieved contexts:

```bash
python binary/compress2json.py \
  -i retrieved/contriever-msmarco_HotpotQA/dev.json \
  -o retrieved/compressed-binary/binary_k30_HotpotQA.json \
  -m saved/binary_baseline/rank_1_epoch_1 \
  -k 30 \
  -b 8 \
  --sentence_threshold 0.5
```

End-to-end reader evaluation reuses the root `end2end.py` pipeline and swaps in
the binary compressor:

```bash
python binary/end2end.py \
  -i retrieved/contriever-msmarco_HotpotQA/dev.json \
  -cm saved/binary_baseline/rank_1_epoch_1 \
  -k 5 \
  -b 4 \
  --reader_batch_size 4 \
  --sentence_threshold 0.5
```


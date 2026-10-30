# EnComp

EnComp performs **online, query-aware extractive compression for RAG question
answering**. ModernBERT encodes a query and its retrieved passage once; a global
passage head estimates answerability, and a contextual sentence head predicts
marginal contribution scores. A document gate and sentence threshold select
original evidence in its original order.

“Lightweight” refers to recurring compression inference and deployment cost.
Finetuning includes expensive, training-only counterfactual passes. This differs
from offline, query-independent soft compression, which can suit a fixed corpus
with precomputed embeddings and an adapted reader. EnComp does not claim
universal superiority across tasks or compression settings.

Run the scripts directly from this checkout; no installable package is needed.
The existing `312` conda environment is suitable. For another Python 3.12 environment:

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Training: the paper's main objective

`train_m3_amortized.py` is the single finetuning entry point. The default
`--objective marginal` implements Section 3.2, using **logits**, not sigmoid
probability differences:

```text
y_doc = 1 if any sentence is critical, otherwise 0
Delta*_i = stop_gradient(z(q, P) - z(q, P without sentence i))
L_dist = mean_i SmoothL1(Delta_pred_i, Delta*_i)
L_rank = mean_{i critical, j noncritical} relu(0.35 - Delta_pred_i + Delta_pred_j)
L_zero = mean SmoothL1(noncritical deltas, 0)
L_doc = BCEWithLogits(z(q, P), y_doc, positive_weight=5)
L = L_dist + 1.5 L_rank + L_zero + 0.6 L_doc
```

Ranking is zero when a passage has no critical/noncritical pair. All sentences
in a clue-free passage are zero-anchored. Each term is normalized within its
passage; the total is averaged over passages. There is no sentence-count loss,
absolute critical-score floor, or length-bucket weighting in the main objective.

Counterfactual targets come from the **current document scorer**, evaluated
without dropout or gradients. This is internal stop-gradient supervision, not
an extra frozen teacher or a reader/LLM label-generation call. Every sentence
gets an exact deletion target, including the empty passage when its sole
sentence is removed. Teacher forwards are microbatched to bound GPU memory.
Inference uses only the full-context encoding and never performs these deletions.

Sentence-token masks exclude the query, title, special tokens, and padding.
Critical labels stay aligned with the supplied sentence spans. Training fails
on incomplete/truncated evidence, invalid labels, missing targets, or nonfinite
loss instead of quietly skipping examples. Increase `--max_seq_length` or split
long training passages if necessary.

Prepare original HotpotQA training data without annotation APIs:

```bash
python prepare_data/prepare_data_uni.py /path/to/hotpot_train_v1.1.json data/hotpot
python train_m3_amortized.py data/hotpot/train.json \
  --validation_data data/hotpot/validation.json --saved_models saved/run-001
```

Preparation samples 30% of questions, merges adjacent short passages within the
same question, and makes a 9:1 question-disjoint split. Original supporting-fact
indices supply the labels. The query is never paired with another question's
contexts. Existing grouped training files are also accepted:

```json
{"question":"Which country contains Seoul?","title":"Seoul","full_context":"Seoul is in South Korea.","sentences":[{"sentence":"Seoul is in South Korea.","label":"yes"}]}
```

Without `--validation_data`, the trainer splits the grouped input by question.
Explicit train/validation inputs are checked for overlapping questions. Labels
are `yes`/`no` or 0/1. Historical `label_f` annotations require explicit
`--label_tag label_f` (or `--labelf`); they are not substituted automatically.
Historical grouped files may already contain cross-question negatives or LLM
labels. The no-cross-question guarantee applies to the canonical preparation
command above; loading an existing file cannot establish its provenance.

Defaults follow Appendix A: ModernBERT-large; eight pooling heads; LoRA rank 64,
alpha 16, dropout 0.1; batch size 16; accumulation 8; AdamW learning rate 7e-5,
weight decay 0.02; warmup 200; up to six epochs; bfloat16 on CUDA. Batch size 32
is the other paper setting. Max length 3072, seed 42, and SDPA are implementation
choices where the paper does not specify exact values. Only LoRA adapters and
the scoring heads are trained; pretrained backbone parameters stay frozen.
The final document and sentence projections run in fp32 even under autocast,
so small logit differences are not rounded to bf16 before subtraction.

**Augmentation is off by default** so the main training command follows the exact
counterfactual equation. `--augmentation` enables the appendix-inspired nuisance
operations: extra noncritical deletion (10%), punctuation (20%), and boundary
phrases (5%). They are applied once to the passage **before both student and
counterfactual inputs are built**. This preserves a single marginal comparison;
noise is never added solely to the redacted side. This consistent interpretation
is a refactoring choice, not a claim to recover historical augmentation details.
Validation is always unaugmented and uses every deletion.

Validation loss ranks checkpoints. JSON files record training arguments, data
hashes, exact question splits, epoch losses, elapsed training cost, and selected
checkpoints. Appendix A reports roughly seven hours per training run on an RTX
4090; new runs measure their own cost. Exports merge LoRA and save the tokenizer,
backbone configuration, objective, and inference settings. Use a fresh output
directory per run. Raw epoch snapshots contain model weights, not optimizer
resume state. Checkpoint identity and published table values are outside this
refactor; you can reevaluate your existing candidates separately.

The independent sentence-BCE ablation shares the same training/data/export code:

```bash
python train_m3_amortized.py data/hotpot/train.json \
  --validation_data data/hotpot/validation.json --objective binary --saved_models saved/bce-run
```

It computes no counterfactual targets, ranking, zero anchor, or count penalty.
Exports record the binary objective so inference interprets sentence outputs as
classification logits rather than marginal deltas.
Binary inference defaults to a 0.5 probability threshold with no retention cap
(`max_keep_ratio=1.0`) and no minimum quota. Legacy `binary_config.json` settings
are respected when `inference_config.json` is absent; explicit CLI settings win.

## Compression and later evaluation

```bash
python compress2json.py -i /path/to/retrieved.jsonl -m saved/my-checkpoint \
  -k 20 -o results/compressed.json
python end2end.py -i results/compressed.json --precompressed \
  -rm meta-llama/Llama-3.1-8B-Instruct --output results/answers.json
```

Retrieved input is a JSON array or JSONL with `question`, `answers` (or `answer`),
and ranked `ctxs` containing `text`, optional `title`, and optional `score`.
`end2end.py` also accepts retrieved input directly with `-cm CHECKPOINT`, or
`--raw` to bypass compression. API reading remains optional (`-api MODEL`)
and requires the provider dependencies/credentials used by `prepare_data/ask_vertex.py`.
For Vertex AI, set `GOOGLE_CLOUD_PROJECT` and use your Google credentials;
for OpenRouter, set `OPENROUTER_API_KEY` in the environment.
No preparation or finetuning command calls a reader API.

The marginal model uses a hard document gate (default 0.12), positive sentence
deltas above 0.01, and a maximum 40% retention budget. The paper leaves the
numerical budget unspecified; 40% is inherited from the original code. No
below-threshold sentence is rescued to fill a minimum quota. Settings can be
overridden with `--t_doc`, `--min_delta`, and `--max_keep_ratio`. Binary checkpoints
use independent sentence probabilities instead of the document gate. Partially
visible/truncated sentences are excluded and reported as unscored. Passage
preprocessing is shared by both runners and preserves retriever order.
Both runners and preprocessing workers require `en_core_web_sm` (the historical
runners preferred `en_core_web_md`); its name and
version are recorded with the resolved compressor settings. Compared with the
historical scripts, grouping uses adjacent chunks with fewer than four sentences
in retriever order, and extraction omits synthetic `...` gap markers.

Inference uses FlashAttention-2 when available on CUDA, falling back to SDPA
if FA2 encoder initialization fails. Select a fixed backend with
`--attn_implementation sdpa` (or `flash_attention_2`/`eager`). Output metadata
records the backend actually used. Training uses SDPA.

To inspect held-out sentence quality or tune thresholds later:

```bash
python eval_bert_m3.py -m saved/my-checkpoint -d data/hotpot/validation.json \
  --scores_out results/validation-scores.json --output results/thresholds.json
```

Use `--manifest RUN/run_manifest.json` when filtering an existing combined
training file to its recorded validation questions. JSON score caches allow
threshold searches without rescoring the encoder. Unseen critical sentences
count as missed evidence, rather than being dropped from the recall denominator.

For the paper's three-run protocol, use distinct batch settings such as 8/16/32
with the same inputs, reader, and inference settings, then report their average.
`run_end2end_sweep.py` remains an optional checkpoint-sweep helper for you to run;
its defaults use these three batch sizes and visible GPU 0. It uses
the saved checkpoint's selector settings and objective defaults, including the
uncapped binary default. Compression rate uses
`cl100k_base` with identical title formatting on both sides. Local reading is
greedy. End-to-end VRAM includes the local reader; use the compression-only
runner for compressor-only profiling. The eight representative baselines,
including LongLLMLingua and Provence, remain the paper's comparison scope.
Both runners time `compress()` (sentence segmentation, tokenization, model and
selection), excluding retrieval preprocessing and reader formatting. They report
preprocessing separately. `compress2json.py` records compressor peak allocated
and reserved CUDA memory, including resident model weights. Reader-only
`--precompressed` passes the saved document verbatim and reports no compression
latency or ratio, since the original contexts and compression run are unavailable.

## Reduced source layout

- `model3.py`, `amortized_data.py`, `loss_amortized.py`: model, aligned inputs, and objectives.
- `train_m3_amortized.py`: shared LoRA training, validation, and export.
- `infer_m3.py`, `compress.py`: selection and single-pass extraction.
- `utils.py`: shared I/O, question splitting, retrieval preprocessing, metrics, and reader prompt/API helper.
- `compress2json.py`, `end2end.py`, `eval_bert_m3.py`: export, QA evaluation, and held-out sentence evaluation.
- `prepare_data/`: canonical HotpotQA preparation plus the existing title/label/JSON helpers.

Removed the packaging layer and its compatibility shims, old explicit-LOO
trainers/losses/loaders, experimental inference heuristics, duplicated binary
train/inference runners, the overlapping reader script, and obsolete annotation,
clustering, and cross-question-negative preparation scripts. Their historical
versions remain in Git; data and checkpoint directories are untouched.

Run the focused regression suite:

```bash
python -m pytest tests -q
```

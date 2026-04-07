# Compressor

## Amortized LOO Revision

The repository now supports two model variants:

- `legacy`: the original explicit leave-one-out scorer that evaluates the full chunk and each redacted chunk separately.
- `amortized`: a single-pass scorer that keeps the same marginal-contribution target but predicts all sentence deltas from one full-context encoding.

The intended framing is:

- preserve global context,
- amortize counterfactual sentence deletion,
- keep explicit redaction only as the teacher path during training.

For the amortized model, one encoder pass over `(query, full_chunk)` produces:

- one chunk-level clue-richness logit,
- one contextualized representation per sentence,
- one predicted delta per sentence.

At inference time, amortized checkpoints remove the redacted-input loop entirely. `compress.py`, `compress2json.py`, and `eval_bert_m3.py` will auto-detect `model_variant="amortized"` from the saved checkpoint config and run the single-pass path.

### Training the amortized model

Use:

```bash
python train_m3_amortized.py data.json --saved_models saved_amortized
```

Training still builds explicit leave-one-out teacher targets inside each batch, but the student model only encodes the full chunk once per example. The loss combines:

- Smooth L1 distillation onto teacher deltas,
- pairwise ranking between critical and non-critical sentence deltas,
- document-level BCE calibration,
- zero-anchoring for non-critical sentences and clue-free chunks so their deltas stay near zero.

I have a problem that can formulate by math.

Let's say I have q=query, full=concatenate ([list of sentences, from s_0 to s_n-1]), s_0 to s_n-1 is these sentences from the full.

Let's say p(q|full) is a kind of a score, a measurement or an index, The `p(q|context)` means the level of answerability of the query q with the given context (even if it is just partial) to answer the question.

and p(q| full \ s_i) is the similar score meaning of q but when we have the full but mask out (i.e. clear out, leave out) the sentence s_i.

Each s_i has a label, let's say L(s_i) = either 'yes' (mean critical) or 'no' (binary).

In one full, only a few s_i in the full has L(s_i) = 'yes' (mean critical), most of s_i have 'no' tags. (from stats view, ~94% is non-critical sentences, very unbalanced).

Below rules are important, so please consider carefully:

if L(s_i) = 'yes' then: p(q|full \ s_i) < p(q|full) and the gap here between 2 probability should be considerable. because without the critical sentence, the score gap should be big.

if L(s_i) = 'no' then: p(q|full \ s_i) >= p(q|full) or just p(q|full \ s_i) ≈ p(q|full) and that mean the gap here between 2 probability here should be small. To be more detail, when without the non-critical sentence, score of the context is still somehow similar with the full context; Or without that non-critical sentence, it is even better for score because of less distraction.

For the case L(s_i) != L(s_j) then the gap of p(q|full \ s_i) and p(q|full \ s_j) should be big.



The revised amortized loss uses the same delta definition:

Like calculate the delta:

Δi=p(q∣full)−p(q∣full∖si)

Then:

L_distill = SmoothL1(Δ_pred, Δ_teacher) on teacher-supervised removals

L_rank = i∈C∑ j∈N∑ max(0, m_rank − (Δi − Δj))

L_zero = {
  j∈N∑ SmoothL1(Δj, 0) for answerable chunks
  i∑ SmoothL1(Δi, 0) for clue-free chunks
}

L_doc = BCE(p(q|full), 1[chunk has any critical sentence])

So, the total loss is a weighted sum of distillation, ranking, zero-anchoring, and document BCE.

Updated Loss: we included BCE loss in loss_a script.
--------------------------------------------------
To train with Deberta-V3, we need to upgrade SentencePiece, Transformers and Pytorch=2.6. Attn_implement should be 'eager'
------------------------------
If using gemini-2.5 by vertex-ai, we must install gcloud cli and this https://cloud.google.com/vertex-ai/docs/authentication


## About training data

`new_train_grouped.json` has 1,757 records still have fewer than 4 sentences and min sentences per record: 1

`new_train_group3.json` has only 18 records have fewer than 4 sentences and min sentences per record: 2

# Compressor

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



I had a suggestion that I should try margin ranking loss as below:

Like calculate the delta:

Δi=p(q∣full)−p(q∣full∖si)

Then:

L_rank=i∈C∑​j∈N∑​max(0,m1​−(Δi​−Δj​))

and L_crit=i∈C∑​max(0,m2​−Δi​)

and L_noncrit=j∈N∑​max(0,Δj​+m3​)

So, the total loss: L=αLrank+βLcrit​+γLnoncrit​

then I can tune those hyper-params. I did the implementation and trained with early stopping and more. Everything looks fine but I only have 74% F1 after doing evaluation. Inference logic is that: I have minimum positive delta, I rank these delta, I use percentile threshold to take some sentences to give positive label, and the rest would have negative.


However, I hadn't considered enough cases until I realized that many data samples has the case of: None of the sentences in a given full_context has any clue (fully or partial cue or hint to support/help to answer the query). That mean we don't have any critical sentences within that data sample. In that case, some suggested me to use direct classification loss, but I don't feel good about using it at the same time with my margin rank loss setup for now. (could be just feeling). Is there anyway that we can modify the margin ranking loss but still cover that case in data sample ?

After that, I got suggestion to use regularization, you can check the attached loss script to understand the regularization term which is revised into the original loss. But when I used this new loss to train and the suprised result is it's very hard to make the loss go down. Morever, after long training, I did evaluation and I got only 2% F1 (huge loss, from 74%)

Please consider everything carefully and suggest me next move to mitigate the problem with "None of the sentences in a given full_context has any clue (fully or partial cue or hint to support/help to answer the query)" and improve the F1.

--------------------------------------------------
To train with Deberta-V3, we need to upgrade SentencePiece, Transformers and Pytorch=2.6. Attn_implement should be 'eager'

-------------------------------
Don't trust LLM 100% for soft label on `no` case! So, join `yes` case from HQA and soft label. 
Think about the merge & decompose (sentence segmentation) tomorrow for good sentence spliting.

------------------------------
If using gemini-2.5 by vertex-ai, we must install gcloud cli and this https://cloud.google.com/vertex-ai/docs/authentication

--------------------------------------------------
python eval_bert_m3_a.py saved/new_ep3/  hqa/new_train_processed.json --labelf   --strategy_configs_json '{"loss_aware": {"m1": 0.4, "m2": 0.3}}'
--------------------------------------------------
NOTICE:
- the new DocFirstInferenceStrategy gave a good recall than before!

TODO: 
- [x] Revise the eval script to saved down the model output (p scores) to file (either run directly or load p score from file)
- [x] Also in the same eval script, at the same time for another report, find the special best which having best avg(F1, Recall).
- [x] Tune the `T_rescue_delta` which is from the new DocFirstInferenceStrategy with given p score list from saved pickle files
- [x] Review the AdaptiveThresholdStrategy by the discussion of: "is clever, but finding the "largest gap" can be sensitive to outliers." Let see exactly what AdaptiveThresholdStrategy do, sort the delta and find the gap or what.
- [x] Fix the group data script to avoid too long context (over 18 sentences) in the case of grouping small (<=3 sentences). Note, natural long context is infact, no touch.
- [x] Trying to assign higher weights to longer contexts in the loss function during training. This penalizes errors on long contexts more heavily, encouraging the model to prioritize them. (Similarly for too short context)
- [x] Add negative from other question
# Compressor

some suggestion to change:
- Try LoRA (done)
- increase warm up steps more (done)
- try multi head attention instead simple attention pooling (done)
- replace sigmoid with Swish activation or GELU. (done)
- data augmentation while training ?
- early stoping (eval every 55k sample, instead of after-finish each epoch)

special notes:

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
Stage 1 (epochs 1-3): m1=0.3,  m2=0.2, m3=0.06; alpha=1.5, beta=2.5, gamma=0.4, delta_weight=1.0; m4 = 0.25
Stage 2 (epochs 4-8): m1=0.4,  m2=0.3, m3=0.08; alpha=2.0, beta=3.0, gamma=0.5, delta_weight=1.2
Stage 3 (8+):         m1=0.45, m2=0.35, m3=0.1; alpha=2.0, beta=3.0, gamma=0.5, delta_weight=1.2

--------------------------------------------------
To train with Deberta-V3, we need to upgrade SentencePiece, Transformers and Pytorch=2.6. Attn_implement should be 'eager'

--------------------------------------------------

QUERY: `What does the Hacker-Pschorr Brewery have to limit in order to comply with German regulations?`

CONTEXT: ```Hacker-Pschorr is a brewery in Munich, formed in 1972 out of the merger of two breweries, Hacker and Pschorr. Hacker was founded in 1417, 99 years before the enactment of the Reinheitsgebot Purity Law of 1516.\n\nThe Reinheitsgebot (] , literally \"purity order\"), sometimes called the \"German Beer Purity Law\" in English, is the collective name for a series of regulations limiting the ingredients in beer in Germany and the states of the former Holy Roman Empire. The best-known version of the law was adopted in Bavaria in 1516, but similar regulations predate the Bavarian order, and modern regulations also significantly differ from the 1516 Bavarian version.\n\nGesetz über Kapitalanlagegesellschaften (KAGG) — (German for Investment Company Act) — was a set of German regulations for Mutual Funds that was phased out in 2007 and replaced by the German Investment Modernization Act (\"Investement Act\"). An objective of the new Investment Act is to promote Germany as an investment fund market, stemming the erstwhile exodus of German-managed funds that became domiciled in other European havens, namely Luxembourg. BaFin is the regulatory enforcement agency that oversees the German financial industry.\n\nTo comply with the Building Act 1984 and the subsequent statutory instruments known as the Building Regulations, Building regulations approval is required to construct certain structures in England and Wales. Construction projects falling into this category are sometimes referred to as \"notifiable\", however this is different from the \"notification\" (which may also be required under the Construction (Design and Management) Regulations 2015, which seeks to monitor health and safety in construction projects.\n\nComply or explain is a regulatory approach used in the United Kingdom, Germany, the Netherlands and other countries in the field of corporate governance and financial supervision. Rather than setting out binding laws, government regulators (in the UK, the Financial Reporting Council, in Germany, under the Aktiengesetz) set out a code, which listed companies may either comply with, or if they do not comply, explain publicly why they do not. The UK Corporate Governance Code, the German Corporate Governance Code (or Deutscher Corporate Governance Kodex) and the Dutch Corporate Governance Code 'Code Tabaksblat' () use this approach in setting minimum standards for companies in their audit committees, remuneration committees and recommendations for how good companies should divide authority on their boards.\n\nThe Mercedes-Benz \"Kurzhauber\" (short-bonnet) truck is a conventional layout, cab-after-engine truck manufactured from 1959 to 1995. In Germany it is most commonly referred to as the \"Kurzhauber\" (for \"short bonnet\"). The engine intruded into the cabin underneath the windshield, all in the name of making a shorter truck to meet the strict period German regulations on overall length.\n\nCode of Federal Regulations, Title 47, Part 15 (47 CFR 15) is an oft-quoted part of Federal Communications Commission (FCC) rules and regulations regarding unlicensed transmissions. It is a part of Title 47 of the Code of Federal Regulations (CFR), and regulates everything from spurious emissions to unlicensed low-power broadcasting. Nearly every electronics device sold inside the United States radiates unintentional emissions, and must be reviewed to comply with Part 15 before it can be advertised or sold in the US market.```

Instruction: Does this sentence (from the context) `Hacker-Pschorr is a brewery in Munich, formed in 1972 out of the merger of two breweries, Hacker and Pschorr.` contain clue/hint/cue to support to find answer for the query (just partial is also okay)? No need to answer the query.

-------------------------------
Don't trust LLM 100% for soft label on `no` case! So, join `yes` case from HQA and soft label. 
Think about the merge & decompose (sentence segmentation) tomorrow for good sentence spliting.

------------------------------
If using gemini-2.5 by vertex-ai, we must install gcloud cli and this https://cloud.google.com/vertex-ai/docs/authentication
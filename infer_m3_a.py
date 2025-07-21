import torch
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from transformers import AutoTokenizer
import torch.nn as nn


###############################################################################
# Inference strategies                                                       #
###############################################################################

class InferenceStrategy:
    """Base class for inference strategies"""
    
    def predict_critical_sentences(
        self, 
        deltas: Dict[int, float], 
        min_positive_delta: float = 0.0,
        **kwargs
    ) -> List[str]:
        """
        Predict critical sentences based on delta scores.
        
        Args:
            deltas: Dictionary mapping sentence index to delta score
            min_positive_delta: Minimum positive delta required
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            List of predictions ('yes'/'no') for each sentence
        """
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# 1) Logistic‑regression strategy                                             #
# --------------------------------------------------------------------------- #
class LogisticRegressionStrategy(InferenceStrategy):
    """Lightweight logistic regression on simple features of Δ.

    lr_coefs : np.ndarray of shape (3,) – learned on a dev split:
        • coef[0] * Δ
        • coef[1] * Δ / max|Δ|
        • coef[2] * rank(Δ)
    bias is coef[3] if provided, else 0.
    """

    def __init__(self, lr_coefs: np.ndarray):
        self.coefs = lr_coefs.astype(np.float32)

    def predict_critical_sentences(self, deltas, min_positive_delta=0.0, **kw):
        n = len(deltas)
        preds = ["no"] * n
        if n == 0:
            return preds

        vals = np.array(list(deltas.values()), dtype=np.float32)
        max_abs = np.max(np.abs(vals)) + 1e-9
        ranks = np.argsort(-vals).argsort() / max(n - 1, 1)  # 0..1

        feats = np.stack([vals, vals / max_abs, ranks], axis=1)  # (n,3)
        bias = 0.0
        if self.coefs.shape[0] == 4:
            bias = self.coefs[3]
        logits = feats @ self.coefs[:3] + bias
        probs = 1 / (1 + np.exp(-logits))
        for i, p in enumerate(probs):
            if p >= 0.5:
                preds[i] = "yes"
        return preds


class AdaptiveThresholdStrategy(InferenceStrategy):
    """Adaptive threshold based on delta distribution gaps"""
    
    def __init__(self, min_delta_threshold: float = 0.0, use_gap_detection: bool = True):
        self.min_delta_threshold = min_delta_threshold
        self.use_gap_detection = use_gap_detection
    
    def predict_critical_sentences(
        self, 
        deltas: Dict[int, float], 
        min_positive_delta: float = 0.0,
        **kwargs
    ) -> List[str]:
        if not deltas:
            return []
        
        n_sentences = len(deltas)
        delta_values = list(deltas.values())
        predictions = ["no"] * n_sentences
        
        # Filter positive deltas
        positive_deltas = [d for d in delta_values if d > min_positive_delta]
        if not positive_deltas:
            return predictions
        
        # Adaptive threshold using gap detection
        if self.use_gap_detection and len(positive_deltas) > 1:
            sorted_deltas = sorted(positive_deltas, reverse=True)
            
            # Find largest gap between consecutive deltas
            gaps = [sorted_deltas[i] - sorted_deltas[i+1] for i in range(len(sorted_deltas)-1)]
            if gaps:
                max_gap_idx = np.argmax(gaps)
                adaptive_threshold = sorted_deltas[max_gap_idx + 1]
                # Don't go below minimum threshold
                threshold = max(adaptive_threshold, self.min_delta_threshold, min_positive_delta)
            else:
                threshold = max(self.min_delta_threshold, min_positive_delta)
        else:
            threshold = max(self.min_delta_threshold, min_positive_delta)
        
        # Apply threshold
        for i, delta in deltas.items():
            if delta >= threshold and delta > min_positive_delta:
                predictions[i] = "yes"
        
        return predictions


class NormAbsAdaptiveThreshStrategy(InferenceStrategy):
    """Adaptive threshold using delta normalized by abs(p0)"""

    def __init__(self, min_delta_threshold: float = 0.0, use_gap_detection: bool = True, epsilon: float = 1e-6):
        self.min_delta_threshold = min_delta_threshold
        self.use_gap_detection = use_gap_detection
        self.epsilon = epsilon

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        p0: float,
        min_positive_delta: float = 0.0,
        **kwargs
    ) -> List[str]:
        if not deltas:
            return []

        n_sentences = len(deltas)
        norm_deltas = {i: delta / (abs(p0) + self.epsilon) for i, delta in deltas.items()}
        norm_delta_values = list(norm_deltas.values())
        predictions = ["no"] * n_sentences

        # Filter positive normalized deltas
        positive_norm_deltas = [d for d in norm_delta_values if d > min_positive_delta]
        if not positive_norm_deltas:
            return predictions

        # Adaptive threshold using gap detection
        if self.use_gap_detection and len(positive_norm_deltas) > 1:
            sorted_deltas = sorted(positive_norm_deltas, reverse=True)
            gaps = [sorted_deltas[i] - sorted_deltas[i+1] for i in range(len(sorted_deltas)-1)]
            if gaps:
                max_gap_idx = np.argmax(gaps)
                adaptive_threshold = sorted_deltas[max_gap_idx + 1]
                threshold = max(adaptive_threshold, self.min_delta_threshold, min_positive_delta)
            else:
                threshold = max(self.min_delta_threshold, min_positive_delta)
        else:
            threshold = max(self.min_delta_threshold, min_positive_delta)

        # Apply threshold
        for i, norm_delta in norm_deltas.items():
            if norm_delta >= threshold and norm_delta > min_positive_delta:
                predictions[i] = "yes"

        return predictions


class MarginBasedStrategy(InferenceStrategy):
    """Strategy based on learned margins from loss function"""
    
    def __init__(self, m1: float = 0.5, m2: float = 0.3, m3: float = 0.1):
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
    
    def predict_critical_sentences(
        self, 
        deltas: Dict[int, float], 
        min_positive_delta: float = 0.0,
        **kwargs
    ) -> List[str]:
        if not deltas:
            return []
        
        n_sentences = len(deltas)
        delta_values = list(deltas.values())
        predictions = ["no"] * n_sentences
        
        # Primary threshold based on m2
        primary_threshold = max(self.m2, min_positive_delta)
        
        # Count how many exceed primary threshold
        exceeds_primary = sum(1 for d in delta_values if d >= primary_threshold)
        
        if exceeds_primary == 0:
            # Use softer threshold if none exceed primary
            fallback_threshold = max(primary_threshold / 2, min_positive_delta)
            candidates = [(i, d) for i, d in deltas.items() if d >= fallback_threshold]
            
            # Limit to top 10% if too many candidates
            if len(candidates) > n_sentences * 0.1:
                # Take top-k based on expected ratio (6%)
                k = max(1, int(n_sentences * 0.06))
                candidates = sorted(candidates, key=lambda x: x[1], reverse=True)[:k]
            
            for i, _ in candidates:
                predictions[i] = "yes"
        else:
            # Use primary threshold
            for i, delta in deltas.items():
                if delta >= primary_threshold:
                    predictions[i] = "yes"
        
        return predictions

###############################################################################
# Two‑stage document‑first strategy                                           #
###############################################################################
class DocFirstInferenceStrategy(InferenceStrategy):
    """
    A hybrid two-stage strategy with "Logit Shortfall Compensation" soft-gating.

    Stage 1: Checks if the document's score (p0) meets a probability threshold (T_doc).
    Rescue Clause (Heuristic): If the score is low, it checks if the single best sentence's 
                   delta is large enough to compensate for the document's logit shortfall.
    Stage 2: If either check passes, it delegates to a base strategy.
    """
    def __init__(
        self,
        base_strategy: 'InferenceStrategy',
        T_doc: float = 0.5,
        hard_gate: bool = False,
    ):
        """
        Args:
            base_strategy: The sentence-level classification strategy.
            T_doc: The sigmoid probability threshold to consider a document answerable.
            hard_gate: If True, disables the soft-gating rescue clause.
        """
        self.base_strategy = base_strategy
        self.T_doc = T_doc
        self.hard_gate = hard_gate
        # Pre-calculate the logit threshold to avoid re-computing it every time
        # Add a small epsilon to avoid log(0) if T_doc is 1.0
        self.logit_T_doc = self._logit(self.T_doc)

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1 / (1 + np.exp(-x))
        
    @staticmethod
    def _logit(p: float, epsilon: float = 1e-7) -> float:
        p = np.clip(p, epsilon, 1 - epsilon)
        return np.log(p / (1 - p))

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        p0: float,
        min_positive_delta: float = 0.0,
        **kwargs,
    ) -> List[str]:
        n = len(deltas)
        if not deltas:
            return ["no"] * n

        # --- Stage 1 & Rescue Clause -------------------------------------- #
        
        # Condition 1: Is the document score high enough?
        doc_score_is_high = self._sigmoid(p0) >= self.T_doc
        
        # Condition 2 (Logit Shortfall Rescue): Does the best sentence compensate?
        has_strong_delta_signal = False
        if not self.hard_gate and not doc_score_is_high:
            logit_shortfall = self.logit_T_doc - p0
            # We only care about cases where we are below the threshold (positive shortfall)
            if logit_shortfall > 0:
                max_delta = max(deltas.values()) if deltas else 0
                # Check if the best delta can make up for the shortfall
                if max_delta >= logit_shortfall:
                    has_strong_delta_signal = True

        # If the doc score is too low AND there's no strong delta to rescue it, exit.
        if not doc_score_is_high and not has_strong_delta_signal:
            return ["no"] * n

        # --- Stage 2: Per-sentence classification --------------------------- #
        if isinstance(self.base_strategy, NormAbsAdaptiveThreshStrategy):
            return self.base_strategy.predict_critical_sentences(
                deltas, p0, min_positive_delta=min_positive_delta, **kwargs
            )
        else:
            return self.base_strategy.predict_critical_sentences(
                deltas, min_positive_delta=min_positive_delta, **kwargs
            )


def run_inference(
    data_examples: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    strategy: str = "percentile",
    delta_percentile_threshold: float = 90.0,
    min_positive_delta: float = 0.0,
    # Document‑level params for doc-first strategy
    T_doc: float = 0.5,
    # Sentence strategy params for doc-first
    sent_strategy: str = "adaptive",  # Changed default from "fixed" to "adaptive"
    lr_coefs: Optional[np.ndarray] = None,
    **strategy_kwargs
) -> List[Dict[str, Any]]:
    """
    Enhanced run_inference with multiple strategy options including doc-first approach.
    
    Args:
        data_examples: List of input dictionaries ('question', 'full_context', 'sentences')
        model: The trained model instance
        tokenizer: The tokenizer instance
        device: Device to run inference on
        max_length: Maximum sequence length for tokenizer
        strategy: Strategy to use ('percentile', 'adaptive', 'margin', 'doc_first')
        delta_percentile_threshold: Percentile threshold (for percentile strategy)
        min_positive_delta: Minimum positive delta required
        T_doc: Document-level threshold for doc-first strategy
        sent_strategy: Sentence-level strategy for doc-first ("adaptive" or "logreg")
        lr_coefs: Coefficients for logistic regression sentence strategy
        **strategy_kwargs: Additional parameters for specific strategies
        
    Returns:
        List of processed dictionaries with 'predicted' field added to sentences
    """
    
    # Initialize strategy
    if strategy == "doc_first":
        # Select sentence-level strategy for doc-first approach
        if sent_strategy == "adaptive":
            base_strat = AdaptiveThresholdStrategy(min_delta_threshold=0.1, use_gap_detection=True)
        elif sent_strategy == "logreg":
            if lr_coefs is None:
                raise ValueError("lr_coefs must be provided for logreg strategy")
            base_strat = LogisticRegressionStrategy(lr_coefs)
        else:
            raise ValueError(f"Unknown sent_strategy: {sent_strategy}")
        
        inference_strategy = DocFirstInferenceStrategy(
            base_strategy=base_strat,
            T_doc=T_doc,
        )
    elif strategy == "adaptive":
        inference_strategy = AdaptiveThresholdStrategy(**strategy_kwargs)
    elif strategy == "margin":
        inference_strategy = MarginBasedStrategy(**strategy_kwargs)
    elif strategy == "logreg":
        if lr_coefs is None:
            raise ValueError("lr_coefs must be provided for logreg strategy")
        inference_strategy = LogisticRegressionStrategy(lr_coefs)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    model.eval()
    model.to(device)

    all_texts_to_tokenize: List[Tuple[str, str]] = []
    batch_map: List[Tuple[int, int]] = []
    example_sentence_counts: List[int] = []

    # --- Step 1: Prepare inputs for the entire batch ---
    for example_index, data_example in enumerate(data_examples):
        question = data_example["question"]
        full_context_txt = data_example["full_context"]
        sentences_data = data_example.get("sentences", [])
        sentence_texts = [s_data["sentence"] for s_data in sentences_data]
        n_sentences = len(sentence_texts)
        example_sentence_counts.append(n_sentences)

        if n_sentences == 0:
            all_texts_to_tokenize.append((question, full_context_txt))
            batch_map.append((example_index, 0))
            continue

        # Input 0: (query, full_context)
        all_texts_to_tokenize.append((question, full_context_txt))
        batch_map.append((example_index, 0))

        # Inputs 1 to N: (query, full_context \setminus sentence_i)
        for i in range(n_sentences):
            sentence_to_remove = sentence_texts[i]
            temp_full_context = full_context_txt

            start_index = temp_full_context.find(sentence_to_remove)
            if start_index != -1:
                ctx_minus_i = temp_full_context[:start_index] + temp_full_context[start_index + len(sentence_to_remove):]
                ctx_minus_i = ctx_minus_i.strip()
            else:
                ctx_minus_i = " ".join([s for idx, s in enumerate(sentence_texts) if idx != i]).strip()

            all_texts_to_tokenize.append((question, ctx_minus_i if ctx_minus_i else full_context_txt))
            batch_map.append((example_index, i + 1))

    # --- Step 1 (cont.): Run batched forward pass ---
    output_scores: Dict[Tuple[int, int], float] = {}

    if all_texts_to_tokenize:
        tokenized_inputs = tokenizer(
            all_texts_to_tokenize,
            padding="longest",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        if model.__class__.__name__ == "GemmaTextProbNet":
            micro_bs = 16     # Gemma backbone (model4)
        else:
            micro_bs = 48     # Default fallback
        input_ids_all      = tokenized_inputs["input_ids"]
        attention_all      = tokenized_inputs["attention_mask"]
        batched_scores_lst = []

        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            for j in range(0, input_ids_all.size(0), micro_bs):
                ids  = input_ids_all[j : j+micro_bs].to(device)
                mask = attention_all[j : j+micro_bs].to(device)
                scores = model(input_ids=ids, attention_mask=mask)[0]
                batched_scores_lst.append(scores.cpu())   # keep GPU clean
        batched_scores = torch.cat(batched_scores_lst, dim=0)

        for i, score in enumerate(batched_scores.tolist()):
            example_index, context_type = batch_map[i]
            output_scores[(example_index, context_type)] = score

    # --- Step 2: Calculate Delta_i scores and apply strategy per example ---
    processed_examples = []

    for example_index, data_example in enumerate(data_examples):
        out_example = data_example.copy()
        sentences_data = out_example.get("sentences", [])
        n_sentences = len(sentences_data)

        if n_sentences == 0:
            out_example["sentences"] = []
            processed_examples.append(out_example)
            continue

        s0 = output_scores.get((example_index, 0))

        deltas = {}
        for i in range(n_sentences):
            s_i_plus_1 = output_scores.get((example_index, i + 1))

            if s0 is None or s_i_plus_1 is None:
                print(f"Warning: Could not get scores for example index {example_index}. Assigning 'no' to all sentences.")
                for s_data in sentences_data:
                    s_data["predicted"] = "no"
                deltas = {}
                break

            deltas[i] = s0 - s_i_plus_1

        # --- Step 3: Apply inference strategy ---
        if deltas:
            # For doc-first strategy, pass p0 score
            if strategy == "doc_first":
                predicted_labels = inference_strategy.predict_critical_sentences(
                    deltas, p0=s0, min_positive_delta=min_positive_delta, **strategy_kwargs
                )
            else:
                predicted_labels = inference_strategy.predict_critical_sentences(
                    deltas, min_positive_delta=min_positive_delta, **strategy_kwargs
                )
        else:
            predicted_labels = ["no"] * n_sentences

        # --- Format Output ---
        updated_sentences = []
        for i, s_data_original in enumerate(sentences_data):
            s_data = s_data_original.copy()
            s_data["predicted"] = predicted_labels[i] if i < len(predicted_labels) else "no"
            updated_sentences.append(s_data)
        out_example["sentences"] = updated_sentences

        processed_examples.append(out_example)

    return processed_examples


# Convenience functions for easy strategy switching
def run_adaptive_inference(data_examples, model, tokenizer, device, max_length, 
                          min_delta_threshold=0.1, use_gap_detection=True, **kwargs):
    """Run inference with adaptive threshold strategy"""
    return run_inference(
        data_examples, model, tokenizer, device, max_length,
        strategy="adaptive",
        min_delta_threshold=min_delta_threshold,
        use_gap_detection=use_gap_detection,
        **kwargs
    )


def run_margin_inference(data_examples, model, tokenizer, device, max_length, 
                        m1=0.5, m2=0.2, m3=0.05, **kwargs):
    """Run inference with margin-based strategy"""
    return run_inference(
        data_examples, model, tokenizer, device, max_length,
        strategy="margin",
        m1=m1, m2=m2, m3=m3,
        **kwargs
    )


def run_logreg(
    data_examples, model, tokenizer, device, max_length,
    lr_coefs: np.ndarray,
    **kwargs,
):
    """Run inference with logistic regression strategy"""
    return run_inference(
        data_examples, model, tokenizer, device, max_length,
        strategy="logreg",
        lr_coefs=lr_coefs,
        **kwargs
    )


def run_doc_first_inference(
    data_examples, model, tokenizer, device, max_length,
    T_doc: float = 0.5,
    sent_strategy: str = "adaptive",
    lr_coefs: Optional[np.ndarray] = None,
    **kwargs,
):
    """Run inference with document-first two-stage strategy"""
    return run_inference(
        data_examples, model, tokenizer, device, max_length,
        strategy="doc_first",
        T_doc=T_doc,
        sent_strategy=sent_strategy,
        lr_coefs=lr_coefs,
        **kwargs
    )


# Example usage:
"""
# Use your original percentile strategy (default)
results = run_inference(data_examples, model, tokenizer, device, max_length)

# Use adaptive threshold strategy
results = run_inference(data_examples, model, tokenizer, device, max_length, 
                       strategy="adaptive", min_delta_threshold=0.1, use_gap_detection=True)

# Use margin-based strategy
results = run_inference(data_examples, model, tokenizer, device, max_length, 
                       strategy="margin", m1=0.5, m2=0.2, m3=0.05)

# Use logistic regression strategy
results = run_inference(data_examples, model, tokenizer, device, max_length, 
                       strategy="logreg", lr_coefs=your_coefficients)

# Use document-first two-stage strategy
results = run_inference(data_examples, model, tokenizer, device, max_length, 
                       strategy="doc_first", T_doc=0.5, sent_strategy="adaptive")

# Or use convenience functions
results = run_adaptive_inference(data_examples, model, tokenizer, device, max_length)
results = run_margin_inference(data_examples, model, tokenizer, device, max_length)
results = run_ensemble_inference(data_examples, model, tokenizer, device, max_length)
results = run_logreg(data_examples, model, tokenizer, device, max_length, lr_coefs=your_coefficients)
results = run_doc_first_inference(data_examples, model, tokenizer, device, max_length)
"""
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


class RecallAdaptiveThresholdStrategy(InferenceStrategy):
    """Recall-oriented positive-delta thresholding with minimum retention.

    This avoids the legacy largest-gap cutoff, which can prune useful mid-ranked
    evidence when amortized sentence deltas are smoothly distributed.
    """

    def __init__(
        self,
        min_delta_threshold: float = 0.05,
        min_keep_ratio: float = 0.20,
        max_keep_ratio: float = 0.50,
        min_keep: int = 1,
    ):
        if min_delta_threshold < 0:
            raise ValueError("min_delta_threshold must be non-negative.")
        if min_keep_ratio < 0:
            raise ValueError("min_keep_ratio must be non-negative.")
        if max_keep_ratio <= 0:
            raise ValueError("max_keep_ratio must be positive.")
        if min_keep < 0:
            raise ValueError("min_keep must be non-negative.")

        self.min_delta_threshold = min_delta_threshold
        self.min_keep_ratio = min_keep_ratio
        self.max_keep_ratio = max_keep_ratio
        self.min_keep = min_keep

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        **kwargs,
    ) -> List[str]:
        if not deltas:
            return []

        n_sentences = len(deltas)
        predictions = ["no"] * n_sentences
        positive_candidates = sorted(
            [
                (sent_idx, delta)
                for sent_idx, delta in deltas.items()
                if delta > min_positive_delta
            ],
            key=lambda item: item[1],
            reverse=True,
        )
        if not positive_candidates:
            return predictions

        min_keep_count = max(self.min_keep, int(np.ceil(n_sentences * self.min_keep_ratio)))
        min_keep_count = min(len(positive_candidates), min_keep_count)
        max_keep_count = max(min_keep_count, int(np.ceil(n_sentences * self.max_keep_ratio)))
        max_keep_count = min(len(positive_candidates), max_keep_count)

        threshold = max(self.min_delta_threshold, min_positive_delta)
        selected = [
            (sent_idx, delta)
            for sent_idx, delta in positive_candidates
            if delta >= threshold
        ]

        if len(selected) < min_keep_count:
            selected = positive_candidates[:min_keep_count]
        if len(selected) > max_keep_count:
            selected = selected[:max_keep_count]

        for sent_idx, _ in selected:
            predictions[sent_idx] = "yes"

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

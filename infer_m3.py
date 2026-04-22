"""Inference strategies for query-aware sentence compression.

The current end-to-end path uses a document-first gate followed by the
recall-oriented sentence selector. Legacy selectors remain available so older
training/evaluation scripts can still reproduce previous experiments.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from amortized_data import (
    build_amortized_student_batch,
    build_title_context_text,
    resolve_example_title,
)


LEGACY_ADAPTIVE_STRATEGY = "adaptive"
RECALL_ADAPTIVE_STRATEGY = "recall_adaptive"
STRATEGY_CHOICES = (LEGACY_ADAPTIVE_STRATEGY, RECALL_ADAPTIVE_STRATEGY)

DEFAULT_COMPRESS_STRATEGY = RECALL_ADAPTIVE_STRATEGY
DEFAULT_T_DOC = 0.04
DEFAULT_MIN_DELTA = 0.01
DEFAULT_HARD_GATE = False
DEFAULT_RECALL_MIN_KEEP_RATIO = 0.20
DEFAULT_RECALL_MAX_KEEP_RATIO = 0.50
DEFAULT_RECALL_MIN_KEEP = 1


def _as_float(value: Any) -> float:
    """Convert scalar-ish model outputs to a plain float."""
    array = np.asarray(value, dtype=np.float32)
    return float(array.reshape(-1)[0])


def _prediction_length(deltas: Dict[int, float]) -> int:
    """Return output length for sentence-indexed delta maps."""
    if not deltas:
        return 0
    return max(deltas) + 1


def _positive_candidates(
    deltas: Dict[int, float],
    min_positive_delta: float,
) -> List[tuple[int, float]]:
    """Return positive sentence candidates sorted by descending delta."""
    return sorted(
        [
            (sent_idx, _as_float(delta))
            for sent_idx, delta in deltas.items()
            if _as_float(delta) > min_positive_delta
        ],
        key=lambda item: item[1],
        reverse=True,
    )


class InferenceStrategy:
    """Base class for sentence-selection strategies."""

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        raise NotImplementedError


class RecallAdaptiveThresholdStrategy(InferenceStrategy):
    """Recall-oriented positive-delta selector.

    The old largest-gap cutoff is brittle when amortized sentence deltas decay
    smoothly. This selector keeps sentences above a meaningful delta floor,
    guarantees a small top-positive fallback for recall, and caps retention so
    compression does not drift too far upward.
    """

    def __init__(
        self,
        min_delta_threshold: float = DEFAULT_MIN_DELTA,
        min_keep_ratio: float = DEFAULT_RECALL_MIN_KEEP_RATIO,
        max_keep_ratio: float = DEFAULT_RECALL_MAX_KEEP_RATIO,
        min_keep: int = DEFAULT_RECALL_MIN_KEEP,
    ):
        if min_delta_threshold < 0:
            raise ValueError("min_delta_threshold must be non-negative.")
        if min_keep_ratio < 0:
            raise ValueError("min_keep_ratio must be non-negative.")
        if max_keep_ratio <= 0:
            raise ValueError("max_keep_ratio must be positive.")
        if max_keep_ratio < min_keep_ratio:
            raise ValueError("max_keep_ratio must be >= min_keep_ratio.")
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
        **kwargs: Any,
    ) -> List[str]:
        n_sentences = _prediction_length(deltas)
        predictions = ["no"] * n_sentences
        if not deltas:
            return predictions

        positive_candidates = _positive_candidates(deltas, min_positive_delta)
        if not positive_candidates:
            return predictions

        min_keep_count = max(
            self.min_keep,
            int(np.ceil(n_sentences * self.min_keep_ratio)),
        )
        min_keep_count = min(len(positive_candidates), min_keep_count)

        max_keep_count = max(
            min_keep_count,
            int(np.ceil(n_sentences * self.max_keep_ratio)),
        )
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


class AdaptiveThresholdStrategy(InferenceStrategy):
    """Legacy largest-gap threshold selector.

    Kept for reproducibility of older validation runs. New end-to-end runs
    should prefer :class:`RecallAdaptiveThresholdStrategy`.
    """

    def __init__(
        self,
        min_delta_threshold: float = 0.0,
        use_gap_detection: bool = True,
    ):
        self.min_delta_threshold = min_delta_threshold
        self.use_gap_detection = use_gap_detection

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        n_sentences = _prediction_length(deltas)
        predictions = ["no"] * n_sentences
        positive_candidates = _positive_candidates(deltas, min_positive_delta)
        if not positive_candidates:
            return predictions

        positive_deltas = [delta for _, delta in positive_candidates]
        threshold = max(self.min_delta_threshold, min_positive_delta)
        if self.use_gap_detection and len(positive_deltas) > 1:
            sorted_deltas = sorted(positive_deltas, reverse=True)
            gaps = [
                sorted_deltas[i] - sorted_deltas[i + 1]
                for i in range(len(sorted_deltas) - 1)
            ]
            if gaps:
                max_gap_idx = int(np.argmax(gaps))
                threshold = max(
                    sorted_deltas[max_gap_idx + 1],
                    self.min_delta_threshold,
                    min_positive_delta,
                )

        for sent_idx, delta in deltas.items():
            if _as_float(delta) >= threshold and _as_float(delta) > min_positive_delta:
                predictions[sent_idx] = "yes"
        return predictions


class DocFirstInferenceStrategy(InferenceStrategy):
    """Document gate followed by a sentence selector.

    When `hard_gate` is false, a low document score can be rescued if the best
    sentence delta covers the logit shortfall to `T_doc`.
    """

    def __init__(
        self,
        base_strategy: InferenceStrategy,
        T_doc: float = DEFAULT_T_DOC,
        hard_gate: bool = DEFAULT_HARD_GATE,
    ):
        self.base_strategy = base_strategy
        self.T_doc = T_doc
        self.hard_gate = hard_gate
        self.logit_T_doc = self._logit(T_doc)

    @staticmethod
    def _sigmoid(x: float) -> float:
        return float(1 / (1 + np.exp(-x)))

    @staticmethod
    def _logit(p: float, epsilon: float = 1e-7) -> float:
        clipped = np.clip(p, epsilon, 1 - epsilon)
        return float(np.log(clipped / (1 - clipped)))

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        p0: float,
        min_positive_delta: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        n_sentences = _prediction_length(deltas)
        if not deltas:
            return ["no"] * n_sentences

        doc_logit = _as_float(p0)
        doc_score_is_high = self._sigmoid(doc_logit) >= self.T_doc
        has_strong_delta_signal = False

        if not self.hard_gate and not doc_score_is_high:
            logit_shortfall = self.logit_T_doc - doc_logit
            if logit_shortfall > 0:
                max_delta = max(_as_float(delta) for delta in deltas.values())
                has_strong_delta_signal = max_delta >= logit_shortfall

        if not doc_score_is_high and not has_strong_delta_signal:
            return ["no"] * n_sentences

        if isinstance(self.base_strategy, NormAbsAdaptiveThreshStrategy):
            return self.base_strategy.predict_critical_sentences(
                deltas,
                doc_logit,
                min_positive_delta=min_positive_delta,
                **kwargs,
            )
        return self.base_strategy.predict_critical_sentences(
            deltas,
            min_positive_delta=min_positive_delta,
            **kwargs,
        )


def build_sentence_strategy(
    strategy_name: str = DEFAULT_COMPRESS_STRATEGY,
    min_delta_threshold: float = DEFAULT_MIN_DELTA,
    recall_min_keep_ratio: float = DEFAULT_RECALL_MIN_KEEP_RATIO,
    recall_max_keep_ratio: float = DEFAULT_RECALL_MAX_KEEP_RATIO,
    recall_min_keep: int = DEFAULT_RECALL_MIN_KEEP,
) -> InferenceStrategy:
    """Build the sentence-level selector by name."""
    if strategy_name == LEGACY_ADAPTIVE_STRATEGY:
        return AdaptiveThresholdStrategy(min_delta_threshold=min_delta_threshold)
    if strategy_name == RECALL_ADAPTIVE_STRATEGY:
        return RecallAdaptiveThresholdStrategy(
            min_delta_threshold=min_delta_threshold,
            min_keep_ratio=recall_min_keep_ratio,
            max_keep_ratio=recall_max_keep_ratio,
            min_keep=recall_min_keep,
        )
    raise ValueError(
        f"Unknown compression strategy: {strategy_name}. "
        f"Available: {', '.join(STRATEGY_CHOICES)}."
    )


def build_doc_first_strategy(
    strategy_name: str = DEFAULT_COMPRESS_STRATEGY,
    t_doc: float = DEFAULT_T_DOC,
    min_delta_threshold: float = DEFAULT_MIN_DELTA,
    hard_gate: bool = DEFAULT_HARD_GATE,
    recall_min_keep_ratio: float = DEFAULT_RECALL_MIN_KEEP_RATIO,
    recall_max_keep_ratio: float = DEFAULT_RECALL_MAX_KEEP_RATIO,
    recall_min_keep: int = DEFAULT_RECALL_MIN_KEEP,
) -> DocFirstInferenceStrategy:
    """Build the finalized two-stage compressor inference strategy."""
    return DocFirstInferenceStrategy(
        base_strategy=build_sentence_strategy(
            strategy_name=strategy_name,
            min_delta_threshold=min_delta_threshold,
            recall_min_keep_ratio=recall_min_keep_ratio,
            recall_max_keep_ratio=recall_max_keep_ratio,
            recall_min_keep=recall_min_keep,
        ),
        T_doc=t_doc,
        hard_gate=hard_gate,
    )


class LogisticRegressionStrategy(InferenceStrategy):
    """Legacy logistic regression selector over simple delta features."""

    def __init__(self, lr_coefs: np.ndarray):
        self.coefs = lr_coefs.astype(np.float32)

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        n_sentences = _prediction_length(deltas)
        predictions = ["no"] * n_sentences
        if not deltas:
            return predictions

        items = sorted(deltas.items())
        vals = np.array([_as_float(delta) for _, delta in items], dtype=np.float32)
        max_abs = np.max(np.abs(vals)) + 1e-9
        ranks = np.argsort(-vals).argsort() / max(len(vals) - 1, 1)

        feats = np.stack([vals, vals / max_abs, ranks], axis=1)
        bias = self.coefs[3] if self.coefs.shape[0] == 4 else 0.0
        logits = feats @ self.coefs[:3] + bias
        probs = 1 / (1 + np.exp(-logits))

        for (sent_idx, _), prob in zip(items, probs):
            if prob >= 0.5:
                predictions[sent_idx] = "yes"
        return predictions


class NormAbsAdaptiveThreshStrategy(InferenceStrategy):
    """Legacy adaptive threshold using deltas normalized by abs(p0)."""

    def __init__(
        self,
        min_delta_threshold: float = 0.0,
        use_gap_detection: bool = True,
        epsilon: float = 1e-6,
    ):
        self.min_delta_threshold = min_delta_threshold
        self.use_gap_detection = use_gap_detection
        self.epsilon = epsilon

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        p0: float,
        min_positive_delta: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        doc_logit = _as_float(p0)
        norm_deltas = {
            sent_idx: _as_float(delta) / (abs(doc_logit) + self.epsilon)
            for sent_idx, delta in deltas.items()
        }
        return AdaptiveThresholdStrategy(
            min_delta_threshold=self.min_delta_threshold,
            use_gap_detection=self.use_gap_detection,
        ).predict_critical_sentences(
            norm_deltas,
            min_positive_delta=min_positive_delta,
            **kwargs,
        )


class MarginBasedStrategy(InferenceStrategy):
    """Legacy selector based on fixed margin thresholds."""

    def __init__(self, m1: float = 0.5, m2: float = 0.3, m3: float = 0.1):
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        **kwargs: Any,
    ) -> List[str]:
        n_sentences = _prediction_length(deltas)
        predictions = ["no"] * n_sentences
        if not deltas:
            return predictions

        primary_threshold = max(self.m2, min_positive_delta)
        exceeds_primary = sum(
            1 for delta in deltas.values() if _as_float(delta) >= primary_threshold
        )

        if exceeds_primary > 0:
            for sent_idx, delta in deltas.items():
                if _as_float(delta) >= primary_threshold:
                    predictions[sent_idx] = "yes"
            return predictions

        fallback_threshold = max(primary_threshold / 2, min_positive_delta)
        candidates = [
            (sent_idx, _as_float(delta))
            for sent_idx, delta in deltas.items()
            if _as_float(delta) >= fallback_threshold
        ]
        if len(candidates) > n_sentences * 0.1:
            keep_count = max(1, int(n_sentences * 0.06))
            candidates = sorted(
                candidates,
                key=lambda item: item[1],
                reverse=True,
            )[:keep_count]

        for sent_idx, _ in candidates:
            predictions[sent_idx] = "yes"
        return predictions


class BaseInferenceStrategy:
    """Legacy/eval base class for context-aware strategy experiments."""

    def __init__(self):
        self.statistics = defaultdict(list)

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        context_info: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[str]:
        raise NotImplementedError

    def get_delta_statistics(self, deltas: Dict[int, float]) -> Dict[str, float]:
        if not deltas:
            return {}

        values = np.array([_as_float(delta) for delta in deltas.values()], dtype=np.float32)
        positive_values = values[values > 0]
        stats = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "q75": float(np.percentile(values, 75)),
            "q90": float(np.percentile(values, 90)),
            "q95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
            "min": float(np.min(values)),
            "positive_ratio": float(len(positive_values) / len(values)),
        }

        if len(positive_values) > 0:
            stats.update(
                {
                    "positive_mean": float(np.mean(positive_values)),
                    "positive_std": float(np.std(positive_values)),
                    "positive_median": float(np.median(positive_values)),
                }
            )
        return stats


class LossAwareStrategy(BaseInferenceStrategy):
    """Legacy/eval strategy that mirrors training-loss margin ideas."""

    def __init__(
        self,
        m1: float = 0.5,
        m2: float = 0.3,
        m3: float = 0.1,
        adaptive_margins: bool = True,
        confidence_threshold: float = 0.7,
    ):
        super().__init__()
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.adaptive_margins = adaptive_margins
        self.confidence_threshold = confidence_threshold

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        context_info: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[str]:
        n_sentences = _prediction_length(deltas)
        predictions = ["no"] * n_sentences
        if not deltas:
            return predictions

        stats = self.get_delta_statistics(deltas)
        effective_m2 = self.m2
        effective_m3 = self.m3

        if self.adaptive_margins and stats:
            if stats.get("positive_std", 0.0) > 0.1:
                effective_m2 = max(self.m2 * 0.8, stats.get("positive_median", self.m2))
            elif stats.get("positive_ratio", 0.0) < 0.3:
                effective_m2 = self.m2 * 0.7

            negative_deltas = [
                _as_float(delta) for delta in deltas.values() if _as_float(delta) <= 0
            ]
            if negative_deltas and abs(np.mean(negative_deltas)) > self.m3:
                effective_m3 = float(abs(np.mean(negative_deltas)) * 0.8)

        candidates = []
        for sent_idx, raw_delta in deltas.items():
            delta = _as_float(raw_delta)
            confidence_score = 0.0

            if delta >= effective_m2:
                confidence_score += 0.4
            elif delta > min_positive_delta:
                confidence_score += 0.2 * (delta / effective_m2)

            other_deltas = [
                _as_float(other_delta)
                for other_idx, other_delta in deltas.items()
                if other_idx != sent_idx
            ]
            if other_deltas:
                ranking_advantage = sum(
                    1 for other_delta in other_deltas if delta - other_delta >= self.m1
                )
                confidence_score += 0.3 * (ranking_advantage / len(other_deltas))

            if stats.get("max", 0.0) > 0:
                confidence_score += 0.3 * (delta / stats["max"])

            candidates.append((sent_idx, delta, confidence_score))

        candidates.sort(key=lambda item: item[2], reverse=True)
        selected = [
            (sent_idx, delta)
            for sent_idx, delta, confidence in candidates
            if confidence >= self.confidence_threshold
        ]

        if not selected and candidates:
            top_sent_idx, top_delta, _ = candidates[0]
            if top_delta > max(min_positive_delta, effective_m2 * 0.5):
                selected = [(top_sent_idx, top_delta)]

        max_selections = max(1, int(n_sentences * 0.4))
        if len(selected) > max_selections:
            selected = sorted(selected, key=lambda item: item[1], reverse=True)[:max_selections]

        for sent_idx, _ in selected:
            predictions[sent_idx] = "yes"
        return predictions


class DynamicThresholdStrategy(BaseInferenceStrategy):
    """Legacy/eval strategy with a threshold adapted per example."""

    def __init__(self, base_threshold: float = 0.2, sensitivity: float = 1.0):
        super().__init__()
        self.base_threshold = base_threshold
        self.sensitivity = sensitivity

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        context_info: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[str]:
        n_sentences = _prediction_length(deltas)
        predictions = ["no"] * n_sentences
        if not deltas:
            return predictions

        stats = self.get_delta_statistics(deltas)
        dynamic_threshold = self.base_threshold

        if n_sentences > 10:
            dynamic_threshold *= 0.8
        elif n_sentences < 5:
            dynamic_threshold *= 1.2

        if stats.get("positive_ratio", 0.0) < 0.2:
            dynamic_threshold *= 0.7
        elif stats.get("positive_ratio", 0.0) > 0.6:
            dynamic_threshold *= 1.3

        if stats.get("std", 0.0) > 0.3:
            dynamic_threshold = max(dynamic_threshold, stats.get("median", dynamic_threshold))

        dynamic_threshold *= 2.0 - self.sensitivity
        dynamic_threshold = max(dynamic_threshold, min_positive_delta)

        positive_deltas = sorted(
            [_as_float(delta) for delta in deltas.values() if _as_float(delta) > min_positive_delta],
            reverse=True,
        )
        if len(positive_deltas) > 1:
            gaps = [
                positive_deltas[i] - positive_deltas[i + 1]
                for i in range(len(positive_deltas) - 1)
            ]
            if gaps:
                max_gap_idx = int(np.argmax(gaps))
                if gaps[max_gap_idx] > 0.1:
                    dynamic_threshold = max(dynamic_threshold, positive_deltas[max_gap_idx + 1])

        for sent_idx, delta in deltas.items():
            if _as_float(delta) >= dynamic_threshold:
                predictions[sent_idx] = "yes"
        return predictions


class HierarchicalStrategy(BaseInferenceStrategy):
    """Legacy/eval strategy: coarse filtering then fine percentile selection."""

    def __init__(
        self,
        coarse_threshold: float = 0.1,
        fine_percentile: float = 80.0,
        max_selection_ratio: float = 0.3,
    ):
        super().__init__()
        self.coarse_threshold = coarse_threshold
        self.fine_percentile = fine_percentile
        self.max_selection_ratio = max_selection_ratio

    def predict_critical_sentences(
        self,
        deltas: Dict[int, float],
        min_positive_delta: float = 0.0,
        context_info: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[str]:
        n_sentences = _prediction_length(deltas)
        predictions = ["no"] * n_sentences
        if not deltas:
            return predictions

        effective_coarse_threshold = max(self.coarse_threshold, min_positive_delta)
        coarse_candidates = {
            sent_idx: _as_float(delta)
            for sent_idx, delta in deltas.items()
            if _as_float(delta) >= effective_coarse_threshold
        }
        if not coarse_candidates:
            return predictions

        fine_threshold = np.percentile(list(coarse_candidates.values()), self.fine_percentile)
        fine_threshold = max(fine_threshold, effective_coarse_threshold)
        max_selections = max(1, int(n_sentences * self.max_selection_ratio))
        fine_candidates = [
            (sent_idx, delta)
            for sent_idx, delta in coarse_candidates.items()
            if delta >= fine_threshold
        ]
        fine_candidates.sort(key=lambda item: item[1], reverse=True)

        for sent_idx, _ in fine_candidates[:max_selections]:
            predictions[sent_idx] = "yes"
        return predictions


def run_enhanced_inference(
    data_examples: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    strategy: str = "loss_aware",
    min_positive_delta: float = 0.0,
    **strategy_kwargs: Any,
) -> List[Dict[str, Any]]:
    """Legacy/eval batched inference helper for strategy experiments."""
    strategy_map = {
        "loss_aware": LossAwareStrategy,
        "dynamic": DynamicThresholdStrategy,
        "hierarchical": HierarchicalStrategy,
    }
    if strategy not in strategy_map:
        raise ValueError(f"Unknown strategy: {strategy}. Available: {list(strategy_map)}")

    inference_strategy = strategy_map[strategy](**strategy_kwargs)
    model.eval()
    model.to(device)

    if getattr(model, "model_variant", "legacy") == "amortized":
        return _run_enhanced_amortized_inference(
            data_examples=data_examples,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            inference_strategy=inference_strategy,
            min_positive_delta=min_positive_delta,
            strategy_kwargs=strategy_kwargs,
        )

    return _run_enhanced_legacy_inference(
        data_examples=data_examples,
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=max_length,
        inference_strategy=inference_strategy,
        min_positive_delta=min_positive_delta,
        strategy_kwargs=strategy_kwargs,
    )


def _run_enhanced_amortized_inference(
    data_examples: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    inference_strategy: BaseInferenceStrategy,
    min_positive_delta: float,
    strategy_kwargs: Dict[str, Any],
) -> List[Dict[str, Any]]:
    batch_examples = []
    for example_index, data_example in enumerate(data_examples):
        sentences_data = data_example.get("sentences", [])
        batch_examples.append(
            {
                "example_id": example_index,
                "question": data_example["question"],
                "title": resolve_example_title(data_example),
                "full_context": data_example["full_context"],
                "sentence_texts": [sentence["sentence"] for sentence in sentences_data],
                "sentence_count": len(sentences_data),
                "labels": [
                    1 if "yes" in sentence.get("label", "").lower() else 0
                    for sentence in sentences_data
                ],
            }
        )

    student_batch = build_amortized_student_batch(
        batch_of_examples=batch_examples,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    with torch.inference_mode():
        use_bfloat16 = device.type == "cuda"
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bfloat16,
        ):
            outputs = model(
                input_ids=student_batch["input_ids"].to(device),
                attention_mask=student_batch["attention_mask"].to(device),
                sentence_token_mask=student_batch["sentence_token_mask"].to(device),
            )

    chunk_logits = outputs["chunk_logits"].detach().cpu()
    sentence_deltas = outputs["sentence_deltas"].detach().cpu()
    sentence_valid_mask = outputs["sentence_valid_mask"].detach().cpu()

    processed_examples = []
    for example_index, data_example in enumerate(data_examples):
        out_example = data_example.copy()
        sentences_data = out_example.get("sentences", [])
        n_sentences = len(sentences_data)
        if n_sentences == 0:
            out_example["sentences"] = []
            processed_examples.append(out_example)
            continue

        context_info = {
            "n_sentences": n_sentences,
            "example_index": example_index,
            "question_length": len(data_example["question"].split()),
            "context_length": len(data_example["full_context"].split()),
            "chunk_logit": float(chunk_logits[example_index].item()),
        }
        valid_sentence_indices = [
            sent_idx
            for sent_idx in range(n_sentences)
            if sentence_valid_mask[example_index, sent_idx].item()
        ]
        predicted_labels = ["no"] * n_sentences
        if valid_sentence_indices:
            dense_deltas = {
                dense_idx: float(sentence_deltas[example_index, original_idx].item())
                for dense_idx, original_idx in enumerate(valid_sentence_indices)
            }
            dense_predictions = inference_strategy.predict_critical_sentences(
                dense_deltas,
                min_positive_delta=min_positive_delta,
                context_info=context_info,
                **strategy_kwargs,
            )
            for dense_idx, original_idx in enumerate(valid_sentence_indices):
                if dense_idx < len(dense_predictions):
                    predicted_labels[original_idx] = dense_predictions[dense_idx]

        out_example["sentences"] = [
            {**sentence, "predicted": predicted_labels[sent_idx]}
            for sent_idx, sentence in enumerate(sentences_data)
        ]
        processed_examples.append(out_example)

    return processed_examples


def _run_enhanced_legacy_inference(
    data_examples: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    inference_strategy: BaseInferenceStrategy,
    min_positive_delta: float,
    strategy_kwargs: Dict[str, Any],
) -> List[Dict[str, Any]]:
    all_texts_to_tokenize: List[Tuple[str, str]] = []
    batch_map: List[Tuple[int, int]] = []

    for example_index, data_example in enumerate(data_examples):
        question = data_example["question"]
        title = resolve_example_title(data_example)
        full_context = data_example["full_context"]
        sentence_texts = [
            sentence["sentence"] for sentence in data_example.get("sentences", [])
        ]

        all_texts_to_tokenize.append(
            (question, build_title_context_text(title, full_context, tokenizer=tokenizer)[0])
        )
        batch_map.append((example_index, 0))

        for sent_idx, sentence_to_remove in enumerate(sentence_texts):
            start_index = full_context.find(sentence_to_remove)
            if start_index != -1:
                context_minus_sentence = (
                    full_context[:start_index]
                    + full_context[start_index + len(sentence_to_remove) :]
                ).strip()
            else:
                context_minus_sentence = " ".join(
                    sentence
                    for idx, sentence in enumerate(sentence_texts)
                    if idx != sent_idx
                ).strip()
            context_for_score = context_minus_sentence if context_minus_sentence else full_context
            all_texts_to_tokenize.append(
                (question, build_title_context_text(title, context_for_score, tokenizer=tokenizer)[0])
            )
            batch_map.append((example_index, sent_idx + 1))

    output_scores: Dict[Tuple[int, int], float] = {}
    if all_texts_to_tokenize:
        tokenized_inputs = tokenizer(
            all_texts_to_tokenize,
            padding="longest",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids_all = tokenized_inputs["input_ids"]
        attention_all = tokenized_inputs["attention_mask"]
        score_batches = []
        use_bfloat16 = device.type == "cuda"

        with torch.inference_mode():
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bfloat16,
            ):
                for offset in range(0, input_ids_all.size(0), 48):
                    ids = input_ids_all[offset : offset + 48].to(device)
                    mask = attention_all[offset : offset + 48].to(device)
                    scores = model(input_ids=ids, attention_mask=mask)[0]
                    score_batches.append(scores.cpu())

        batched_scores = torch.cat(score_batches, dim=0)
        for row_idx, score in enumerate(batched_scores.tolist()):
            example_index, context_type = batch_map[row_idx]
            output_scores[(example_index, context_type)] = _as_float(score)

    processed_examples = []
    for example_index, data_example in enumerate(data_examples):
        out_example = data_example.copy()
        sentences_data = out_example.get("sentences", [])
        n_sentences = len(sentences_data)
        if n_sentences == 0:
            out_example["sentences"] = []
            processed_examples.append(out_example)
            continue

        full_score = output_scores.get((example_index, 0))
        deltas = {}
        if full_score is not None:
            for sent_idx in range(n_sentences):
                removed_score = output_scores.get((example_index, sent_idx + 1))
                if removed_score is None:
                    print(f"Warning: Could not get scores for example index {example_index}")
                    deltas = {}
                    break
                deltas[sent_idx] = full_score - removed_score

        context_info = {
            "n_sentences": n_sentences,
            "example_index": example_index,
            "question_length": len(data_example["question"].split()),
            "context_length": len(data_example["full_context"].split()),
        }
        predicted_labels = (
            inference_strategy.predict_critical_sentences(
                deltas,
                min_positive_delta,
                context_info,
                **strategy_kwargs,
            )
            if deltas
            else ["no"] * n_sentences
        )
        out_example["sentences"] = [
            {
                **sentence,
                "predicted": predicted_labels[sent_idx]
                if sent_idx < len(predicted_labels)
                else "no",
            }
            for sent_idx, sentence in enumerate(sentences_data)
        ]
        processed_examples.append(out_example)

    return processed_examples


def run_loss_aware_inference(
    data_examples: List[Dict[str, Any]],
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_length: int,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Run legacy/eval inference with the loss-aware strategy."""
    return run_enhanced_inference(
        data_examples,
        model,
        tokenizer,
        device,
        max_length,
        strategy="loss_aware",
        **kwargs,
    )


__all__ = [
    "AdaptiveThresholdStrategy",
    "BaseInferenceStrategy",
    "DEFAULT_COMPRESS_STRATEGY",
    "DEFAULT_HARD_GATE",
    "DEFAULT_MIN_DELTA",
    "DEFAULT_RECALL_MAX_KEEP_RATIO",
    "DEFAULT_RECALL_MIN_KEEP",
    "DEFAULT_RECALL_MIN_KEEP_RATIO",
    "DEFAULT_T_DOC",
    "DocFirstInferenceStrategy",
    "DynamicThresholdStrategy",
    "HierarchicalStrategy",
    "InferenceStrategy",
    "LEGACY_ADAPTIVE_STRATEGY",
    "LogisticRegressionStrategy",
    "LossAwareStrategy",
    "MarginBasedStrategy",
    "NormAbsAdaptiveThreshStrategy",
    "RECALL_ADAPTIVE_STRATEGY",
    "RecallAdaptiveThresholdStrategy",
    "STRATEGY_CHOICES",
    "build_doc_first_strategy",
    "build_sentence_strategy",
    "run_enhanced_inference",
    "run_loss_aware_inference",
]

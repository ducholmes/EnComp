"""Sentence selection for the marginal model and its independent BCE ablation."""

import math

DEFAULT_T_DOC = 0.12
DEFAULT_MIN_DELTA = 0.01
DEFAULT_MAX_KEEP_RATIO = 0.4
DEFAULT_SENTENCE_THRESHOLD = 0.5
DEFAULT_BINARY_MAX_KEEP_RATIO = 1.0


class PaperThresholdStrategy:
    def __init__(
        self,
        min_delta_threshold=DEFAULT_MIN_DELTA,
        max_keep_ratio=DEFAULT_MAX_KEEP_RATIO,
    ):
        if not math.isfinite(min_delta_threshold) or min_delta_threshold < 0:
            raise ValueError("min_delta_threshold must be finite and nonnegative")
        if not 0 < max_keep_ratio <= 1:
            raise ValueError("max_keep_ratio must be in (0, 1]")
        self.min_delta_threshold = min_delta_threshold
        self.max_keep_ratio = max_keep_ratio

    def predict_critical_sentences(self, deltas, min_positive_delta=0.0, **kwargs):
        labels = ["no"] * (max(deltas) + 1 if deltas else 0)
        threshold = max(0.0, self.min_delta_threshold, min_positive_delta)
        if any(not math.isfinite(float(value)) for value in deltas.values()):
            raise ValueError("Nonfinite sentence scores")
        ranked = sorted(deltas, key=lambda index: (-float(deltas[index]), index))
        budget = math.ceil(len(deltas) * self.max_keep_ratio)
        for index in [i for i in ranked if float(deltas[i]) > threshold][:budget]:
            labels[index] = "yes"
        return labels


class DocFirstInferenceStrategy:
    """Section 3.3: a hard probability gate, followed by sentence selection."""

    def __init__(self, base_strategy, T_doc=DEFAULT_T_DOC):
        if not 0 < T_doc < 1:
            raise ValueError("T_doc must be in (0, 1)")
        self.base_strategy = base_strategy
        self.T_doc = T_doc
        self.logit_threshold = math.log(T_doc / (1 - T_doc))

    def predict_critical_sentences(self, deltas, p0, **kwargs):
        if not math.isfinite(float(p0)):
            raise ValueError("Nonfinite document score")
        if float(p0) < self.logit_threshold:
            return ["no"] * (max(deltas) + 1 if deltas else 0)
        return self.base_strategy.predict_critical_sentences(deltas, **kwargs)


def build_doc_first_strategy(
    t_doc=DEFAULT_T_DOC,
    min_delta_threshold=DEFAULT_MIN_DELTA,
    max_keep_ratio=DEFAULT_MAX_KEEP_RATIO,
):
    return DocFirstInferenceStrategy(
        PaperThresholdStrategy(min_delta_threshold, max_keep_ratio), t_doc
    )


class BinaryThresholdStrategy:
    """Independent sentence probabilities for the BCE ablation; no document gate."""

    def __init__(
        self,
        threshold=DEFAULT_SENTENCE_THRESHOLD,
        max_keep_ratio=DEFAULT_BINARY_MAX_KEEP_RATIO,
        min_keep=0,
    ):
        if not 0 < threshold < 1 or not 0 < max_keep_ratio <= 1:
            raise ValueError("Invalid binary threshold or retention ratio")
        if not isinstance(min_keep, int) or min_keep < 0:
            raise ValueError("min_keep must be a nonnegative integer")
        self.threshold = threshold
        self.logit_threshold = math.log(threshold / (1 - threshold))
        self.max_keep_ratio = max_keep_ratio
        self.min_keep = min_keep

    def predict_critical_sentences(self, deltas, **kwargs):
        labels = ["no"] * (max(deltas) + 1 if deltas else 0)
        if any(not math.isfinite(float(value)) for value in deltas.values()):
            raise ValueError("Nonfinite binary logits")
        ranked = sorted(deltas, key=lambda index: (-float(deltas[index]), index))
        passing = sum(float(deltas[i]) >= self.logit_threshold for i in ranked)
        budget = max(self.min_keep, math.ceil(len(deltas) * self.max_keep_ratio))
        keep = min(max(passing, self.min_keep), budget)
        for index in ranked[:keep]:
            labels[index] = "yes"
        return labels

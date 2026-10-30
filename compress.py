"""Single-pass query-aware extraction shared by JSON export and QA evaluation."""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from amortized_data import build_amortized_student_batch, resolve_example_title
from infer_m3 import (
    DEFAULT_BINARY_MAX_KEEP_RATIO,
    DEFAULT_MAX_KEEP_RATIO,
    DEFAULT_MIN_DELTA,
    DEFAULT_SENTENCE_THRESHOLD,
    DEFAULT_T_DOC,
    BinaryThresholdStrategy,
    build_doc_first_strategy,
)
from model3 import TextProbNet
from utils import get_nlp, join_compressed_sentences


def load_inference_settings(checkpoint):
    checkpoint = Path(checkpoint)
    config_path = checkpoint / "inference_config.json"
    if not config_path.exists():
        config_path = checkpoint / "binary_config.json"
        legacy = json.loads(config_path.read_text()) if config_path.exists() else {}
        # Historical binary configs also contain training/report metadata.
        return {
            key: legacy[key]
            for key in [
                "sentence_threshold",
                "min_keep",
                "max_keep_ratio",
                "max_length",
            ]
            if key in legacy
        }
    settings = json.loads(config_path.read_text()) if config_path.exists() else {}
    if "recall_max_keep_ratio" in settings:
        settings["max_keep_ratio"] = settings.pop("recall_max_keep_ratio")
    for obsolete in ["strategy_name", "hard_gate", "baseline_type"]:
        settings.pop(obsolete, None)
    return settings


class QueryAwareCompressor:
    @classmethod
    def from_pretrained(
        cls,
        checkpoint,
        device=None,
        spacy=None,
        attn_implementation="auto",
        **overrides,
    ):
        checkpoint = Path(checkpoint)
        settings = load_inference_settings(checkpoint)
        settings.update(overrides)
        device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
        model = TextProbNet.load_for_inference(checkpoint, device, attn_implementation)
        return cls(model, tokenizer, device=device, spacy=spacy, **settings)

    def __init__(
        self,
        model,
        tokenizer,
        t_doc=DEFAULT_T_DOC,
        min_delta_threshold=DEFAULT_MIN_DELTA,
        device=None,
        spacy=None,
        max_keep_ratio=None,
        max_length=3072,
        sentence_threshold=DEFAULT_SENTENCE_THRESHOLD,
        min_keep=0,
    ):
        if model.model_variant != "amortized":
            raise ValueError("Single-pass compression requires an amortized checkpoint")
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.tokenizer, self.max_length = tokenizer, max_length
        self.nlp = spacy if spacy is not None else get_nlp()
        self.objective = getattr(model, "training_objective", "marginal")
        if max_keep_ratio is None:
            max_keep_ratio = (
                DEFAULT_BINARY_MAX_KEEP_RATIO
                if self.objective == "binary"
                else DEFAULT_MAX_KEEP_RATIO
            )
        if self.objective != "binary" and min_keep:
            raise ValueError("min_keep is only supported for legacy binary checkpoints")
        self.inference_strategy = (
            BinaryThresholdStrategy(sentence_threshold, max_keep_ratio, min_keep)
            if self.objective == "binary"
            else build_doc_first_strategy(t_doc, min_delta_threshold, max_keep_ratio)
        )

    def settings(self):
        strategy = self.inference_strategy
        segmenter = getattr(self.nlp, "meta", {})
        settings = {
            "objective": self.objective,
            "max_length": self.max_length,
            "segmenter": {
                "lang": segmenter.get("lang"),
                "name": segmenter.get("name"),
                "version": segmenter.get("version"),
            },
            "attn_implementation": getattr(
                getattr(getattr(self.model, "bert", None), "config", None),
                "_attn_implementation",
                None,
            ),
        }
        if self.objective == "binary":
            settings.update(
                sentence_threshold=strategy.threshold,
                max_keep_ratio=strategy.max_keep_ratio,
                min_keep=strategy.min_keep,
            )
        else:
            settings.update(
                t_doc=strategy.T_doc,
                min_delta_threshold=strategy.base_strategy.min_delta_threshold,
                max_keep_ratio=strategy.base_strategy.max_keep_ratio,
            )
        return settings

    def compress(self, batch_data, infer_bs=24):
        if infer_bs <= 0:
            raise ValueError("infer_bs must be positive")
        results = [
            [
                {**paragraph, "text": "", "kept_sentence_indices": []}
                for paragraph in paragraphs
            ]
            for _, paragraphs in batch_data
        ]
        examples, metadata = [], []
        for query_index, (question, paragraphs) in enumerate(batch_data):
            for paragraph_index, paragraph in enumerate(paragraphs):
                sentences = [
                    s.text.strip()
                    for s in self.nlp(paragraph["text"]).sents
                    if s.text.strip()
                ]
                if not sentences:
                    continue
                examples.append(
                    {
                        "example_id": len(examples),
                        "question": question,
                        "title": resolve_example_title(paragraph),
                        "full_context": paragraph["text"],
                        "sentence_texts": sentences,
                        "sentence_count": len(sentences),
                        "labels": [0] * len(sentences),
                    }
                )
                metadata.append((query_index, paragraph_index, sentences, paragraph))
        with torch.inference_mode():
            for start in range(0, len(examples), infer_bs):
                batch = build_amortized_student_batch(
                    examples[start : start + infer_bs], self.tokenizer, self.max_length
                )
                amp = self.device.type == "cuda"
                dtype = (
                    torch.bfloat16
                    if amp and torch.cuda.is_bf16_supported()
                    else torch.float16
                )
                with torch.autocast(self.device.type, dtype=dtype, enabled=amp):
                    outputs = self.model(
                        batch["input_ids"].to(self.device),
                        batch["attention_mask"].to(self.device),
                        sentence_token_mask=batch["sentence_token_mask"].to(
                            self.device
                        ),
                    )
                doc_scores = outputs["chunk_logits"].float().cpu().tolist()
                scores, valid = (
                    outputs["sentence_deltas"].float().cpu(),
                    outputs["sentence_valid_mask"].cpu(),
                )
                for row, (
                    query_index,
                    paragraph_index,
                    sentences,
                    original,
                ) in enumerate(metadata[start : start + infer_bs]):
                    visible = [i for i in range(len(sentences)) if valid[row, i]]
                    predictions = self.inference_strategy.predict_critical_sentences(
                        {i: float(scores[row, i]) for i in visible}, p0=doc_scores[row]
                    )
                    kept = [i for i, label in enumerate(predictions) if label == "yes"]
                    results[query_index][paragraph_index] = {
                        **original,
                        "text": join_compressed_sentences(sentences, kept),
                        "kept_sentence_indices": kept,
                        "unscored_sentence_indices": [
                            i for i in range(len(sentences)) if i not in visible
                        ],
                        "chunk_logit": doc_scores[row],
                    }
        return results

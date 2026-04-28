from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from spacy.language import Language
from torch.amp import autocast
from tqdm import tqdm
from transformers import AutoTokenizer

from amortized_data import build_amortized_student_batch, resolve_example_title
from binary.common import (
    DEFAULT_MAX_KEEP_RATIO,
    DEFAULT_MIN_KEEP,
    DEFAULT_SENTENCE_THRESHOLD,
    read_binary_config,
    select_sentence_indices_from_logits,
)
from utils import join_compressed_sentences


MAX_LENGTH = 2048


class BinaryQueryAwareCompressor:
    """Naive direct sentence keep/reject compressor.

    This class intentionally does not use leave-one-out deltas or DocFirst
    thresholding. It treats TextProbNet's sentence head output as per-sentence
    binary logits and keeps sentences whose sigmoid probability clears a fixed
    threshold.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        device: torch.device,
        spacy: Language,
        sentence_threshold: float = DEFAULT_SENTENCE_THRESHOLD,
        min_keep: int = DEFAULT_MIN_KEEP,
        max_keep_ratio: float = DEFAULT_MAX_KEEP_RATIO,
        model_path: str | None = None,
        **_: object,
    ):
        if model_path is not None:
            binary_config = read_binary_config(model_path)
            sentence_threshold = float(binary_config.get("sentence_threshold", sentence_threshold))
            min_keep = int(binary_config.get("min_keep", min_keep))
            max_keep_ratio = float(binary_config.get("max_keep_ratio", max_keep_ratio))

        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.nlp = spacy
        self.sentence_threshold = sentence_threshold
        self.min_keep = min_keep
        self.max_keep_ratio = max_keep_ratio
        print(
            "BinaryQueryAwareCompressor initialized "
            f"(threshold={sentence_threshold}, min_keep={min_keep}, max_keep_ratio={max_keep_ratio})."
        )

    def compress(
        self,
        batch_data: List[Tuple[str, List[dict]]],
        infer_bs: int = 24,
    ) -> List[List[dict]]:
        if not batch_data:
            return []

        final_compressed_data = [[None for _ in paragraphs] for _, paragraphs in batch_data]
        inference_examples = []
        paragraph_metadata = []

        for batch_item_idx, (question, paragraphs) in enumerate(batch_data):
            for paragraph_idx, paragraph_data in enumerate(paragraphs):
                paragraph_text = paragraph_data["text"]
                doc = self.nlp(paragraph_text)
                sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

                if not sentences:
                    final_compressed_data[batch_item_idx][paragraph_idx] = {
                        **paragraph_data,
                        "text": "",
                        "kept_sentence_indices": [],
                    }
                    continue

                inference_examples.append(
                    {
                        "example_id": len(inference_examples),
                        "question": question,
                        "title": resolve_example_title(paragraph_data),
                        "full_context": paragraph_text,
                        "sentence_texts": sentences,
                        "sentence_count": len(sentences),
                        "labels": [0] * len(sentences),
                    }
                )
                paragraph_metadata.append((batch_item_idx, paragraph_idx, sentences, paragraph_data))

        if not inference_examples:
            return final_compressed_data

        student_batch = build_amortized_student_batch(
            batch_of_examples=inference_examples,
            tokenizer=self.tokenizer,
            max_length=MAX_LENGTH,
        )

        sentence_logit_batches = []
        sentence_valid_batches = []
        use_bfloat16 = self.device.type == "cuda"
        with torch.inference_mode():
            for i in tqdm(
                range(0, student_batch["input_ids"].size(0), infer_bs),
                desc="Binary inference",
                leave=False,
            ):
                ids = student_batch["input_ids"][i : i + infer_bs].to(self.device)
                mask = student_batch["attention_mask"][i : i + infer_bs].to(self.device)
                sentence_mask = student_batch["sentence_token_mask"][i : i + infer_bs].to(self.device)
                with autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                    outputs = self.model(
                        input_ids=ids,
                        attention_mask=mask,
                        sentence_token_mask=sentence_mask,
                    )
                sentence_logit_batches.append(outputs["sentence_deltas"].cpu().float())
                sentence_valid_batches.append(outputs["sentence_valid_mask"].cpu())

        sentence_logits = torch.cat(sentence_logit_batches, dim=0)
        sentence_valid_mask = torch.cat(sentence_valid_batches, dim=0)

        for row_idx, (batch_item_idx, paragraph_idx, sentences, paragraph_data) in enumerate(paragraph_metadata):
            valid_sentence_indices = [
                sent_idx
                for sent_idx in range(len(sentences))
                if sentence_valid_mask[row_idx, sent_idx].item()
            ]
            kept_sentence_indices = select_sentence_indices_from_logits(
                sentence_logits[row_idx],
                valid_sentence_indices,
                threshold=self.sentence_threshold,
                min_keep=self.min_keep,
                max_keep_ratio=self.max_keep_ratio,
            )

            final_compressed_data[batch_item_idx][paragraph_idx] = {
                **paragraph_data,
                "text": join_compressed_sentences(sentences, kept_sentence_indices),
                "kept_sentence_indices": kept_sentence_indices,
            }

        return final_compressed_data


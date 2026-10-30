import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


def parse_label(value: Any) -> int:
    """Accept explicit binary labels; never silently interpret missing labels."""
    if isinstance(value, bool) or isinstance(value, int) and value in (0, 1):
        return int(value)
    if isinstance(value, str) and value.strip().lower() in {"yes", "no", "0", "1"}:
        return int(value.strip().lower() in {"yes", "1"})
    raise ValueError(f"Expected a binary sentence label, got {value!r}")


class AmortizedSentImpSet(Dataset):
    """Dataset for the single-pass amortized leave-one-out model."""

    def __init__(self, data: List[Dict[str, Any]], label_tag: str = "label"):
        self.data = data
        self.label_tag = label_tag

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        example = self.data[idx]
        sentences_data = example.get("sentences", [])
        sentence_texts = [s_data["sentence"] for s_data in sentences_data]
        labels = []
        for sent_idx, s_data in enumerate(sentences_data):
            if self.label_tag not in s_data:
                raise KeyError(
                    f"Missing label field '{self.label_tag}' for example index {idx}, sentence index {sent_idx}."
                )
            labels.append(parse_label(s_data[self.label_tag]))

        return {
            "example_id": idx,
            "question": example["question"],
            "title": resolve_example_title(example),
            "full_context": example["full_context"],
            "sentence_texts": sentence_texts,
            "sentence_count": len(sentence_texts),
            "labels": labels,
        }


def normalize_title_value(title: Any) -> str:
    if title is None:
        return ""
    if isinstance(title, str):
        return title.strip()
    if isinstance(title, (list, tuple)):
        return "; ".join(str(item).strip() for item in title if str(item).strip())
    return str(title).strip()


def resolve_example_title(example: Dict[str, Any]) -> str:
    title = normalize_title_value(example.get("title"))
    if not title:
        title = normalize_title_value(example.get("titles"))
    return title


def build_title_context_text(
    title: Any,
    full_context: str,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
) -> Tuple[str, int]:
    """Return title-conditioned context text and the char offset of context tokens."""
    context_text = full_context or ""
    title_text = normalize_title_value(title)
    if not title_text:
        return context_text, 0

    sep_token = getattr(tokenizer, "sep_token", None) if tokenizer is not None else None
    separator = f" {sep_token} " if sep_token else "\n"
    prefix = f"{title_text}{separator}"
    return f"{prefix}{context_text}", len(prefix)


def find_sentence_spans(
    full_context: str, sentence_texts: Sequence[str]
) -> List[Optional[Tuple[int, int]]]:
    spans: List[Optional[Tuple[int, int]]] = []
    cursor = 0

    for sentence in sentence_texts:
        start = full_context.find(sentence, cursor)
        if start == -1:
            raise ValueError(
                f"Sentence is missing or out of order in full_context: {sentence!r}"
            )

        end = start + len(sentence)
        spans.append((start, end))
        cursor = end

    return spans


def remove_sentence_from_context(full_context, sentence_text, span):
    """Delete exactly this occurrence; preserve all other text and separators."""
    if span is None:
        raise ValueError("A matched sentence span is required for redaction")
    start, end = span
    if full_context[start:end] != sentence_text:
        raise ValueError("The redaction span does not match its sentence")
    return full_context[:start] + full_context[end:]


def _extract_sequence_ids(batch_encoding) -> List[Optional[int]]:
    if not getattr(batch_encoding, "encodings", None):
        raise ValueError("A fast tokenizer is required for amortized sentence masking.")
    return batch_encoding.encodings[0].sequence_ids


def _extract_offsets(batch_encoding) -> List[Tuple[int, int]]:
    if not getattr(batch_encoding, "encodings", None):
        raise ValueError("A fast tokenizer is required for amortized sentence masking.")
    return batch_encoding.encodings[0].offsets


def resolve_sentence_count(example: Dict[str, Any]) -> int:
    sentence_texts = example.get("sentence_texts")
    labels = example.get("labels")

    if sentence_texts is None:
        raise KeyError("Missing required field 'sentence_texts' in amortized example.")
    if labels is None:
        raise KeyError("Missing required field 'labels' in amortized example.")

    inferred_count = len(sentence_texts)
    label_count = len(labels)
    if label_count != inferred_count:
        raise ValueError(
            "Mismatch between amortized example sentence fields: "
            f"len(sentence_texts)={inferred_count}, len(labels)={label_count}."
        )

    sentence_count = example.get("sentence_count", inferred_count)
    if sentence_count != inferred_count:
        raise ValueError(
            "Invalid amortized example sentence_count: "
            f"sentence_count={sentence_count}, len(sentence_texts)={inferred_count}."
        )

    return inferred_count


def tokenize_amortized_example(
    question: str,
    full_context: str,
    sentence_texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    title: Any = "",
) -> Dict[str, Any]:
    if not tokenizer.is_fast:
        raise ValueError(
            "The amortized scorer requires a fast tokenizer with offset mappings."
        )

    sentence_spans = find_sentence_spans(full_context, sentence_texts)
    tokenized_context, context_char_offset = build_title_context_text(
        title=title,
        full_context=full_context,
        tokenizer=tokenizer,
    )
    batch_encoding = tokenizer(
        question,
        tokenized_context,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )

    sequence_ids = _extract_sequence_ids(batch_encoding)
    offsets = _extract_offsets(batch_encoding)

    input_ids = torch.tensor(batch_encoding["input_ids"], dtype=torch.long)
    attention_mask = torch.tensor(batch_encoding["attention_mask"], dtype=torch.long)
    token_type_ids = batch_encoding.get("token_type_ids")
    if token_type_ids is not None:
        token_type_ids = torch.tensor(token_type_ids, dtype=torch.long)

    seq_len = input_ids.size(0)
    n_sentences = len(sentence_texts)
    sentence_token_mask = torch.zeros((n_sentences, seq_len), dtype=torch.bool)

    context_token_indices = [
        token_idx
        for token_idx, (seq_id, (tok_start, tok_end)) in enumerate(
            zip(sequence_ids, offsets)
        )
        if seq_id == 1 and tok_end > tok_start
    ]
    max_visible_end = max((offsets[i][1] for i in context_token_indices), default=0)

    for sent_idx, span in enumerate(sentence_spans):
        if span is None:
            continue

        sent_start, sent_end = span
        sent_start += context_char_offset
        sent_end += context_char_offset
        # Do not return a whole sentence when the encoder only saw its prefix.
        if max_visible_end < sent_end:
            continue
        for token_idx in context_token_indices:
            tok_start, tok_end = offsets[token_idx]
            if tok_end > sent_start and tok_start < sent_end:
                sentence_token_mask[sent_idx, token_idx] = True

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "sentence_token_mask": sentence_token_mask,
        "sentence_spans": sentence_spans,
    }


def build_amortized_student_batch(
    batch_of_examples: List[Dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dict[str, Any]:
    if not batch_of_examples:
        return {
            "input_ids": torch.empty(0, dtype=torch.long),
            "attention_mask": torch.empty(0, dtype=torch.long),
            "sentence_token_mask": torch.empty(0, dtype=torch.bool),
            "sentence_exists_mask": torch.empty(0, dtype=torch.bool),
            "sentence_labels": torch.empty(0, dtype=torch.long),
            "doc_labels": torch.empty(0, dtype=torch.float32),
            "example_ids": torch.empty(0, dtype=torch.long),
            "sentence_counts": torch.empty(0, dtype=torch.long),
        }

    tokenized_examples = []
    max_seq_len = 0
    max_sentences = 0
    use_token_type_ids = False

    for example in batch_of_examples:
        sentence_count = resolve_sentence_count(example)
        tokenized = tokenize_amortized_example(
            question=example["question"],
            full_context=example["full_context"],
            sentence_texts=example["sentence_texts"],
            tokenizer=tokenizer,
            max_length=max_length,
            title=resolve_example_title(example),
        )
        labels_tensor = torch.tensor(example["labels"], dtype=torch.long)
        sentence_exists_mask = torch.ones(labels_tensor.size(0), dtype=torch.bool)

        tokenized_examples.append(
            {
                "example_id": example["example_id"],
                "sentence_count": sentence_count,
                "labels": labels_tensor,
                "doc_label": float(any(example["labels"])),
                "sentence_exists_mask": sentence_exists_mask,
                **tokenized,
            }
        )
        max_seq_len = max(max_seq_len, tokenized["input_ids"].size(0))
        max_sentences = max(max_sentences, labels_tensor.size(0))
        use_token_type_ids = (
            use_token_type_ids or tokenized["token_type_ids"] is not None
        )

    batch_size = len(tokenized_examples)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    input_ids = torch.full((batch_size, max_seq_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)
    sentence_token_mask = torch.zeros(
        (batch_size, max_sentences, max_seq_len), dtype=torch.bool
    )
    sentence_exists_mask = torch.zeros((batch_size, max_sentences), dtype=torch.bool)
    sentence_labels = torch.full((batch_size, max_sentences), -100, dtype=torch.long)
    doc_labels = torch.zeros(batch_size, dtype=torch.float32)
    example_ids = torch.zeros(batch_size, dtype=torch.long)
    sentence_counts = torch.zeros(batch_size, dtype=torch.long)

    token_type_ids = None
    if use_token_type_ids:
        token_type_ids = torch.zeros((batch_size, max_seq_len), dtype=torch.long)

    for row_idx, example in enumerate(tokenized_examples):
        seq_len = example["input_ids"].size(0)
        n_sentences = example["labels"].size(0)

        input_ids[row_idx, :seq_len] = example["input_ids"]
        attention_mask[row_idx, :seq_len] = example["attention_mask"]
        sentence_token_mask[row_idx, :n_sentences, :seq_len] = example[
            "sentence_token_mask"
        ]
        sentence_exists_mask[row_idx, :n_sentences] = example["sentence_exists_mask"]
        sentence_labels[row_idx, :n_sentences] = example["labels"]
        doc_labels[row_idx] = example["doc_label"]
        example_ids[row_idx] = example["example_id"]
        sentence_counts[row_idx] = example["sentence_count"]

        if token_type_ids is not None and example["token_type_ids"] is not None:
            token_type_ids[row_idx, :seq_len] = example["token_type_ids"]

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "sentence_token_mask": sentence_token_mask,
        "sentence_exists_mask": sentence_exists_mask,
        "sentence_labels": sentence_labels,
        "doc_labels": doc_labels,
        "example_ids": example_ids,
        "sentence_counts": sentence_counts,
    }
    if token_type_ids is not None:
        batch["token_type_ids"] = token_type_ids

    return batch


def build_teacher_variant_batch(
    batch_of_examples: List[Dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dict[str, Any]:
    teacher_texts = []
    teacher_origin_ids = []
    teacher_context_indices = []

    for example in batch_of_examples:
        question = example["question"]
        title = resolve_example_title(example)
        full_context = example["full_context"]
        sentence_texts = example["sentence_texts"]
        sentence_spans = find_sentence_spans(full_context, sentence_texts)

        teacher_texts.append(
            (
                question,
                build_title_context_text(title, full_context, tokenizer=tokenizer)[0],
            )
        )
        teacher_origin_ids.append(example["example_id"])
        teacher_context_indices.append(0)

        selected_indices = range(len(sentence_texts))

        for original_idx in selected_indices:
            sentence_text = sentence_texts[original_idx]
            redacted_context = remove_sentence_from_context(
                full_context=full_context,
                sentence_text=sentence_text,
                span=sentence_spans[original_idx]
                if original_idx < len(sentence_spans)
                else None,
            )

            # An empty redaction is meaningful for single-sentence passages.
            teacher_context = redacted_context
            teacher_texts.append(
                (
                    question,
                    build_title_context_text(
                        title, teacher_context, tokenizer=tokenizer
                    )[0],
                )
            )
            teacher_origin_ids.append(example["example_id"])
            teacher_context_indices.append(original_idx + 1)

    if not teacher_texts:
        return {
            "teacher_input_ids": torch.empty(0, dtype=torch.long),
            "teacher_attention_mask": torch.empty(0, dtype=torch.long),
            "teacher_origin_ids": torch.empty(0, dtype=torch.long),
            "teacher_context_indices": torch.empty(0, dtype=torch.long),
        }

    tokenized_batch = tokenizer(
        teacher_texts,
        padding="longest",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    teacher_batch = {
        "teacher_input_ids": tokenized_batch["input_ids"],
        "teacher_attention_mask": tokenized_batch["attention_mask"],
        "teacher_origin_ids": torch.tensor(teacher_origin_ids, dtype=torch.long),
        "teacher_context_indices": torch.tensor(
            teacher_context_indices, dtype=torch.long
        ),
    }
    if "token_type_ids" in tokenized_batch:
        teacher_batch["teacher_token_type_ids"] = tokenized_batch["token_type_ids"]

    return teacher_batch


def augment_example(example):
    """Apply nuisance augmentation once, before both student and LOO inputs.

    The 10% extra-deletion rate is the same for the two label classes in
    Appendix A.2. Delete only a noncritical sentence, then reindex the labels.
    Punctuation/boundary phrases are shared by every counterfactual of this P.
    This preserves the exact target z(P)-z(P without s_i).
    """
    sentences, labels = list(example["sentence_texts"]), list(example["labels"])
    text = example["full_context"]
    noncritical = [i for i, label in enumerate(labels) if label == 0]
    if len(sentences) > 1 and noncritical and random.random() < 0.1:
        removed = random.choice(noncritical)
        span = find_sentence_spans(text, sentences)[removed]
        text = remove_sentence_from_context(text, sentences[removed], span)
        sentences.pop(removed)
        labels.pop(removed)
    if random.random() < 0.2:
        text = random.choice([" ; ", " — ", " ... "]).join(sentences)
    if random.random() < 0.05:
        text = "Context: " + text + " End of context."
    return {
        **example,
        "full_context": text,
        "sentence_texts": sentences,
        "sentence_count": len(sentences),
        "labels": labels,
    }


def collate_fn_amortized_sent_imp(
    batch_of_examples, tokenizer, max_length, augment=False
):
    if augment:
        batch_of_examples = [augment_example(example) for example in batch_of_examples]
    student_batch = build_amortized_student_batch(
        batch_of_examples, tokenizer, max_length
    )
    teacher_batch = build_teacher_variant_batch(
        batch_of_examples, tokenizer, max_length
    )
    return {**student_batch, **teacher_batch}

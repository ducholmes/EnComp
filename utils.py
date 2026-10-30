import hashlib
import json
import platform
import random
import string
import subprocess
import unicodedata
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List, Union

import regex
import spacy
from tqdm import tqdm

try:
    import tiktoken
except ModuleNotFoundError:
    tiktoken = None


def load_spacy_pipeline(
    preferred_models: List[str] = None,
    exclude: List[str] = None,
    strict: bool = True,
):
    preferred_models = preferred_models or ["en_core_web_sm"]
    exclude = exclude or ["tagger", "parser", "ner", "lemmatizer", "tok2vec"]

    for model_name in preferred_models:
        try:
            model = spacy.load(model_name, exclude=exclude)
            if (
                "senter" not in model.pipe_names
                and "sentencizer" not in model.pipe_names
            ):
                try:
                    model.enable_pipe("senter")
                except Exception:
                    model.add_pipe("sentencizer")
            return model
        except OSError:
            continue

    if strict:
        raise OSError(
            f"Install the selected spaCy pipeline {preferred_models}: "
            "python -m spacy download en_core_web_sm"
        )
    warnings.warn(
        "Falling back to spacy.blank('en') because no English spaCy model is installed. "
        "Sentence splitting quality may be worse."
    )
    model = spacy.blank("en")
    if "sentencizer" not in model.pipe_names:
        model.add_pipe("sentencizer")
    return model


# Initialize segmentation and token-counting resources lazily.
nlp = None
COMPRESSION_TIMING_SCOPE = (
    "compress(): sentence segmentation, tokenization, model, selection; "
    "excludes retrieval preprocessing and reader formatting"
)


def get_nlp():
    global nlp
    if nlp is None:
        nlp = load_spacy_pipeline()
    return nlp


ENCODING = None


def normalize_answer(s: str) -> str:
    """Normalize answer using DPR-style normalization (improved from SQuAD)."""

    def remove_articles(text):
        return regex.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    def normalize_unicode(text):
        return unicodedata.normalize("NFD", text)

    return white_space_fix(remove_articles(remove_punc(lower(normalize_unicode(s)))))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Calculate F1 score between prediction and a single ground truth."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = (
        1.0 * num_same / len(prediction_tokens) if len(prediction_tokens) > 0 else 0
    )
    recall = (
        1.0 * num_same / len(ground_truth_tokens) if len(ground_truth_tokens) > 0 else 0
    )
    if precision + recall == 0:
        return 0
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    """Calculate exact match score between prediction and a single ground truth."""
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def multi_answer_em(prediction: str, ground_truths: Union[str, List[str]]) -> float:
    """Calculate EM score for multiple ground truths - returns max EM."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    return max((exact_match_score(prediction, gt) for gt in ground_truths), default=0.0)


def multi_answer_f1(prediction: str, ground_truths: Union[str, List[str]]) -> float:
    """Calculate F1 score for multiple ground truths - returns max F1."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    return max((f1_score(prediction, gt) for gt in ground_truths), default=0.0)


def evaluate_predictions(predictions: List[str], ground_truths: List[Any]) -> dict:
    """
    Evaluate a list of predictions against ground truths.

    Args:
        predictions: List of predicted answers
        ground_truths: List of ground truth answers (can be strings or lists of strings)

    Returns:
        Dictionary with evaluation metrics
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"Predictions ({len(predictions)}) and ground truths ({len(ground_truths)}) must have same length"
        )

    total_em = 0
    total_f1 = 0

    for pred, gt in zip(predictions, ground_truths):
        total_em += multi_answer_em(pred, gt)
        total_f1 += multi_answer_f1(pred, gt)

    count = len(predictions)

    return {
        "exact_match": total_em,
        "f1": total_f1,
        "count": count,
        "exact_match_percentage": 100.0 * total_em / count if count > 0 else 0,
        "f1_percentage": 100.0 * total_f1 / count if count > 0 else 0,
    }


def print_evaluation_results(results: dict, title: str = "EVALUATION RESULTS"):
    """Print evaluation results in a formatted way."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(f"Total Questions: {results['count']}")
    print(f"Exact Match: {results['exact_match_percentage']:.2f}%")
    print(f"F1 Score: {results['f1_percentage']:.2f}%")
    print("=" * 80)


def format_prompt(question, context, tokenizer=None, use_api=False):
    content = (
        f"Context information is: ```{context}```\n\n"
        "Given provided context (might not be sufficient for below query), answer the query without any explanation.\n"
        f"Query: `{question}`\nAnswer (in plain text):"
    )
    if use_api:
        return content
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate_batch(
    predictions: List[str], ground_truths: List[Any]
) -> Dict[str, float]:
    """Evaluate a batch of predictions."""
    results = evaluate_predictions(predictions, ground_truths)
    return {
        "exact_match": results["exact_match"],
        "f1": results["f1"],
        "count": results["count"],
    }


def find_overlap(first, second, minimum=11):
    if first in second:
        return second
    if second in first:
        return first
    for a, b in [(first, second), (second, first)]:
        for length in range(min(len(a), len(b)), minimum - 1, -1):
            if a[-length:] == b[:length]:
                return a + b[length:]
    return None


def preprocess_contexts(question_data, k, nlp_model=None):
    """Merge same-document overlaps (<=20 sentences), then adjacent short chunks.

    Preserve retriever order using the earliest contributing rank. Grouping only
    adjacent short chunks avoids moving evidence across intervening long chunks.
    """
    nlp_model = nlp_model if nlp_model is not None else get_nlp()
    if k <= 0:
        raise ValueError("k must be positive")
    merged = []
    for rank, source in enumerate(question_data["ctxs"][:k]):
        segment = {**source, "retrieval_rank": rank, "source_ranks": [rank]}
        segment.setdefault("title", "")
        for previous in merged:
            if segment["title"] != previous["title"]:
                continue
            text = find_overlap(previous["text"], segment["text"])
            if text is not None and len(list(nlp_model(text).sents)) <= 20:
                previous["text"] = text
                previous["source_ranks"].append(rank)
                previous["hasanswer"] = previous.get("hasanswer", False) or source.get(
                    "hasanswer", False
                )
                break
        else:
            merged.append(segment)
    grouped = []
    pending = None
    pending_count = 0
    for segment in merged:
        count = len(list(nlp_model(segment["text"]).sents))
        if count < 4:
            if pending is not None and pending_count + count <= 12:
                pending["text"] += "\n" + segment["text"]
                pending["source_ranks"].extend(segment["source_ranks"])
                pending["titles"] += [segment["title"]] if segment["title"] else []
                pending["title"] = "; ".join(dict.fromkeys(pending["titles"]))
                pending["hasanswer"] = pending.get("hasanswer", False) or segment.get(
                    "hasanswer", False
                )
                pending_count += count
                continue
            if pending is not None:
                grouped.append(pending)
            pending = {
                **segment,
                "titles": [segment["title"]] if segment["title"] else [],
            }
            pending_count = count
        else:
            if pending is not None:
                grouped.append(pending)
                pending = None
            grouped.append(segment)
    if pending is not None:
        grouped.append(pending)
    return grouped


def count_tokens(text: str) -> int:
    """Count tokens in text using tiktoken."""
    global ENCODING
    if tiktoken is None:
        raise ImportError(
            "Install tiktoken: paper compression rates require cl100k_base"
        )
    if ENCODING is None:
        ENCODING = tiktoken.get_encoding("cl100k_base")
    return len(ENCODING.encode(text, disallowed_special=()))


def normalize_reader_body(text: Any) -> str:
    """Collapse repeated whitespace in text shown to the reader."""
    return regex.sub(r"\s+", " ", str(text or "")).strip()


def join_compressed_sentences(sentences: List[str], kept_indices: List[int]) -> str:
    """Join selected original sentences in order, normalizing whitespace only."""
    parts = []
    for sent_idx in sorted(set(kept_indices)):
        if sent_idx < 0 or sent_idx >= len(sentences):
            continue

        sentence = normalize_reader_body(sentences[sent_idx])
        if not sentence:
            continue

        parts.append(sentence)

    return normalize_reader_body(" ".join(parts))


def get_segment_titles(segment: Dict) -> List[str]:
    """Return a normalized list of title strings for a context segment."""
    segment_titles = segment.get("titles")
    if segment_titles is None:
        segment_titles = segment.get("title", "")
    if isinstance(segment_titles, str):
        segment_titles = [segment_titles]
    if not isinstance(segment_titles, (list, tuple)):
        segment_titles = [segment_titles]

    titles = []
    for title in segment_titles:
        title = normalize_reader_body(title)
        if title and title not in titles:
            titles.append(title)
    return titles


def format_segments_for_reader(segments: List[Dict]) -> str:
    """Format non-empty context segments with title prefixes for the reader."""
    blocks = []
    for segment in segments:
        text = normalize_reader_body(segment.get("text", ""))
        if not text:
            continue

        title = "; ".join(get_segment_titles(segment))
        blocks.append(f"{title}: {text}" if title else text)

    return "\n\n".join(blocks)


def read_records(path):
    """Read a JSON array, an EnComp payload, or one JSON object per line."""
    with open(path, encoding="utf-8") as stream:
        first = next(
            (c for c in iter(lambda: stream.read(1), "") if not c.isspace()), ""
        )
        stream.seek(0)
        if first == "[":
            records = json.load(stream)
        else:
            try:
                payload = json.load(stream)
            except json.JSONDecodeError:
                stream.seek(0)
                records = [json.loads(line) for line in stream if line.strip()]
            else:
                records = (
                    payload.get("data", [payload])
                    if isinstance(payload, dict)
                    else payload
                )
    if not isinstance(records, list) or not all(
        isinstance(row, dict) for row in records
    ):
        raise ValueError("Expected a JSON array or JSONL of objects")
    return records


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def question_key(record):
    # Identical questions must not cross the split, even if IDs differ.
    question = " ".join(record["question"].split())
    if not question:
        raise ValueError("Empty question")
    return question


def split_by_question(records, seed=42, validation_fraction=0.1):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    keys = sorted({question_key(row) for row in records})
    if len(keys) < 2:
        raise ValueError(
            "At least two distinct questions are required for a train/validation split"
        )
    random.Random(seed).shuffle(keys)
    count = max(1, min(len(keys) - 1, round(len(keys) * validation_fraction)))
    validation_keys = set(keys[:count])
    return (
        [r for r in records if question_key(r) not in validation_keys],
        [r for r in records if question_key(r) in validation_keys],
    )


def runtime_metadata():
    packages = {}
    for name in ["torch", "transformers", "peft", "spacy", "tiktoken", "numpy"]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    import torch

    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "git_revision": revision,
        "git_dirty": dirty,
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def generate_answers_api(prompts, api_model, max_workers=8, max_output_tokens=360):
    """Call an explicitly selected reader; provider errors abort evaluation."""
    from prepare_data.ask_vertex import ask_vertex

    def call_one(prompt):
        response = ask_vertex(
            prompt, model=api_model, max_output_tokens=max_output_tokens
        )
        if response is None:
            raise RuntimeError("Reader API failed; no QA result was recorded")
        return response

    responses = [None] * len(prompts)
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = {
            executor.submit(call_one, prompt): i for i, prompt in enumerate(prompts)
        }
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Reading", leave=False
        ):
            responses[futures[future]] = future.result()
    except BaseException:
        # Requests already running cannot be cancelled; queued calls can.
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
    return responses

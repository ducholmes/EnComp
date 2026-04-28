#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from binary.common import (  # noqa: E402
    DEFAULT_MAX_KEEP_RATIO,
    DEFAULT_MIN_KEEP,
    DEFAULT_SENTENCE_THRESHOLD,
    load_textprobnet_checkpoint,
    load_tokenizer_for_checkpoint,
    read_binary_config,
)
from binary.compressor import BinaryQueryAwareCompressor  # noqa: E402
from utils import count_tokens, format_segments_for_reader, load_spacy_pipeline, preprocess_contexts  # noqa: E402


SPACY_EXCLUDE = ["tagger", "parser", "ner", "lemmatizer", "tok2vec", "attribute_ruler"]


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    questions = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                questions.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
    return questions


def compress_questions(
    questions_data: List[Dict[str, Any]],
    *,
    k: int,
    batch_size: int,
    compressor: BinaryQueryAwareCompressor,
    nlp,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not questions_data:
        return [], {
            "total_questions": 0,
            "compression_ratio": 0.0,
            "total_original_tokens": 0,
            "total_compressed_tokens": 0,
        }

    preprocessed_data = []
    total_original_tokens = 0
    total_compressed_tokens = 0

    for question_data in questions_data:
        processed_segments = preprocess_contexts(question_data, k, nlp)
        preprocessed_data.append((question_data["question"], processed_segments, question_data))
        total_original_tokens += count_tokens("\n".join(segment["text"] for segment in processed_segments))

    all_results = []
    compression_start = time.time()
    for start_idx in range(0, len(preprocessed_data), batch_size):
        batch = preprocessed_data[start_idx : start_idx + batch_size]
        batch_input = [(question, segments) for question, segments, _ in batch]
        compressed_batch = compressor.compress(batch_input, infer_bs=batch_size)

        for row_idx, (_, _, original_data) in enumerate(batch):
            compressed_segments = compressed_batch[row_idx]
            compressed_segments.sort(key=lambda segment: float(segment["score"]), reverse=True)
            final_document = format_segments_for_reader(compressed_segments)
            total_compressed_tokens += count_tokens(final_document)

            result = {
                "question": original_data["question"],
                "compressed_document": final_document,
            }
            if "answer" in original_data:
                result["answer"] = original_data.get("answer")
            elif "answers" in original_data:
                result["answers"] = original_data.get("answers")
            all_results.append(result)

    avg_ms = 1000.0 * (time.time() - compression_start) / len(questions_data)
    print(f"Avg binary compression time per question: {avg_ms:.4f} ms")

    metadata = {
        "total_questions": len(all_results),
        "compression_ratio": (
            total_compressed_tokens / total_original_tokens if total_original_tokens > 0 else 0.0
        ),
        "total_original_tokens": total_original_tokens,
        "total_compressed_tokens": total_compressed_tokens,
    }
    return all_results, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress retrieved contexts with the naive binary baseline.")
    parser.add_argument("--input", "-i", required=True, help="Input retrieved JSONL file.")
    parser.add_argument("--output", "-o", required=True, help="Output JSON file.")
    parser.add_argument("--model_path", "-m", required=True, help="Binary baseline checkpoint directory.")
    parser.add_argument("--k", "-k", type=int, default=10)
    parser.add_argument("--batch_size", "-b", type=int, default=32)
    parser.add_argument("--sentence_threshold", type=float, default=None)
    parser.add_argument("--min_keep", type=int, default=None)
    parser.add_argument("--max_keep_ratio", type=float, default=None)
    parser.add_argument(
        "--with_metadata",
        action="store_true",
        help="Write a metadata wrapper instead of the read2answer-compatible plain array.",
    )
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = load_tokenizer_for_checkpoint(args.model_path)
    model = load_textprobnet_checkpoint(args.model_path, device)
    binary_config = read_binary_config(args.model_path)
    sentence_threshold = float(
        args.sentence_threshold
        if args.sentence_threshold is not None
        else binary_config.get("sentence_threshold", DEFAULT_SENTENCE_THRESHOLD)
    )
    min_keep = int(
        args.min_keep
        if args.min_keep is not None
        else binary_config.get("min_keep", DEFAULT_MIN_KEEP)
    )
    max_keep_ratio = float(
        args.max_keep_ratio
        if args.max_keep_ratio is not None
        else binary_config.get("max_keep_ratio", DEFAULT_MAX_KEEP_RATIO)
    )
    nlp = load_spacy_pipeline(
        preferred_models=["en_core_web_md", "en_core_web_sm"],
        exclude=SPACY_EXCLUDE,
    )
    compressor = BinaryQueryAwareCompressor(
        model=model,
        tokenizer=tokenizer,
        device=device,
        spacy=nlp,
        sentence_threshold=sentence_threshold,
        min_keep=min_keep,
        max_keep_ratio=max_keep_ratio,
    )

    questions = load_jsonl(args.input)
    print(f"Processing {len(questions)} questions with batch size {args.batch_size}...")
    results, metadata = compress_questions(
        questions,
        k=args.k,
        batch_size=args.batch_size,
        compressor=compressor,
        nlp=nlp,
    )

    if args.with_metadata:
        output_payload: Any = {
            "metadata": {
                "input_file": os.path.abspath(args.input),
                "model_path": os.path.abspath(args.model_path),
                "k": args.k,
                "sentence_threshold": sentence_threshold,
                "min_keep": min_keep,
                "max_keep_ratio": max_keep_ratio,
                **metadata,
            },
            "data": results,
        }
    else:
        output_payload = results

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output_payload, handle, indent=2)

    print(f"Completed processing {len(results)} questions")
    print(f"Compression ratio: {metadata['compression_ratio']:.6f}")
    print(f"Output saved to {args.output}")


if __name__ == "__main__":
    main()

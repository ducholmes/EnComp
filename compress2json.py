"""Compress retrieved QA contexts to JSON, without loading or calling a reader."""

import argparse
import time

import torch

from compress import QueryAwareCompressor
from utils import (
    COMPRESSION_TIMING_SCOPE,
    count_tokens,
    format_segments_for_reader,
    preprocess_contexts,
    read_records,
    write_json,
)


def compress_contexts_batch(questions_data, k, batch_size, compressor):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    results, seconds, original_tokens, compressed_tokens = [], 0.0, 0, 0
    preprocess_seconds = 0.0
    cuda = compressor.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(compressor.device)
        torch.cuda.reset_peak_memory_stats(compressor.device)
    for start in range(0, len(questions_data), batch_size):
        batch = questions_data[start : start + batch_size]
        preprocess_start = time.perf_counter()
        contexts = [preprocess_contexts(row, k, compressor.nlp) for row in batch]
        preprocess_seconds += time.perf_counter() - preprocess_start
        if cuda:
            torch.cuda.synchronize(compressor.device)
        before = time.perf_counter()
        compressed = compressor.compress(
            [(row["question"], ctx) for row, ctx in zip(batch, contexts)],
            infer_bs=batch_size,
        )
        if cuda:
            torch.cuda.synchronize(compressor.device)
        seconds += time.perf_counter() - before
        documents = [format_segments_for_reader(ctx) for ctx in compressed]
        for row, source, selected, text in zip(batch, contexts, compressed, documents):
            original_tokens += count_tokens(format_segments_for_reader(source))
            compressed_tokens += count_tokens(text)
            results.append(
                {
                    **{key: value for key, value in row.items() if key != "ctxs"},
                    "compressed_document": text,
                    "compressed_ctxs": selected,
                }
            )
    return results, {
        "total_questions": len(results),
        "original_tokens": original_tokens,
        "compressed_tokens": compressed_tokens,
        "compression_ratio": compressed_tokens / original_tokens
        if original_tokens
        else 0,
        "compress_seconds_per_question": seconds / len(results) if results else 0,
        "preprocess_seconds_per_question": preprocess_seconds / len(results)
        if results
        else 0,
        "timing_scope": COMPRESSION_TIMING_SCOPE,
        "resolved_compressor": compressor.settings(),
        "compressor_peak_allocated_gib": torch.cuda.max_memory_allocated(
            compressor.device
        )
        / 1024**3
        if cuda
        else None,
        "compressor_peak_reserved_gib": torch.cuda.max_memory_reserved(
            compressor.device
        )
        / 1024**3
        if cuda
        else None,
        "tokenizer": "cl100k_base",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", required=True)
    parser.add_argument("--output", "-o", required=True)
    parser.add_argument("--model_path", "-m", required=True)
    parser.add_argument("--k", "-k", type=int, default=20)
    parser.add_argument("--batch_size", "-b", type=int, default=16)
    parser.add_argument("--t_doc", type=float, default=None)
    parser.add_argument("--min_delta", type=float, default=None)
    parser.add_argument("--max_keep_ratio", type=float, default=None)
    parser.add_argument(
        "--sentence_threshold", type=float, default=None, help="Binary ablation only"
    )
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--attn_implementation",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        default="auto",
    )
    args = parser.parse_args()
    settings = {
        key: value
        for key, value in {
            "t_doc": args.t_doc,
            "min_delta_threshold": args.min_delta,
            "max_keep_ratio": args.max_keep_ratio,
            "max_length": args.max_length,
            "sentence_threshold": args.sentence_threshold,
        }.items()
        if value is not None
    }
    compressor = QueryAwareCompressor.from_pretrained(
        args.model_path,
        device=args.device,
        attn_implementation=args.attn_implementation,
        **settings,
    )
    results, metadata = compress_contexts_batch(
        read_records(args.input), args.k, args.batch_size, compressor
    )
    write_json(args.output, {"metadata": {**vars(args), **metadata}, "data": results})
    print(
        f"Compressed {len(results)} questions; token ratio={metadata['compression_ratio']:.4f}"
    )


if __name__ == "__main__":
    main()

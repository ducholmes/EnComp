#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import end2end as root_end2end  # noqa: E402
from binary.common import (  # noqa: E402
    DEFAULT_MAX_KEEP_RATIO,
    DEFAULT_MIN_KEEP,
    DEFAULT_SENTENCE_THRESHOLD,
    read_binary_config,
)
from binary.compressor import BinaryQueryAwareCompressor  # noqa: E402


class PatchedBinaryCompressor(BinaryQueryAwareCompressor):
    sentence_threshold = DEFAULT_SENTENCE_THRESHOLD
    min_keep = DEFAULT_MIN_KEEP
    max_keep_ratio = DEFAULT_MAX_KEEP_RATIO

    def __init__(self, model, tokenizer, device, spacy, **kwargs):
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            device=device,
            spacy=spacy,
            sentence_threshold=self.__class__.sentence_threshold,
            min_keep=self.__class__.min_keep,
            max_keep_ratio=self.__class__.max_keep_ratio,
            **kwargs,
        )


def main() -> None:
    binary_parser = argparse.ArgumentParser(add_help=False)
    binary_parser.add_argument("--sentence_threshold", type=float, default=None)
    binary_parser.add_argument("--min_keep", type=int, default=None)
    binary_parser.add_argument("--max_keep_ratio", type=float, default=None)
    binary_args, remaining_args = binary_parser.parse_known_args()

    checkpoint_parser = argparse.ArgumentParser(add_help=False)
    checkpoint_parser.add_argument("--compressor_model_path", "-cm", default=None)
    checkpoint_args, _ = checkpoint_parser.parse_known_args(remaining_args)
    binary_config = read_binary_config(checkpoint_args.compressor_model_path) if checkpoint_args.compressor_model_path else {}

    PatchedBinaryCompressor.sentence_threshold = float(
        binary_args.sentence_threshold
        if binary_args.sentence_threshold is not None
        else binary_config.get("sentence_threshold", DEFAULT_SENTENCE_THRESHOLD)
    )
    PatchedBinaryCompressor.min_keep = int(
        binary_args.min_keep
        if binary_args.min_keep is not None
        else binary_config.get("min_keep", DEFAULT_MIN_KEEP)
    )
    PatchedBinaryCompressor.max_keep_ratio = float(
        binary_args.max_keep_ratio
        if binary_args.max_keep_ratio is not None
        else binary_config.get("max_keep_ratio", DEFAULT_MAX_KEEP_RATIO)
    )

    root_end2end.QueryAwareCompressor = PatchedBinaryCompressor
    sys.argv = [sys.argv[0], *remaining_args]
    root_end2end.main()


if __name__ == "__main__":
    main()


"""Run EnComp and the RAG-Pipeline reader on cached passages."""

import argparse
import json
import logging
from pathlib import Path
import sys


INFER_BATCH_SIZE = 16


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def load_compressor(checkpoint, device_name):
    from reproduce.training_checkpoint import file_fingerprint

    checkpoint = checkpoint.resolve()
    checkpoint_files = {
        name: file_fingerprint(checkpoint / name)
        for name in ("custom_config.json", "pytorch_model.bin")
    }

    import spacy
    import torch
    from transformers import AutoTokenizer

    from compress import MAX_LENGTH, QueryAwareCompressor
    from infer_m3 import (
        DEFAULT_COMPRESS_STRATEGY,
        DEFAULT_HARD_GATE,
        DEFAULT_MIN_DELTA,
        DEFAULT_RECALL_MAX_KEEP_RATIO,
        DEFAULT_RECALL_MIN_KEEP,
        DEFAULT_RECALL_MIN_KEEP_RATIO,
        DEFAULT_T_DOC,
    )
    from model3 import TextProbNet
    from utils import format_segments_for_reader, nlp, preprocess_contexts

    device = torch.device(device_name or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, local_files_only=True)
    model = TextProbNet.from_pretrained(checkpoint)
    if model.model_variant == "amortized" and not tokenizer.is_fast:
        raise ValueError("Amortized checkpoints require a fast tokenizer with offset mappings")

    options = {
        "strategy_name": DEFAULT_COMPRESS_STRATEGY,
        "t_doc": DEFAULT_T_DOC,
        "min_delta_threshold": DEFAULT_MIN_DELTA,
        "hard_gate": DEFAULT_HARD_GATE,
        "recall_min_keep_ratio": DEFAULT_RECALL_MIN_KEEP_RATIO,
        "recall_max_keep_ratio": DEFAULT_RECALL_MAX_KEEP_RATIO,
        "recall_min_keep": DEFAULT_RECALL_MIN_KEEP,
    }
    compressor = QueryAwareCompressor(
        model=model, tokenizer=tokenizer, device=device, spacy=nlp, **options,
    )

    def compress(question, documents):
        ctxs = []
        for document in documents:
            if document.score is None:
                raise ValueError(f"EnComp requires a retrieval score for passage {document.id!r}")
            ctxs.append({
                "title": document.title,
                "text": document.text,
                "score": document.score,
                "hasanswer": False,
            })

        segments = preprocess_contexts({"ctxs": ctxs}, len(ctxs), nlp)
        compressed, = compressor.compress([(question, segments)], infer_bs=INFER_BATCH_SIZE)
        compressed.sort(key=lambda segment: float(segment["score"]), reverse=True)
        return format_segments_for_reader(compressed)

    method_config = {
        **options,
        "adapter_version": 1,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_files,
        "model_name": model.model_name,
        "model_variant": model.model_variant,
        "attn_implementation": getattr(model.bert.config, "_attn_implementation", None),
        "device": str(device),
        "max_length": MAX_LENGTH,
        "infer_bs": INFER_BATCH_SIZE,
        "sentence_splitter": {
            "spacy_version": spacy.__version__,
            "language": nlp.lang,
            "model": nlp.meta.get("name"),
            "model_version": nlp.meta.get("version"),
            "pipeline": nlp.pipe_names,
        },
    }
    return compress, method_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="QA file with cached ctxs and retrieval scores")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--compressor_model_path", type=Path, required=True, help="exported EnComp model directory")
    parser.add_argument("--compressor_device")
    parser.add_argument("--reader_model", required=True)
    parser.add_argument("--reader_device")
    parser.add_argument("--reader_revision")
    parser.add_argument("--prompt_template_file", type=Path)
    parser.add_argument("--max_new_tokens", type=positive_int, default=100)
    parser.add_argument("--top_k", type=positive_int, default=20)
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--resume", action="store_true", help="checkpoint after each question and resume compatible runs")
    args = parser.parse_args(argv)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
    for name in ("rag_pipeline.pipeline", "rag_pipeline.experiment_resume"):
        progress_logger = logging.getLogger(name)
        progress_logger.setLevel(logging.INFO)
        progress_logger.addHandler(handler)
        progress_logger.propagate = False

    try:
        from rag_pipeline._artifacts import new_directory
        from rag_pipeline.experiment import run_experiment
        from rag_pipeline.pipeline import RAGPipeline
        from rag_pipeline.reader import QA_PROMPT_TEMPLATE

        if not args.input.is_file():
            raise FileNotFoundError(f"{args.input}: input does not exist")
        if not args.resume:
            new_directory(args.output_dir)
        prompt = QA_PROMPT_TEMPLATE
        if args.prompt_template_file:
            prompt = args.prompt_template_file.read_text(encoding="utf-8-sig")

        compress, method_config = load_compressor(args.compressor_model_path, args.compressor_device)

        from rag_pipeline.reader import TransformersReader

        reader = TransformersReader(
            args.reader_model, device=args.reader_device, revision=args.reader_revision,
            prompt_template=prompt, max_new_tokens=args.max_new_tokens,
        )
        pipeline = RAGPipeline(reader, compressor=compress, method_name="encomp", method_config=method_config)
        result = run_experiment(
            pipeline, args.input, args.output_dir, mode="cached", top_k=args.top_k,
            limit=args.limit, resume=args.resume,
        )
    except (OSError, ImportError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

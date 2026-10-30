"""Score held-out labeled passages once, then tune the paper's two thresholds.

This command does not launch a reader or reevaluate checkpoints automatically.
Pass the validation JSON from training, or filter an existing grouped file with
--manifest RUN/run_manifest.json. Score caches are JSON, never pickle.
"""

import argparse
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from amortized_data import AmortizedSentImpSet, build_amortized_student_batch
from compress import load_inference_settings
from infer_m3 import BinaryThresholdStrategy, build_doc_first_strategy
from model3 import TextProbNet
from utils import question_key, read_records, write_json


def compute_scores(
    records, model, tokenizer, device, max_length=3072, batch_size=16, label_key="label"
):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    dataset = AmortizedSentImpSet(records, label_key)
    model.to(device).eval()
    scored = []
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            examples = [
                dataset[i] for i in range(start, min(start + batch_size, len(dataset)))
            ]
            batch = build_amortized_student_batch(examples, tokenizer, max_length)
            use_amp = device.type == "cuda"
            dtype = (
                torch.bfloat16
                if use_amp and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                outputs = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    sentence_token_mask=batch["sentence_token_mask"].to(device),
                )
            documents = outputs["chunk_logits"].float().cpu().tolist()
            deltas, valid = (
                outputs["sentence_deltas"].float().cpu(),
                outputs["sentence_valid_mask"].cpu(),
            )
            for row, example in enumerate(examples):
                count = example["sentence_count"]
                scored.append(
                    {
                        "question": example["question"],
                        "labels": example["labels"],
                        "chunk_logit": documents[row],
                        "scores": deltas[row, :count].tolist(),
                        "visible": valid[row, :count].tolist(),
                    }
                )
    return scored


def evaluate_scored(scored, strategy):
    tp = predicted = critical = sentences = unscored = unscored_critical = 0
    for row in scored:
        scores = {
            i: value for i, value in enumerate(row["scores"]) if row["visible"][i]
        }
        labels = strategy.predict_critical_sentences(scores, p0=row["chunk_logit"])
        for i, target in enumerate(row["labels"]):
            keep = i < len(labels) and labels[i] == "yes"
            tp += int(keep and target == 1)
            predicted += int(keep)
            critical += int(target == 1)
            sentences += 1
            unscored += int(not row["visible"][i])
            unscored_critical += int(not row["visible"][i] and target == 1)
    precision = tp / predicted if predicted else 0.0
    recall = tp / critical if critical else 0.0
    return {
        "precision": precision,
        "critical_recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "sentence_retention_rate": predicted / sentences if sentences else 0.0,
        "unscored_sentences": unscored,
        "unscored_critical_sentences": unscored_critical,
        "critical_sentences": critical,
        "sentences": sentences,
    }


def inclusive_range(start, stop, step):
    if (
        not all(math.isfinite(x) for x in (start, stop, step))
        or step <= 0
        or stop < start
    ):
        raise ValueError("Invalid threshold range")
    return [
        round(start + i * step, 10)
        for i in range(int((stop - start) / step + 1e-8) + 1)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", "-m", type=Path)
    parser.add_argument(
        "--data_path", "-d", type=Path, help="Held-out labeled JSON/JSONL"
    )
    parser.add_argument(
        "--manifest", type=Path, help="Use only the recorded validation questions"
    )
    parser.add_argument("--scores_in", type=Path)
    parser.add_argument("--scores_out", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("results_search/thresholds.json")
    )
    parser.add_argument("--label_key", default="label")
    parser.add_argument("--max_length", type=int, default=3072)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--attn_implementation",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        default="auto",
    )
    parser.add_argument("--t_doc_min", type=float, default=0.12)
    parser.add_argument("--t_doc_max", type=float, default=0.12)
    parser.add_argument("--t_doc_step", type=float, default=0.01)
    parser.add_argument("--min_delta_min", type=float, default=0.01)
    parser.add_argument("--min_delta_max", type=float, default=0.01)
    parser.add_argument("--min_delta_step", type=float, default=0.01)
    parser.add_argument("--max_keep_ratio", type=float, default=None)
    parser.add_argument(
        "--sentence_threshold", type=float, default=None, help="BCE ablation only"
    )
    args = parser.parse_args(argv)
    if args.scores_in:
        payload = read_cache(args.scores_in)
    else:
        if not args.model_path or not args.data_path:
            parser.error(
                "--model_path and --data_path are required without --scores_in"
            )
        records = read_records(args.data_path)
        if args.manifest:
            import json

            heldout = set(json.loads(args.manifest.read_text())["validation_questions"])
            records = [row for row in records if question_key(row) in heldout]
        if not records:
            parser.error("No validation passages selected")
        device = torch.device(
            args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        model = TextProbNet.load_for_inference(
            args.model_path, device, args.attn_implementation
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
        payload = {
            "objective": model.training_objective,
            "inference_settings": load_inference_settings(args.model_path),
            "attn_implementation": model.bert.config._attn_implementation,
            "data": compute_scores(
                records,
                model,
                tokenizer,
                device,
                args.max_length,
                args.batch_size,
                args.label_key,
            ),
        }
        if args.scores_out:
            write_json(args.scores_out, payload)
    settings = payload.get("inference_settings", {})
    max_keep_ratio = (
        args.max_keep_ratio
        if args.max_keep_ratio is not None
        else settings.get(
            "max_keep_ratio", 1.0 if payload["objective"] == "binary" else 0.4
        )
    )
    sentence_threshold = (
        args.sentence_threshold
        if args.sentence_threshold is not None
        else settings.get("sentence_threshold", 0.5)
    )
    rows = []
    if payload["objective"] == "binary":
        rows.append(
            {
                "sentence_threshold": sentence_threshold,
                **evaluate_scored(
                    payload["data"],
                    BinaryThresholdStrategy(
                        sentence_threshold, max_keep_ratio, settings.get("min_keep", 0)
                    ),
                ),
            }
        )
    else:
        for document in inclusive_range(
            args.t_doc_min, args.t_doc_max, args.t_doc_step
        ):
            for delta in inclusive_range(
                args.min_delta_min, args.min_delta_max, args.min_delta_step
            ):
                rows.append(
                    {
                        "t_doc": document,
                        "min_delta": delta,
                        **evaluate_scored(
                            payload["data"],
                            build_doc_first_strategy(document, delta, max_keep_ratio),
                        ),
                    }
                )
    rows.sort(key=lambda row: (-row["f1"], row["sentence_retention_rate"]))
    write_json(
        args.output,
        {
            "objective": payload["objective"],
            "selection_metric": "sentence_f1",
            "max_keep_ratio": max_keep_ratio,
            "attn_implementation": payload.get("attn_implementation"),
            "data": rows,
        },
    )
    print(rows[0])


def read_cache(path):
    import json

    payload = json.loads(path.read_text())
    if payload.get("objective") not in {"marginal", "binary"} or not payload.get(
        "data"
    ):
        raise ValueError("Expected a nonempty scored JSON cache with an objective")
    return payload


if __name__ == "__main__":
    main()

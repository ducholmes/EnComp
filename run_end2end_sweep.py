#!/usr/bin/env python3
"""Run end2end.py over a small parameter sweep and store final metrics in one file."""

import argparse
import itertools
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List


METRIC_PATTERNS = {
    "total_questions": re.compile(r"^Total Questions:\s*(\d+)\s*$"),
    "exact_match_pct": re.compile(r"^Exact Match:\s*([0-9]+(?:\.[0-9]+)?)%\s*$"),
    "f1_pct": re.compile(r"^F1 Score:\s*([0-9]+(?:\.[0-9]+)?)%\s*$"),
    "compress_sec": re.compile(r"^Compression Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds\s*$"),
    "generate_sec": re.compile(r"^Answer Generation Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds\s*$"),
    "inference_sec": re.compile(r"^Total Inference Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds\s*$"),
    "compression_rate": re.compile(r"^Average Compression Rate:\s*([0-9]+(?:\.[0-9]+)?)\s*$"),
    "empty_predictions": re.compile(r"^Empty Predictions:\s*(\d+)/(\d+)\s*$"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep end2end.py over 2 input files x 2 batch sizes x 2 t_doc values, "
            "with reader_batch_size forced to batch_size."
        )
    )
    parser.add_argument(
        "--compressor-model-path",
        required=True,
        help="Path to compressor checkpoint directory (same value passed to end2end.py).",
    )
    parser.add_argument(
        "--inputs",
        nargs=2,
        required=True,
        metavar=("INPUT1", "INPUT2"),
        help="Exactly 2 input JSON/JSONL files.",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs=2,
        required=True,
        type=int,
        metavar=("BS1", "BS2"),
        help="Exactly 2 batch sizes. reader_batch_size will equal batch_size.",
    )
    parser.add_argument(
        "--t-docs",
        nargs=2,
        required=True,
        type=float,
        metavar=("T1", "T2"),
        help="Exactly 2 t_doc values.",
    )
    parser.add_argument(
        "--output",
        default="end2end_sweep_results.txt",
        help="Single output file that stores one final-results row per run.",
    )
    parser.add_argument(
        "--end2end-script",
        default=str(Path(__file__).with_name("end2end.py")),
        help="Path to end2end.py.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to run end2end.py.",
    )

    # Optional passthrough args to end2end.py
    parser.add_argument("--reader-model-name", default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--min-delta", type=float, default=None)
    parser.add_argument("--auto-dtype", action="store_true")
    parser.add_argument("--api", default=None)
    parser.add_argument("--raw", action="store_true")

    return parser


def shell_join(parts: List[str]) -> str:
    return " ".join(shlex.quote(p) for p in parts)


def _parse_metric_line(metrics: Dict[str, str], line: str) -> None:
    stripped = line.strip()
    for key, pattern in METRIC_PATTERNS.items():
        match = pattern.match(stripped)
        if not match:
            continue
        if key == "empty_predictions":
            metrics[key] = f"{match.group(1)}/{match.group(2)}"
        else:
            metrics[key] = match.group(1)


def run_and_extract_final_metrics(cmd: List[str]) -> tuple[int, float, Dict[str, str]]:
    print(f"$ {shell_join(cmd)}")

    start = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    # Keep child stderr attached to the terminal so tqdm can redraw in place.
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        bufsize=1,
        env=env,
    )

    metrics: Dict[str, str] = {}
    seen_final_header = False
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        if "FINAL EVALUATION RESULTS" in line:
            seen_final_header = True
        if seen_final_header:
            _parse_metric_line(metrics, line)

    return_code = process.wait()
    duration_sec = time.time() - start
    return return_code, duration_sec, metrics


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    compressor_path = Path(args.compressor_model_path).expanduser().resolve()
    if not compressor_path.exists():
        raise SystemExit(f"Compressor path not found: {compressor_path}")

    end2end_path = Path(args.end2end_script).expanduser().resolve()
    if not end2end_path.exists():
        raise SystemExit(f"end2end.py not found: {end2end_path}")

    input_paths = [Path(p).expanduser().resolve() for p in args.inputs]
    for input_path in input_paths:
        if not input_path.exists():
            raise SystemExit(f"Input file not found: {input_path}")

    for batch_size in args.batch_sizes:
        if batch_size <= 0:
            raise SystemExit(f"Batch size must be > 0, got: {batch_size}")

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sweep_runs = list(itertools.product(input_paths, args.batch_sizes, args.t_docs))
    timestamp = datetime.now().isoformat(timespec="seconds")

    success_count = 0
    fail_count = 0

    with output_path.open("w", encoding="utf-8") as out_file:
        out_file.write(f"# invoked_cli\t{shell_join(sys.argv)}\n")
        out_file.write(f"# python\t{args.python}\n")
        out_file.write(f"# end2end_script\t{end2end_path}\n")
        out_file.write(f"# timestamp\t{timestamp}\n")
        out_file.write(f"# compressor_model_path\t{compressor_path}\n")
        out_file.write(f"# reader_model_name\t{args.reader_model_name}\n")
        out_file.write(f"# k\t{args.k}\n")
        out_file.write(f"# min_delta\t{args.min_delta}\n")
        out_file.write(f"# auto_dtype\t{args.auto_dtype}\n")
        out_file.write(f"# api\t{args.api}\n")
        out_file.write(f"# raw\t{args.raw}\n")
        out_file.write(
            "run_id\tinput\tbatch_size\treader_batch_size\tt_doc\texit_code\truntime_sec"
            "\ttotal_questions\texact_match_pct\tf1_pct\tcompress_sec\tgenerate_sec"
            "\tinference_sec\tcompression_rate\tempty_predictions\n"
        )

        for run_idx, (input_path, batch_size, t_doc) in enumerate(sweep_runs, start=1):
            print("=" * 80)
            print(
                f"RUN {run_idx}/{len(sweep_runs)} | input={input_path} | "
                f"batch_size={batch_size} | reader_batch_size={batch_size} | t_doc={t_doc}"
            )
            print("=" * 80)

            cmd = [
                args.python,
                str(end2end_path),
                "--input",
                str(input_path),
                "--compressor_model_path",
                str(compressor_path),
                "--batch_size",
                str(batch_size),
                "--reader_batch_size",
                str(batch_size),
                "--t_doc",
                str(t_doc),
            ]

            if args.reader_model_name:
                cmd.extend(["--reader_model_name", args.reader_model_name])
            if args.k is not None:
                cmd.extend(["--k", str(args.k)])
            if args.min_delta is not None:
                cmd.extend(["--min_delta", str(args.min_delta)])
            if args.auto_dtype:
                cmd.append("--auto_dtype")
            if args.api:
                cmd.extend(["--api", args.api])
            if args.raw:
                cmd.append("--raw")

            return_code, duration_sec, metrics = run_and_extract_final_metrics(cmd)
            if return_code == 0:
                success_count += 1
            else:
                fail_count += 1

            row = [
                str(run_idx),
                str(input_path),
                str(batch_size),
                str(batch_size),
                str(t_doc),
                str(return_code),
                f"{duration_sec:.2f}",
                metrics.get("total_questions", "NA"),
                metrics.get("exact_match_pct", "NA"),
                metrics.get("f1_pct", "NA"),
                metrics.get("compress_sec", "NA"),
                metrics.get("generate_sec", "NA"),
                metrics.get("inference_sec", "NA"),
                metrics.get("compression_rate", "NA"),
                metrics.get("empty_predictions", "NA"),
            ]
            out_file.write("\t".join(row) + "\n")
            out_file.flush()

        out_file.write(
            f"# summary\ttotal_runs={len(sweep_runs)}\tsuccess={success_count}\tfailed={fail_count}\n"
        )

    print("-" * 80)
    print(f"Sweep complete. Output written to: {output_path}")
    print(f"Runs: {len(sweep_runs)}, Success: {success_count}, Failed: {fail_count}")
    if fail_count > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

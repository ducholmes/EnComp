#!/usr/bin/env python3
"""Run end2end.py over a small parameter sweep and store all outputs in one file."""

import argparse
import itertools
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List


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
        help="Single output file that stores logs for all runs.",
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


def run_and_log(cmd: List[str], log_file) -> tuple[int, float]:
    log_file.write(f"$ {shell_join(cmd)}\n")
    log_file.flush()

    start = time.time()
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        log_file.write(line)

    return_code = process.wait()
    duration_sec = time.time() - start
    log_file.write(f"\n[exit_code={return_code}] [duration_sec={duration_sec:.2f}]\n")
    log_file.flush()
    return return_code, duration_sec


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

    with output_path.open("w", encoding="utf-8") as log_file:
        log_file.write("# end2end.py sweep results\n")
        log_file.write(f"timestamp={timestamp}\n")
        log_file.write(f"compressor_model_path={compressor_path}\n")
        log_file.write(f"inputs={[str(p) for p in input_paths]}\n")
        log_file.write(f"batch_sizes={args.batch_sizes}\n")
        log_file.write(f"t_docs={args.t_docs}\n")
        log_file.write(f"num_runs={len(sweep_runs)}\n\n")

        for run_idx, (input_path, batch_size, t_doc) in enumerate(sweep_runs, start=1):
            log_file.write("=" * 100 + "\n")
            log_file.write(
                f"RUN {run_idx}/{len(sweep_runs)} | input={input_path} | "
                f"batch_size={batch_size} | reader_batch_size={batch_size} | t_doc={t_doc}\n"
            )
            log_file.write("=" * 100 + "\n")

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

            return_code, _ = run_and_log(cmd, log_file)
            if return_code == 0:
                success_count += 1
            else:
                fail_count += 1

            log_file.write("\n")

        log_file.write("#" * 100 + "\n")
        log_file.write(
            f"SUMMARY: total_runs={len(sweep_runs)} success={success_count} failed={fail_count}\n"
        )

    print("-" * 80)
    print(f"Sweep complete. Output written to: {output_path}")
    print(f"Runs: {len(sweep_runs)}, Success: {success_count}, Failed: {fail_count}")
    if fail_count > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

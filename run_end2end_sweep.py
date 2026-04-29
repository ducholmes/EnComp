#!/usr/bin/env python3
"""Evaluate every checkpoint under saved/ across a small fixed end-to-end grid."""

import argparse
import hashlib
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

from infer_m3 import (
    DEFAULT_COMPRESS_STRATEGY,
    DEFAULT_HARD_GATE,
    DEFAULT_MIN_DELTA,
    DEFAULT_RECALL_MAX_KEEP_RATIO,
    DEFAULT_RECALL_MIN_KEEP,
    DEFAULT_RECALL_MIN_KEEP_RATIO,
    DEFAULT_T_DOC,
)


DEFAULT_INPUTS = (
    "retrieved/contriever-msmarco_HotpotQA/dev.json",
    "retrieved/contriever-msmarco_2wikimultihop/dev.json",
    "retrieved/contriever-msmarco_NQ/dev.json",
)
DEFAULT_BATCH_SIZES = (4, 8)
DEFAULT_GPU_IDS = ("7", "6", "5", "4")
FIXED_K = 5
FIXED_T_DOC = DEFAULT_T_DOC
FIXED_MIN_DELTA = DEFAULT_MIN_DELTA
FIXED_HARD_GATE = DEFAULT_HARD_GATE
FIXED_COMPRESS_STRATEGY = DEFAULT_COMPRESS_STRATEGY
FIXED_RECALL_MIN_KEEP_RATIO = DEFAULT_RECALL_MIN_KEEP_RATIO
FIXED_RECALL_MAX_KEEP_RATIO = DEFAULT_RECALL_MAX_KEEP_RATIO
FIXED_RECALL_MIN_KEEP = DEFAULT_RECALL_MIN_KEEP
CHECKPOINT_REQUIRED_FILES = ("custom_config.json", "pytorch_model.bin")
REQUIRED_METRIC_KEYS = ("total_questions", "exact_match_pct", "f1_pct")

METRIC_PATTERNS = {
    "total_questions": re.compile(r"^Total Questions:\s*(\d+)\s*$"),
    "exact_match_pct": re.compile(r"^Exact Match:\s*([0-9]+(?:\.[0-9]+)?)%\s*$"),
    "f1_pct": re.compile(r"^F1 Score:\s*([0-9]+(?:\.[0-9]+)?)%\s*$"),
    "compress_sec": re.compile(r"^Compression Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds\s*$"),
    "generate_sec": re.compile(r"^Answer Generation Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds\s*$"),
    "inference_sec": re.compile(r"^Total Inference Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds\s*$"),
    "compression_rate": re.compile(r"^Average Compression Rate:\s*([0-9]+(?:\.[0-9]+)?)\s*$"),
    "empty_predictions": re.compile(r"^Empty Predictions:\s*(\d+)/(\d+)\s*$"),
    "peak_vram_gb": re.compile(r"^Peak VRAM Usage:\s*([0-9]+(?:\.[0-9]+)?)\s*GB\s*$"),
    "peak_vram_allocated_gb": re.compile(r"^Peak VRAM Allocated:\s*([0-9]+(?:\.[0-9]+)?)\s*GB\s*$"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate every runnable checkpoint under saved/ on HotpotQA, 2Wiki, and NQ dev "
            "with k=5, t_doc=0.05, recall-adaptive compression, soft gate, and batch sizes 4 and 8 "
            "(reader_batch_size is forced to match batch_size)."
        )
    )
    parser.add_argument(
        "--saved-root",
        default="saved",
        help="Root directory that contains experiment subdirectories and checkpoints.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory that receives one JSON result file per checkpoint plus log files.",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=list(DEFAULT_INPUTS),
        metavar="INPUT",
        help="Input files to evaluate. Defaults to HotpotQA, 2Wiki, and NQ dev.",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs=2,
        type=int,
        default=list(DEFAULT_BATCH_SIZES),
        metavar=("BS1", "BS2"),
        help="Exactly 2 batch sizes. reader_batch_size will equal batch_size.",
    )
    parser.add_argument(
        "--gpu-ids",
        nargs="+",
        default=list(DEFAULT_GPU_IDS),
        help="GPU ids used as a fixed worker pool. Default: 7 6 5 4",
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
    return parser


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def shell_join(parts: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in parts)


def _parse_metric_line(metrics: Dict[str, Any], line: str) -> None:
    stripped = line.strip()
    for key, pattern in METRIC_PATTERNS.items():
        match = pattern.match(stripped)
        if not match:
            continue
        if key == "total_questions":
            metrics[key] = int(match.group(1))
        elif key == "empty_predictions":
            metrics[key] = {
                "empty_count": int(match.group(1)),
                "total_count": int(match.group(2)),
            }
        else:
            metrics[key] = float(match.group(1))


def parse_log_metrics(log_path: Path) -> tuple[Dict[str, Any], bool, List[str]]:
    metrics: Dict[str, Any] = {}
    seen_final_header = False
    tail_lines: deque[str] = deque(maxlen=40)

    with log_path.open("r", encoding="utf-8", errors="replace") as log_file:
        for raw_line in log_file:
            for line in raw_line.replace("\r", "\n").splitlines():
                tail_lines.append(line)
                if "FINAL EVALUATION RESULTS" in line:
                    seen_final_header = True
                if seen_final_header:
                    _parse_metric_line(metrics, line)

    return metrics, seen_final_header, list(tail_lines)


def sanitize_name(text: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    sanitized = sanitized.strip("._-")
    return sanitized or "item"


def infer_dataset_name(input_path: Path) -> str:
    lowered = str(input_path).lower()
    if "hotpotqa" in lowered:
        return "hotpotqa_dev"
    if "2wiki" in lowered:
        return "2wiki_dev"
    return sanitize_name(f"{input_path.parent.name}_{input_path.stem}")


def build_dataset_specs(input_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    seen_counts: Dict[str, int] = {}
    dataset_specs: List[Dict[str, Any]] = []

    for input_path in input_paths:
        base_name = infer_dataset_name(input_path)
        seen_counts[base_name] = seen_counts.get(base_name, 0) + 1
        dataset_name = base_name
        if seen_counts[base_name] > 1:
            dataset_name = f"{base_name}_{seen_counts[base_name]}"
        dataset_specs.append({"name": dataset_name, "path": input_path})

    return dataset_specs


def relative_path_text(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def discover_checkpoint_dirs(saved_root: Path) -> List[Path]:
    checkpoint_dirs = set()

    if all((saved_root / file_name).is_file() for file_name in CHECKPOINT_REQUIRED_FILES):
        checkpoint_dirs.add(saved_root.resolve())

    for config_path in saved_root.rglob("custom_config.json"):
        checkpoint_dir = config_path.parent.resolve()
        if all((checkpoint_dir / file_name).is_file() for file_name in CHECKPOINT_REQUIRED_FILES):
            checkpoint_dirs.add(checkpoint_dir)

    return sorted(checkpoint_dirs, key=lambda path: relative_path_text(path, saved_root))


def build_output_stems(checkpoint_dirs: Sequence[Path], saved_root: Path) -> Dict[Path, str]:
    buckets: Dict[str, List[Path]] = {}
    stems: Dict[Path, str] = {}

    for checkpoint_dir in checkpoint_dirs:
        rel_path = Path(relative_path_text(checkpoint_dir, saved_root))
        sanitized_parts = [sanitize_name(part) for part in rel_path.parts if part not in {"", "."}]
        base_stem = "__".join(sanitized_parts) or sanitize_name(checkpoint_dir.name)
        buckets.setdefault(base_stem, []).append(checkpoint_dir)

    for base_stem, bucket_paths in buckets.items():
        if len(bucket_paths) == 1:
            stems[bucket_paths[0]] = base_stem
            continue
        for checkpoint_dir in bucket_paths:
            rel_path = relative_path_text(checkpoint_dir, saved_root)
            suffix = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:8]
            stems[checkpoint_dir] = f"{base_stem}__{suffix}"

    return stems


def read_optional_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as file_obj:
            return json.load(file_obj)
    except Exception as exc:  # pragma: no cover - defensive metadata handling
        return {"_error": f"Failed to read {path.name}: {exc}"}


def write_json(payload: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as out_file:
        json.dump(payload, out_file, indent=2, ensure_ascii=True)
        out_file.write("\n")
    temp_path.replace(output_path)


def run_end2end_once(
    checkpoint_dir: Path,
    dataset_name: str,
    input_path: Path,
    batch_size: int,
    gpu_id: str,
    python_executable: str,
    end2end_path: Path,
    log_path: Path,
) -> Dict[str, Any]:
    cmd = [
        python_executable,
        str(end2end_path),
        "--input",
        str(input_path),
        "--compressor_model_path",
        str(checkpoint_dir),
        "--batch_size",
        str(batch_size),
        "--reader_batch_size",
        str(batch_size),
        "--k",
        str(FIXED_K),
        "--t_doc",
        str(FIXED_T_DOC),
        "--min_delta",
        str(FIXED_MIN_DELTA),
        "--compress_strategy",
        FIXED_COMPRESS_STRATEGY,
        "--recall_min_keep_ratio",
        str(FIXED_RECALL_MIN_KEEP_RATIO),
        "--recall_max_keep_ratio",
        str(FIXED_RECALL_MAX_KEEP_RATIO),
        "--recall_min_keep",
        str(FIXED_RECALL_MIN_KEEP),
    ]
    if FIXED_HARD_GATE:
        cmd.append("--hard_gate")

    started_at = iso_now()
    start_perf = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"$ {shell_join(cmd)}\n")
        log_file.write(f"# gpu_id={gpu_id}\n")
        log_file.write(f"# dataset={dataset_name}\n")
        log_file.write(f"# batch_size={batch_size}\n")
        log_file.write(f"# k={FIXED_K}\n")
        log_file.write(f"# t_doc={FIXED_T_DOC}\n")
        log_file.write(f"# min_delta={FIXED_MIN_DELTA}\n")
        log_file.write(f"# hard_gate={FIXED_HARD_GATE}\n")
        log_file.write(f"# compress_strategy={FIXED_COMPRESS_STRATEGY}\n")
        log_file.write(f"# recall_min_keep_ratio={FIXED_RECALL_MIN_KEEP_RATIO}\n")
        log_file.write(f"# recall_max_keep_ratio={FIXED_RECALL_MAX_KEEP_RATIO}\n")
        log_file.write(f"# recall_min_keep={FIXED_RECALL_MIN_KEEP}\n")
        log_file.write(f"# started_at={started_at}\n\n")
        log_file.flush()

        completed = subprocess.run(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            check=False,
        )

    finished_at = iso_now()
    runtime_sec = round(time.perf_counter() - start_perf, 2)
    metrics, saw_final_header, log_tail = parse_log_metrics(log_path)
    parsed_successfully = saw_final_header and all(key in metrics for key in REQUIRED_METRIC_KEYS)

    error_message = None
    if completed.returncode != 0:
        error_message = f"end2end.py exited with code {completed.returncode}."
    elif not parsed_successfully:
        error_message = "Could not parse final evaluation metrics from the log."

    result = {
        "dataset_name": dataset_name,
        "input_path": str(input_path),
        "batch_size": batch_size,
        "reader_batch_size": batch_size,
        "k": FIXED_K,
        "t_doc": FIXED_T_DOC,
        "min_delta": FIXED_MIN_DELTA,
        "hard_gate": FIXED_HARD_GATE,
        "compress_strategy": FIXED_COMPRESS_STRATEGY,
        "recall_min_keep_ratio": FIXED_RECALL_MIN_KEEP_RATIO,
        "recall_max_keep_ratio": FIXED_RECALL_MAX_KEEP_RATIO,
        "recall_min_keep": FIXED_RECALL_MIN_KEEP,
        "gpu_id": str(gpu_id),
        "command": cmd,
        "command_shell": shell_join(cmd),
        "exit_code": completed.returncode,
        "status": "success" if error_message is None else "failed",
        "started_at": started_at,
        "finished_at": finished_at,
        "runtime_sec": runtime_sec,
        "metrics": metrics,
        "log_path": str(log_path),
        "saw_final_header": saw_final_header,
    }
    if error_message is not None:
        result["error"] = error_message
        result["log_tail"] = log_tail

    return result


def build_checkpoint_payload(
    checkpoint_dir: Path,
    saved_root: Path,
    output_stem: str,
    output_json_path: Path,
    dataset_specs: Sequence[Dict[str, Any]],
    batch_sizes: Sequence[int],
    gpu_id: str,
    python_executable: str,
    end2end_path: Path,
) -> Dict[str, Any]:
    relative_path = relative_path_text(checkpoint_dir, saved_root)
    selection_metrics_path = checkpoint_dir / "selection_metrics.json"

    return {
        "checkpoint": {
            "path": str(checkpoint_dir),
            "relative_path": relative_path,
            "experiment_dir": checkpoint_dir.parent.name,
            "checkpoint_dir": checkpoint_dir.name,
            "output_stem": output_stem,
            "output_json": str(output_json_path),
            "custom_config_path": str(checkpoint_dir / "custom_config.json"),
            "pytorch_model_path": str(checkpoint_dir / "pytorch_model.bin"),
            "training_args_path": str(checkpoint_dir / "training_args.bin"),
            "selection_metrics_path": str(selection_metrics_path) if selection_metrics_path.is_file() else None,
            "selection_metrics": read_optional_json(selection_metrics_path),
        },
        "config": {
            "python": python_executable,
            "end2end_script": str(end2end_path),
            "inputs": [
                {"name": dataset_spec["name"], "path": str(dataset_spec["path"])}
                for dataset_spec in dataset_specs
            ],
            "batch_sizes": list(batch_sizes),
            "reader_batch_size_equals_batch_size": True,
            "k": FIXED_K,
            "t_doc": FIXED_T_DOC,
            "min_delta": FIXED_MIN_DELTA,
            "hard_gate": FIXED_HARD_GATE,
            "compress_strategy": FIXED_COMPRESS_STRATEGY,
            "recall_min_keep_ratio": FIXED_RECALL_MIN_KEEP_RATIO,
            "recall_max_keep_ratio": FIXED_RECALL_MAX_KEEP_RATIO,
            "recall_min_keep": FIXED_RECALL_MIN_KEEP,
            "gpu_id": str(gpu_id),
        },
        "runs": [],
        "summary": {
            "status": "running",
            "total_runs": len(dataset_specs) * len(batch_sizes),
            "completed_runs": 0,
            "success_runs": 0,
            "failed_runs": 0,
            "pending_runs": len(dataset_specs) * len(batch_sizes),
            "started_at": None,
            "finished_at": None,
            "runtime_sec": None,
        },
    }


def log_message(print_lock: threading.Lock, message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    with print_lock:
        print(f"[{timestamp}] {message}", flush=True)


def evaluate_checkpoint(
    checkpoint_dir: Path,
    job_index: int,
    total_jobs: int,
    saved_root: Path,
    output_stem: str,
    dataset_specs: Sequence[Dict[str, Any]],
    batch_sizes: Sequence[int],
    gpu_id: str,
    python_executable: str,
    end2end_path: Path,
    results_dir: Path,
    print_lock: threading.Lock,
) -> tuple[Dict[str, Any], Path]:
    output_json_path = results_dir / f"{output_stem}.json"
    log_dir = results_dir / "logs" / output_stem
    checkpoint_timer = time.perf_counter()
    started_at = iso_now()

    payload = build_checkpoint_payload(
        checkpoint_dir=checkpoint_dir,
        saved_root=saved_root,
        output_stem=output_stem,
        output_json_path=output_json_path,
        dataset_specs=dataset_specs,
        batch_sizes=batch_sizes,
        gpu_id=gpu_id,
        python_executable=python_executable,
        end2end_path=end2end_path,
    )
    payload["summary"]["started_at"] = started_at
    write_json(payload, output_json_path)

    total_runs = payload["summary"]["total_runs"]
    relative_path = payload["checkpoint"]["relative_path"]

    try:
        run_index = 0
        for dataset_spec in dataset_specs:
            dataset_name = dataset_spec["name"]
            input_path = dataset_spec["path"]
            for batch_size in batch_sizes:
                run_index += 1
                log_path = log_dir / f"{dataset_name}__bs{batch_size}.log"
                log_message(
                    print_lock,
                    (
                        f"[GPU {gpu_id}] [{job_index}/{total_jobs}] {relative_path} "
                        f"-> {dataset_name}, batch_size={batch_size}"
                    ),
                )
                run_result = run_end2end_once(
                    checkpoint_dir=checkpoint_dir,
                    dataset_name=dataset_name,
                    input_path=input_path,
                    batch_size=batch_size,
                    gpu_id=gpu_id,
                    python_executable=python_executable,
                    end2end_path=end2end_path,
                    log_path=log_path,
                )
                run_result["run_index"] = run_index
                payload["runs"].append(run_result)

                success_runs = sum(1 for item in payload["runs"] if item["status"] == "success")
                failed_runs = len(payload["runs"]) - success_runs
                payload["summary"]["completed_runs"] = len(payload["runs"])
                payload["summary"]["success_runs"] = success_runs
                payload["summary"]["failed_runs"] = failed_runs
                payload["summary"]["pending_runs"] = total_runs - len(payload["runs"])
                write_json(payload, output_json_path)

                result_suffix = ""
                if run_result["status"] == "success":
                    exact_match = run_result["metrics"].get("exact_match_pct", "NA")
                    f1_score = run_result["metrics"].get("f1_pct", "NA")
                    result_suffix = f"success (EM={exact_match}, F1={f1_score})"
                else:
                    result_suffix = f"failed ({run_result.get('error', 'unknown error')})"

                log_message(
                    print_lock,
                    (
                        f"[GPU {gpu_id}] [{job_index}/{total_jobs}] {relative_path} "
                        f"<- {dataset_name}, batch_size={batch_size}: {result_suffix}"
                    ),
                )

        payload["summary"]["status"] = (
            "success" if all(item["status"] == "success" for item in payload["runs"]) else "failed"
        )
    except Exception as exc:  # pragma: no cover - defensive checkpoint level guard
        payload["summary"]["status"] = "crashed"
        payload["fatal_error"] = {
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        log_message(
            print_lock,
            f"[GPU {gpu_id}] [{job_index}/{total_jobs}] {relative_path} crashed: {exc}",
        )
    finally:
        success_runs = sum(1 for item in payload["runs"] if item["status"] == "success")
        failed_runs = sum(1 for item in payload["runs"] if item["status"] != "success")
        payload["summary"]["completed_runs"] = len(payload["runs"])
        payload["summary"]["success_runs"] = success_runs
        payload["summary"]["failed_runs"] = failed_runs
        payload["summary"]["pending_runs"] = total_runs - len(payload["runs"])
        payload["summary"]["finished_at"] = iso_now()
        payload["summary"]["runtime_sec"] = round(time.perf_counter() - checkpoint_timer, 2)
        if payload["summary"]["status"] == "running":
            payload["summary"]["status"] = (
                "success"
                if failed_runs == 0 and len(payload["runs"]) == total_runs
                else "failed"
            )
        write_json(payload, output_json_path)

    return payload, output_json_path


def gpu_worker(
    gpu_id: str,
    task_queue: queue.Queue,
    total_jobs: int,
    saved_root: Path,
    output_stems: Dict[Path, str],
    dataset_specs: Sequence[Dict[str, Any]],
    batch_sizes: Sequence[int],
    results_dir: Path,
    end2end_path: Path,
    python_executable: str,
    outcomes: List[Dict[str, Any]],
    outcomes_lock: threading.Lock,
    print_lock: threading.Lock,
) -> None:
    while True:
        try:
            job_index, checkpoint_dir = task_queue.get_nowait()
        except queue.Empty:
            return

        relative_path = relative_path_text(checkpoint_dir, saved_root)
        output_json_path = results_dir / f"{output_stems[checkpoint_dir]}.json"
        outcome = {
            "job_index": job_index,
            "checkpoint_relative_path": relative_path,
            "output_json": str(output_json_path),
            "status": "unknown",
            "success_runs": 0,
            "failed_runs": 0,
            "pending_runs": 0,
        }

        try:
            log_message(
                print_lock,
                f"[GPU {gpu_id}] Starting checkpoint {job_index}/{total_jobs}: {relative_path}",
            )
            payload, output_json_path = evaluate_checkpoint(
                checkpoint_dir=checkpoint_dir,
                job_index=job_index,
                total_jobs=total_jobs,
                saved_root=saved_root,
                output_stem=output_stems[checkpoint_dir],
                dataset_specs=dataset_specs,
                batch_sizes=batch_sizes,
                gpu_id=gpu_id,
                python_executable=python_executable,
                end2end_path=end2end_path,
                results_dir=results_dir,
                print_lock=print_lock,
            )
            summary = payload["summary"]
            outcome = {
                "job_index": job_index,
                "checkpoint_relative_path": relative_path,
                "output_json": str(output_json_path),
                "status": summary["status"],
                "success_runs": summary["success_runs"],
                "failed_runs": summary["failed_runs"],
                "pending_runs": summary["pending_runs"],
            }
            log_message(
                print_lock,
                (
                    f"[GPU {gpu_id}] Finished checkpoint {job_index}/{total_jobs}: {relative_path} "
                    f"-> {summary['status']}"
                ),
            )
        except Exception as exc:  # pragma: no cover - defensive worker guard
            outcome["status"] = "crashed"
            log_message(
                print_lock,
                (
                    f"[GPU {gpu_id}] Unexpected worker failure for {relative_path}: {exc}\n"
                    f"{traceback.format_exc()}"
                ),
            )
        finally:
            with outcomes_lock:
                outcomes.append(outcome)
            task_queue.task_done()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    saved_root = Path(args.saved_root).expanduser().resolve()
    if not saved_root.exists():
        raise SystemExit(f"Saved root not found: {saved_root}")

    end2end_path = Path(args.end2end_script).expanduser().resolve()
    if not end2end_path.exists():
        raise SystemExit(f"end2end.py not found: {end2end_path}")

    input_paths = [Path(path).expanduser().resolve() for path in args.inputs]
    for input_path in input_paths:
        if not input_path.exists():
            raise SystemExit(f"Input file not found: {input_path}")

    batch_sizes = list(args.batch_sizes)
    for batch_size in batch_sizes:
        if batch_size <= 0:
            raise SystemExit(f"Batch size must be > 0, got: {batch_size}")

    gpu_ids = [str(gpu_id).strip() for gpu_id in args.gpu_ids if str(gpu_id).strip()]
    gpu_ids = list(dict.fromkeys(gpu_ids))
    if not gpu_ids:
        raise SystemExit("At least one GPU id is required.")

    results_dir = Path(args.results_dir).expanduser().resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = build_dataset_specs(input_paths)
    checkpoint_dirs = discover_checkpoint_dirs(saved_root)
    if not checkpoint_dirs:
        raise SystemExit(f"No runnable checkpoint directories found under: {saved_root}")

    output_stems = build_output_stems(checkpoint_dirs, saved_root)

    print("=" * 80)
    print(f"Saved root: {saved_root}")
    print(f"Discovered checkpoints: {len(checkpoint_dirs)}")
    print(f"Results directory: {results_dir}")
    print(f"Python: {args.python}")
    print(f"end2end.py: {end2end_path}")
    print(f"GPU worker pool: {', '.join(gpu_ids)}")
    print(f"Fixed k: {FIXED_K}")
    print(f"Fixed t_doc: {FIXED_T_DOC}")
    print(f"Fixed min_delta: {FIXED_MIN_DELTA}")
    print(f"Fixed hard_gate: {FIXED_HARD_GATE}")
    print(f"Fixed compress_strategy: {FIXED_COMPRESS_STRATEGY}")
    print(f"Fixed recall_min_keep_ratio: {FIXED_RECALL_MIN_KEEP_RATIO}")
    print(f"Fixed recall_max_keep_ratio: {FIXED_RECALL_MAX_KEEP_RATIO}")
    print(f"Fixed recall_min_keep: {FIXED_RECALL_MIN_KEEP}")
    print(f"Batch sizes: {', '.join(str(batch_size) for batch_size in batch_sizes)}")
    print(
        "Datasets: "
        + ", ".join(f"{dataset_spec['name']}={dataset_spec['path']}" for dataset_spec in dataset_specs)
    )
    print("=" * 80)

    task_queue: queue.Queue = queue.Queue()
    for job_index, checkpoint_dir in enumerate(checkpoint_dirs, start=1):
        task_queue.put((job_index, checkpoint_dir))

    outcomes: List[Dict[str, Any]] = []
    outcomes_lock = threading.Lock()
    print_lock = threading.Lock()
    worker_threads: List[threading.Thread] = []

    for gpu_id in gpu_ids:
        worker = threading.Thread(
            target=gpu_worker,
            args=(
                gpu_id,
                task_queue,
                len(checkpoint_dirs),
                saved_root,
                output_stems,
                dataset_specs,
                batch_sizes,
                results_dir,
                end2end_path,
                args.python,
                outcomes,
                outcomes_lock,
                print_lock,
            ),
            name=f"gpu-worker-{gpu_id}",
        )
        worker.start()
        worker_threads.append(worker)

    for worker in worker_threads:
        worker.join()

    outcomes.sort(key=lambda item: item["job_index"])
    checkpoint_successes = sum(1 for item in outcomes if item["status"] == "success")
    checkpoint_failures = len(outcomes) - checkpoint_successes
    run_successes = sum(item["success_runs"] for item in outcomes)
    run_failures = sum(item["failed_runs"] for item in outcomes)
    pending_runs = sum(item["pending_runs"] for item in outcomes)
    expected_runs = len(checkpoint_dirs) * len(dataset_specs) * len(batch_sizes)

    print("-" * 80)
    print("Sweep complete.")
    print(f"Checkpoints: total={len(checkpoint_dirs)}, success={checkpoint_successes}, failed={checkpoint_failures}")
    print(
        f"Runs: expected={expected_runs}, success={run_successes}, "
        f"failed={run_failures}, pending={pending_runs}"
    )
    print(f"Per-checkpoint JSON outputs are in: {results_dir}")

    failed_outcomes = [item for item in outcomes if item["status"] != "success"]
    if failed_outcomes:
        print("Failed checkpoints:")
        for item in failed_outcomes:
            print(
                f"  - {item['checkpoint_relative_path']} -> {item['status']} "
                f"(results: {item['output_json']})"
            )
        raise SystemExit(1)


if __name__ == "__main__":
    main()

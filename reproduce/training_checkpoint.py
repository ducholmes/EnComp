"""Checkpoint transactions, resumable RNG state, and offline LoRA export."""

import hashlib
import json
import math
import os
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


FORMAT_VERSION = 1
CHECKPOINT_INTERVAL = 300
FILES_MANIFEST = "checkpoint_files.json"


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def checked_file_size(path, expected_size=None):
    try:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if not stream.read(1) or (expected_size is not None and size != expected_size):
                raise ValueError(f"{path}: invalid size {size}, expected {expected_size or 'non-empty file'}")
    except OSError as error:
        raise OSError(f"Could not read checkpoint file {path}: {error}") from error
    return size


def record_checkpoint_files(run_dir, ranking):
    paths = ["last.pt", *(f"snapshots/{entry['snapshot']}" for entry in ranking)]
    sizes = {name: checked_file_size(run_dir / name) for name in paths}
    write_json(run_dir / FILES_MANIFEST, sizes)


def _atomic_write(path, mode, write, *, verify=False):
    kwargs = {"encoding": "utf-8"} if mode == "w" else {}
    temporary_path = None
    try:
        with NamedTemporaryFile(mode=mode, dir=path.parent, prefix=f".{path.name}.",
                                suffix=".tmp", delete=False, **kwargs) as handle:
            temporary_path = Path(handle.name)
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
            if verify:
                size = os.fstat(handle.fileno()).st_size
        os.replace(temporary_path, path)
        if verify:
            checked_file_size(path, size)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_json(path, payload):
    _atomic_write(path, "w", lambda handle: json.dump(payload, handle, indent=2))


def save_tensors(path, payload, *, verify=False):
    import torch

    _atomic_write(path, "wb", lambda handle: torch.save(payload, handle), verify=verify)


def load_tensors(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


@contextmanager
def run_lock(run_dir):
    """An OS lock releases when a process dies, including during a checkpoint write."""
    with (run_dir / ".run.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if not handle.tell():
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"Run directory is already in use: {run_dir}") from error
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Run directory is already in use: {run_dir}") from error
        yield


def file_fingerprint(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def input_fingerprints(args):
    fingerprints = {"train": file_fingerprint(args.data_path)}
    if args.val_data_path:
        fingerprints["validation"] = file_fingerprint(args.val_data_path)
    if getattr(args, "teacher_model_path", None):
        teacher_dir = Path(args.teacher_model_path)
        for name in ("custom_config.json", "pytorch_model.bin"):
            fingerprints[f"teacher/{name}"] = file_fingerprint(teacher_dir / name)
    return fingerprints


def tokenizer_fingerprints(run_dir, names):
    return {
        path.relative_to(run_dir).as_posix(): file_fingerprint(path)
        for name in names for path in sorted((run_dir / name).rglob("*")) if path.is_file()
    }


def _collator_rng(profile):
    if profile == "train_m3_l":
        from data_load_a import rng
    else:
        from amortized_data import rng
    return rng


def capture_rng(profile, device):
    import numpy as np
    import torch

    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "collator": _collator_rng(profile).getstate(),
    }


def restore_rng(state, profile):
    import numpy as np
    import torch

    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    _collator_rng(profile).setstate(state["collator"])


def save_candidate(run_dir, model, epoch, metrics, selection_key, ranking, limit, *, verify=False):
    """Stage a ranked snapshot. The resume checkpoint commits the new ranking."""
    if not limit or metrics is None:
        return ranking, None
    key = selection_key(metrics)
    if not all(math.isfinite(value) for value in key):
        return ranking, None
    if len(ranking) >= limit and key <= tuple(ranking[-1]["selection_key"]):
        return ranking, None

    snapshot_dir = run_dir / "snapshots"
    snapshot_dir.mkdir(exist_ok=True)
    name = f"epoch_{epoch:03d}.pt"
    save_tensors(snapshot_dir / name, {
        "epoch": epoch,
        "metrics": metrics,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
    }, verify=verify)
    entry = {"epoch": epoch, "metrics": metrics, "selection_key": key, "snapshot": name}
    ranked = sorted([*ranking, entry], key=lambda item: tuple(item["selection_key"]), reverse=True)
    evicted = ranked.pop() if len(ranked) > limit else None
    return ranked, evicted


def load_checkpoint(run_dir):
    path = run_dir / "last.pt"
    if not path.is_file():
        raise ValueError(f"No resumable checkpoint at {path}")
    checkpoint = load_tensors(path)
    if checkpoint.get("version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported resume checkpoint format: {path}")
    if checkpoint["manifest"] != file_fingerprint(run_dir / "run.json"):
        raise ValueError("run.json has changed since the checkpoint was written")
    for entry in checkpoint["progress"]["ranking"]:
        epoch = entry["epoch"]
        if type(epoch) is not int or epoch < 1 or entry["snapshot"] != f"epoch_{epoch:03d}.pt":
            raise ValueError("Invalid ranked snapshot reference in last.pt")
    return checkpoint


def export_models(run_dir, args, checkpoint, which):
    import torch
    from transformers import AutoTokenizer
    from reproduce.train_profiles import build_model

    progress = checkpoint["progress"]
    latest_weights = None
    if which == "latest":
        epoch = progress["epoch"] + bool(progress["batches"])
        name = f"latest_epoch_{epoch}_step_{progress['global_step']}"
        targets = [(name, {"epoch": epoch, "global_step": progress["global_step"]}, None)]
        latest_weights = checkpoint["model"]
    else:
        targets = [
            (f"rank_{rank}_epoch_{entry['epoch']}",
             {"rank": rank, "epoch": entry["epoch"], "metrics": entry["metrics"]}, entry["snapshot"])
            for rank, entry in enumerate(progress["ranking"], start=1)
        ]
        if not targets:
            raise ValueError("No ranked snapshots. Use export --which latest for the latest checkpoint.")
    checkpoint.clear()

    export_root = run_dir / "exports"
    export_root.mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer")
    ranking = []
    for name, metadata, snapshot_name in targets:
        destination = export_root / name
        if destination.exists():
            marker = destination / "export.json"
            if not marker.is_file() or read_json(marker) != metadata:
                raise FileExistsError(f"Export already exists at {destination}")
        else:
            if snapshot_name is None:
                weights = latest_weights
                latest_weights = None
            else:
                weights = load_tensors(run_dir / "snapshots" / snapshot_name)["state_dict"]
            with torch.no_grad():
                model = build_model(args, export=True)
                model.load_state_dict(weights, strict=True, assign=True)
                del weights
                model.eval()
                model.bert = model.bert.merge_and_unload(safe_merge=True)

            with TemporaryDirectory(prefix=f".{name}.", dir=export_root) as temporary:
                staged = Path(temporary) / name
                model.save_pretrained(staged)
                tokenizer.save_pretrained(staged)
                torch.save(dict(vars(args)), staged / "training_args.bin")
                if "metrics" in metadata:
                    write_json(staged / "selection_metrics.json", metadata["metrics"])
                write_json(staged / "export.json", metadata)
                staged.rename(destination)
            del model
        print(f"Exported {destination}", flush=True)
        if "rank" in metadata:
            ranking.append({**metadata, "path": str(destination)})

    if ranking:
        write_json(export_root / "checkpoint_ranking.json", ranking)

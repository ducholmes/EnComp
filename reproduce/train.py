"""Start, resume, or export a reproducible EnComp training run."""

import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ENCOMP = Path(__file__).resolve().parents[1]
if str(ENCOMP) not in sys.path:
    sys.path.insert(0, str(ENCOMP))

from reproduce import train_profiles as profiles
from reproduce import training_checkpoint as checkpoints


def hash_seed(text):
    if not text.isascii() or not text.isdecimal() or int(text) > 4294967295:
        raise argparse.ArgumentTypeError("must be an integer from 0 to 4294967295")
    return int(text)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="Create a new training run.")
    start.add_argument("--profile", choices=profiles.PROFILES, required=True)
    start.add_argument("--run-dir", type=Path, required=True)
    start.add_argument("--python-hash-seed", type=hash_seed, required=True)
    if argv[:1] == ["start"]:
        profile_hint = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        profile_hint.add_argument("--profile", choices=profiles.PROFILES)
        known, _ = profile_hint.parse_known_args(argv[1:])
        if known.profile:
            profiles.profile_parser(start, known.profile)
    resume = commands.add_parser("resume", help="Continue from the latest committed checkpoint.")
    resume.add_argument("--run-dir", type=Path, required=True)
    export = commands.add_parser("export", help="Merge selected checkpoints for CPU export.")
    export.add_argument("--run-dir", type=Path, required=True)
    export.add_argument("--which", choices=("selected", "latest"), default="selected")
    return parser.parse_args(argv)


def training_options(cli):
    options = {key: value for key, value in vars(cli).items() if key not in {"command", "run_dir"}}
    for key in ("data_path", "val_data_path", "teacher_model_path"):
        if options.get(key) is not None:
            options[key] = str(options[key].resolve(strict=True))
    if Path(options["model_name"]).is_dir():
        options["model_name"] = str(Path(options["model_name"]).resolve())

    positive = (
        "num_epochs", "per_device_batch_size", "gradient_accumulation_steps", "max_seq_length",
        "max_sents_for_removal", "val_max_seq_length", "val_infer_batch_size",
        "teacher_max_seq_length", "teacher_micro_batch_size",
    )
    for key in positive:
        if options.get(key) is not None and options[key] < 1:
            raise ValueError(f"--{key} must be positive")
    for key in ("num_workers", "top_k_checkpoints", "warmup_steps"):
        if options.get(key, 0) < 0:
            raise ValueError(f"--{key} cannot be negative")
    if options["data_path"] == options["val_data_path"]:
        raise ValueError("Training and validation must be different files")
    return options


def runtime_identity(runtime, profile):
    import torch

    _, device, amp_dtype, use_amp, use_scaler, teacher_device = runtime
    packages = ["torch", "transformers", "peft", "numpy", "tokenizers"]
    if profile == profiles.LEGACY:
        packages.append("spacy")
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "packages": {package: importlib.metadata.version(package) for package in packages},
        "multiprocessing": multiprocessing.get_start_method(),
        "device": str(device),
        "teacher_device": str(teacher_device),
        "cuda_version": torch.version.cuda,
        "cuda_devices": [
            [torch.cuda.get_device_name(i), *torch.cuda.get_device_capability(i)]
            for i in range(torch.cuda.device_count())
        ] if device.type == "cuda" else [],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "amp_dtype": str(amp_dtype),
        "use_amp": use_amp,
        "use_scaler": use_scaler,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def model_identity(profile):
    student = profile.model.bert.get_base_model()
    config = student.config
    teacher_config = profile.teacher_model.bert.config if profile.teacher_model is not None else None

    def config_digest(value):
        if value is None:
            return None
        encoded = json.dumps(value.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    return {
        "student_config": config_digest(config),
        "teacher_config": config_digest(teacher_config),
        "base_revision": getattr(config, "_commit_hash", None),
        "student_attention": getattr(config, "_attn_implementation", None),
        "student_gradient_checkpointing": bool(getattr(student, "is_gradient_checkpointing", False)),
        "base_dtype": str(next(student.parameters()).dtype),
        "teacher_attention": getattr(teacher_config, "_attn_implementation", None),
        "teacher_dtype": (str(next(profile.teacher_model.parameters()).dtype)
                          if profile.teacher_model is not None else None),
        "trainable_parameters": [name for name, parameter in profile.model.named_parameters()
                                 if parameter.requires_grad],
    }


def augmentation_identity(profile):
    if profile == profiles.LEGACY:
        import data_load_a as data

        return {
            "training": {
                "gate": data.OVERALL_AUGMENTATION_PROB,
                "extra_drop_critical": data.DROP_EXTRA_CRITICAL_PROB,
                "extra_drop_noncritical": data.DROP_EXTRA_NONCRIT_PROB,
                "punctuation": data.PUNCTUATION_INSERTION_PROB,
                "prefix": data.START_END_INSERTION_PROB,
                "suffix": data.START_END_INSERTION_PROB,
            },
            "validation": False,
        }
    return {"training": {"gate": 1.0, **profiles.AMORTIZED_AUGMENTATION}, "validation": False}


def save_tokenizers(run_dir, profile):
    tokenizers = {"tokenizer": profile.tokenizer}
    if profile.teacher_tokenizer is not None:
        tokenizers["teacher_tokenizer"] = profile.teacher_tokenizer
    with TemporaryDirectory(prefix=".tokenizers.", dir=run_dir) as temp:
        for name, tokenizer in tokenizers.items():
            tokenizer.save_pretrained(Path(temp) / name)
        for name in tokenizers:
            (Path(temp) / name).rename(run_dir / name)
    return list(tokenizers)


def train_epochs(args, run_dir, profile, device, use_scaler, checkpoint):
    import torch
    from tqdm.auto import tqdm
    from transformers import get_linear_schedule_with_warmup

    model = profile.model
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_options = {"lr": args.lr, "eps": args.adam_epsilon}
    weight_decay = getattr(args, "weight_decay", None)
    if weight_decay is not None:
        optimizer_options["weight_decay"] = weight_decay
    optimizer = torch.optim.AdamW(parameters, **optimizer_options)
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_scaler)
    num_batches = len(profile.train_loader)
    accumulation = args.gradient_accumulation_steps
    # The loop also updates on the final batch of an incomplete accumulation window.
    updates_per_epoch = (num_batches + accumulation - 1) // accumulation
    total_steps = updates_per_epoch * args.num_epochs
    if checkpoint is not None:
        saved_total_steps = checkpoint.get("scheduler_total_steps")
        if saved_total_steps is None:
            saved_total_steps = max(1, num_batches // accumulation) * args.num_epochs
        if saved_total_steps != total_steps:
            raise ValueError(
                f"Checkpoint used {saved_total_steps} scheduler steps, but the corrected schedule uses "
                f"{total_steps}. Start a new run to use the corrected schedule."
            )
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)
    manifest_fingerprint = checkpoints.file_fingerprint(run_dir / "run.json")
    checkpoint_path = run_dir / "last.pt"

    progress = {"epoch": 0, "batches": 0, "global_step": 0, "train_loss": 0.0, "ranking": []}
    epoch_rng = resume_rng = None
    if checkpoint is not None:
        model.load_state_dict(checkpoint.pop("model"), strict=True)
        scheduler.load_state_dict(checkpoint.pop("scheduler"))
        optimizer.load_state_dict(checkpoint.pop("optimizer"))
        scaler.load_state_dict(checkpoint.pop("scaler"))
        progress = checkpoint["progress"]
        epoch_rng, resume_rng = checkpoint["epoch_rng"], checkpoint["rng"]
        if not 0 <= progress["batches"] <= num_batches:
            raise ValueError("Checkpoint batch cursor exceeds the current DataLoader length")
        if progress["batches"] and epoch_rng is None:
            raise ValueError("Mid-epoch checkpoint is missing its DataLoader RNG state")
        for entry in progress["ranking"]:
            if not (run_dir / "snapshots" / entry["snapshot"]).is_file():
                raise ValueError(f"Missing ranked snapshot: {entry['snapshot']}")
        print(f"Resume at epoch {progress['epoch'] + 1}, batch {progress['batches']}, "
              f"global_step {progress['global_step']}", flush=True)

    verify_checkpoint = True
    verify_snapshot = True

    def save():
        nonlocal verify_checkpoint
        checkpoints.save_tensors(checkpoint_path, {
            "version": checkpoints.FORMAT_VERSION,
            "manifest": manifest_fingerprint,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scheduler_total_steps": total_steps,
            "scaler": scaler.state_dict(),
            "progress": progress,
            "epoch_rng": epoch_rng,
            "rng": checkpoints.capture_rng(args.profile, device),
        }, verify=verify_checkpoint)
        verify_checkpoint = False
        print(f"Saved checkpoint at global_step={progress['global_step']}: {checkpoint_path}", flush=True)

    if progress["epoch"] >= args.num_epochs:
        checkpoints.record_checkpoint_files(run_dir, progress["ranking"])
        print(f"Run already completed all {args.num_epochs} epochs", flush=True)
        return

    for epoch in range(progress["epoch"], args.num_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        cursor = progress["batches"]
        if resume_rng is not None:
            checkpoints.restore_rng(epoch_rng if 0 < cursor < num_batches else resume_rng, args.profile)
        if cursor == 0:
            epoch_rng = checkpoints.capture_rng(args.profile, device)

        if cursor < num_batches:
            batches = iter(profile.train_loader)
            if cursor:
                for _ in range(cursor):
                    next(batches)
                checkpoints.restore_rng(resume_rng, args.profile)
            with tqdm(total=num_batches, initial=cursor, desc=f"Epoch {epoch + 1}/{args.num_epochs}") as bar:
                for step, batch in enumerate(batches, start=cursor + 1):
                    try:
                        loss = profile.loss(batch)
                        scaler.scale(loss / accumulation).backward()
                    except Exception as error:
                        raise RuntimeError(f"Training failed at epoch {epoch + 1}, batch {step}") from error
                    progress["train_loss"] += loss.detach().item()
                    progress["batches"] = step
                    update = step % accumulation == 0 or step == num_batches
                    if update:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        progress["global_step"] += 1
                    del loss, batch
                    bar.update()
                    bar.set_postfix(loss=f"{progress['train_loss'] / step:.4f}",
                                    step=progress["global_step"], lr=f"{scheduler.get_last_lr()[0]:.2e}")
                    if update and progress["global_step"] % checkpoints.CHECKPOINT_INTERVAL == 0:
                        save()
            del batches

        resume_rng = None
        print(f"Epoch {epoch + 1}: mean training loss = {progress['train_loss'] / num_batches:.6f}", flush=True)
        metrics = profile.validate() if profile.validate else None
        if metrics is None and args.profile != profiles.LEGACY and epoch + 1 == args.num_epochs:
            # Match amortized's final-epoch ranking fallback when there is no validation set.
            metrics = {key: 0 for key in (
                "critical_coverage", "doc_positive_recall", "critical_recall", "sentence_precision",
                "sentence_retention_rate", "positive_docs", "valid_critical_sentences",
                "predicted_positive_sentences", "valid_sentences",
            )}
        ranking, evicted = checkpoints.save_candidate(
            run_dir, model, epoch + 1, metrics, profile.selection_key, progress["ranking"], profile.top_k,
            verify=verify_snapshot,
        )
        if ranking is not progress["ranking"]:
            verify_snapshot = False
        progress.update(epoch=epoch + 1, batches=0, train_loss=0.0, ranking=ranking)
        epoch_rng = None
        save()
        if evicted:
            (run_dir / "snapshots" / evicted["snapshot"]).unlink(missing_ok=True)
        if ranking:
            best = ranking[0]
            print(f"Best snapshot: epoch {best['epoch']}, metrics {best['metrics']}", flush=True)

    checkpoints.record_checkpoint_files(run_dir, progress["ranking"])
    print(f"Training complete. Resume checkpoint: {checkpoint_path}", flush=True)


def run_worker(cli, run_dir, seed):
    if os.environ.get("PYTHONHASHSEED") != str(seed) or sys.flags.ignore_environment:
        raise ValueError("The worker must start with the run's PYTHONHASHSEED in its environment")
    if cli.command == "start":
        run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "run.json"
    with checkpoints.run_lock(run_dir):
        new_run = cli.command == "start"
        if new_run:
            if any(path.name != ".run.lock" for path in run_dir.iterdir()):
                raise FileExistsError(f"Run directory is not empty: {run_dir}. Use resume or a new directory.")
            options = training_options(cli)
            manifest = None
            checkpoint = None
        else:
            manifest = checkpoints.read_json(manifest_path)
            if manifest.get("version") != checkpoints.FORMAT_VERSION:
                raise ValueError("Unsupported run.json format")
            options = manifest["options"]
            if options["python_hash_seed"] != seed:
                raise ValueError("Run hash seed changed before the worker started")
            checkpoint = checkpoints.load_checkpoint(run_dir)
        args = argparse.Namespace(**options)
        print(f"Profile {args.profile}, PYTHONHASHSEED={seed}", flush=True)

        if not new_run:
            current_tokenizers = checkpoints.tokenizer_fingerprints(run_dir, manifest["tokenizer_dirs"])
            if current_tokenizers != manifest["tokenizers"]:
                raise ValueError("Saved tokenizer files changed since the run started")
        if cli.command == "export":
            checkpoints.export_models(run_dir, args, checkpoint, cli.which)
            return

        inputs = checkpoints.input_fingerprints(args)
        if not new_run and inputs != manifest["inputs"]:
            raise ValueError("Training data, validation data, or frozen teacher files have changed")
        runtime = profiles.load_profile(args)
        identity = runtime_identity(runtime, args.profile)
        if not new_run and identity != manifest["runtime"]:
            changed = sorted(key for key in identity if identity[key] != manifest["runtime"].get(key))
            raise ValueError(f"Training runtime changed: {', '.join(changed)}")

        augmentation = augmentation_identity(args.profile)
        if not new_run and augmentation != manifest["augmentation"]:
            raise ValueError("Augmentation settings changed since the run started")
        profile = profiles.prepare_training(args, runtime, tokenizer_source=None if new_run else run_dir)
        model_settings = model_identity(profile)
        if new_run:
            tokenizer_dirs = save_tokenizers(run_dir, profile)
            manifest = {
                "version": checkpoints.FORMAT_VERSION, "options": options, "inputs": inputs,
                "runtime": identity, "model": model_settings, "augmentation": augmentation,
                "tokenizer_dirs": tokenizer_dirs,
                "tokenizers": checkpoints.tokenizer_fingerprints(run_dir, tokenizer_dirs),
            }
            checkpoints.write_json(manifest_path, manifest)
        elif model_settings != manifest["model"]:
            raise ValueError("Model runtime or trainable parameters changed since the run started")

        _, device, amp_dtype, _, use_scaler, _ = runtime
        print(f"Device {device}, AMP dtype {amp_dtype}, GradScaler {use_scaler}", flush=True)
        train_epochs(args, run_dir, profile, device, use_scaler, checkpoint)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    worker = argv[:1] == ["--_worker"]
    if worker:
        argv.pop(0)
    cli = parse_args(argv)
    run_dir = cli.run_dir.resolve()
    try:
        if cli.command == "start":
            seed = cli.python_hash_seed
        else:
            seed = checkpoints.read_json(run_dir / "run.json")["options"]["python_hash_seed"]
        if not worker:
            environment = {**os.environ, "PYTHONHASHSEED": str(seed)}
            return subprocess.run([sys.executable, __file__, "--_worker", *argv], env=environment).returncode
        run_worker(cli, run_dir, seed)
    except (ValueError, OSError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

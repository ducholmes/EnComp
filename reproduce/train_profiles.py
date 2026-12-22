"""Model, data, and validation adapters for the three EnComp trainers."""

import functools
import json
import random
from dataclasses import dataclass
from pathlib import Path


LEGACY = "train_m3_l"
AMORTIZED = "train_m3_amortized"
CONSERVATIVE = "train_m3_amortized_conservative"
PROFILES = (LEGACY, AMORTIZED, CONSERVATIVE)

AMORTIZED_AUGMENTATION = {
    "extra_drop_critical": 0.10,
    "extra_drop_noncritical": 0.10,
    "punctuation": 0.20,
    "prefix": 0.05,
    "suffix": 0.05,
}
# Same vocabulary as data_load_a, with a fixed order and without importing its legacy RNG/spaCy setup.
PUNCTUATION = (",", ";", "/", "~", "•", "|", "→", "※", "◦", "‣")
PREFIXES = (
    "Context begins:", "Reference material:", "Background info:", "Source data:",
    "Content preview:", "Material extract:", "Text excerpt:", "Data source:",
)
SUFFIXES = (
    "End of context.", "Source complete.", "Reference ends.", "Data concludes.",
    "Content finished.", "Material ends.", "Text complete.", "Information ends.",
)


def profile_parser(parser, profile):
    legacy = profile == LEGACY
    parser.add_argument("data_path", type=Path, help="Grouped training JSON.")
    parser.add_argument("--val-data-path", type=Path, help="Separate grouped validation JSON.")
    parser.add_argument("--model_name", "-m", default="answerdotai/ModernBERT-large")
    parser.add_argument("--max_seq_length", type=int, default=2000 if legacy else 3072)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--gradient_checkpointing", nargs="?", const=True, default=legacy,
                        type=lambda value: value.strip().lower() not in {"0", "false", "no", "off"})
    attention = ("none", "sdpa", "flash_attention_2")
    parser.add_argument("--attn_implementation", choices=attention if legacy else (*attention, "eager"),
                        default="flash_attention_2")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8 if legacy else 2)
    parser.add_argument("--num_epochs", type=int, default=15 if legacy else 6)
    parser.add_argument("--per_device_batch_size", "-bs", type=int, default=1 if legacy else 24)
    parser.add_argument("--lr", type=float, default=8e-5 if legacy else 5e-5)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--labelf", action="store_true")

    if legacy:
        parser.add_argument("--precision", choices=("fp32", "auto", "bf16", "fp16"), default="fp32")
        parser.add_argument("--weight_decay", type=float, default=0.0)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--label_key", default="label")
        parser.add_argument("--checkvram", action="store_true")
    else:
        parser.add_argument("--split_seed", type=int, default=24)
        parser.add_argument("--max_sents_for_removal", type=int, default=60)
        parser.add_argument("--num_pooling_heads", type=int, default=8)
        parser.add_argument("--amp_dtype", choices=("auto", "bfloat16", "float16", "none"), default="auto")
        parser.add_argument("--weight_decay", type=float, help="AdamW weight decay. Defaults to PyTorch AdamW's value.")
        parser.add_argument("--val_infer_batch_size", type=int, default=24)
        parser.add_argument("--val_max_seq_length", type=int, default=3072)
        parser.add_argument("--val_t_doc", type=float, default=0.08)
        parser.add_argument("--val_min_delta", type=float, default=0.01)
        parser.add_argument("--val_hard_gate", nargs="?", const=True, default=True,
                            type=lambda value: value.strip().lower() not in {"0", "false", "no", "off"})
        parser.add_argument("--top_k_checkpoints", type=int, default=3)
        parser.add_argument("--distill_weight", type=float, default=1.0)
        parser.add_argument("--bce_weight", type=float, default=0.6 if profile == AMORTIZED else 0.75)

    if profile == AMORTIZED:
        parser.add_argument("--rank_margin", type=float, default=0.35)
        parser.add_argument("--rank_weight", type=float, default=1.5)
        parser.add_argument("--zero_anchor_weight", type=float, default=1.0)
        parser.add_argument("--bce_pos_weight", type=float, default=5.0)
    else:
        margins = (0.3, 0.2, 0.06) if legacy else (0.4, 0.4, 0.02)
        weights = (1.5, 2.0, 0.4) if legacy else (1.0, 1.0, 1.0)
        for name, default in zip(("margin_m1", "margin_m2", "margin_m3", "alpha", "beta", "gamma"),
                                 (*margins, *weights), strict=True):
            parser.add_argument(f"--{name}", type=float, default=default)

    if profile == CONSERVATIVE:
        parser.add_argument("--teacher_model_path", type=Path, required=True)
        parser.add_argument("--teacher_max_seq_length", type=int)
        parser.add_argument("--teacher_micro_batch_size", type=int, default=16)
        parser.add_argument("--teacher_device", choices=("auto", "cpu", "cuda"), default="auto")
        parser.add_argument("--teacher_attn_implementation", choices=("auto", *attention, "eager"), default="auto")
        parser.add_argument("--teacher_disable_title", action="store_true")
        parser.add_argument("--no_answer_zero_weight", type=float, default=1.0)
        parser.add_argument("--distill_on_unanswerable", action="store_true")
        parser.add_argument("--bce_pos_weight", type=float, default=6.0)


def read_training_data(args):
    def read(path):
        with Path(path).open(encoding="utf-8") as source:
            records = json.load(source)
        if not isinstance(records, list):
            raise ValueError(f"Expected a grouped JSON array in {path}")
        return records

    records = read(args.data_path)
    if args.profile == LEGACY and args.checkvram:
        records.sort(key=lambda record: len(record.get("full_context", "")), reverse=True)
    if args.val_data_path:
        return records, read(args.val_data_path)
    if args.profile != LEGACY:
        random.Random(args.split_seed).shuffle(records)
    split_index = int(len(records) * 0.9)
    return records[:split_index], records[split_index:]


def _edited_context(text, edits):
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return "\n".join(line for line in text.splitlines() if line.strip()).strip()


def _augment_redaction(text, spans, labels, index, rng):
    """Augment one already-selected counterfactual using original sentence offsets."""
    from amortized_data import remove_sentence_from_context

    removed = spans[index]
    if not removed or removed[0] == removed[1]:
        return None
    edits = [(*removed, "")]
    original_redaction = remove_sentence_from_context(text, "", removed)
    if not original_redaction:
        return original_redaction

    remaining = [
        span for i, span in enumerate(spans)
        if i != index and span and span[0] < span[1]
        and (span[1] <= removed[0] or removed[1] <= span[0])
    ]
    drop_key = "extra_drop_critical" if labels[index] == 1 else "extra_drop_noncritical"
    if rng.random() < AMORTIZED_AUGMENTATION[drop_key]:
        critical_spans = [span for span, label in zip(spans, labels, strict=True) if span and label == 1]
        candidates = [
            span for span, label in zip(spans, labels, strict=True)
            if label == 0 and span in remaining
            and all(span[1] <= start or end <= span[0] for start, end in critical_spans)
        ]
        if candidates:
            extra = rng.choice(candidates)
            extra_edit = (*extra, "")
            if _edited_context(text, [*edits, extra_edit]):
                edits.append(extra_edit)
                remaining = [span for span in remaining if span[1] <= extra[0] or extra[1] <= span[0]]

    remaining = sorted(set(remaining))
    boundaries = [end for (_, end), (start, _) in zip(remaining, remaining[1:]) if end <= start]
    if boundaries and rng.random() < AMORTIZED_AUGMENTATION["punctuation"]:
        count = rng.randint(1, min(3, len(boundaries)))
        for position in rng.sample(boundaries, count):
            edits.append((position, position, f" {rng.choice(PUNCTUATION)}"))

    result = _edited_context(text, edits)
    if rng.random() < AMORTIZED_AUGMENTATION["prefix"]:
        result = f"{rng.choice(PREFIXES)} {result}"
    if rng.random() < AMORTIZED_AUGMENTATION["suffix"]:
        result = f"{result} {rng.choice(SUFFIXES)}"
    return result


def collate_amortized_train(examples, *, tokenizer, teacher_tokenizer, max_length,
                            teacher_max_length, cap, disable_teacher_title):
    import torch
    from amortized_data import (
        build_amortized_student_batch, build_title_context_text, find_sentence_spans,
        remove_sentence_from_context, resolve_example_title, rng, select_sentence_indices_for_removal,
    )

    student = build_amortized_student_batch(examples, tokenizer, max_length)
    texts, origins, indices = [], [], []
    for example in examples:
        context = example["full_context"]
        sentences = example["sentence_texts"]
        labels = example["labels"]
        title = "" if disable_teacher_title else resolve_example_title(example)
        spans = find_sentence_spans(context, sentences)
        variants = [(0, context)]
        for index in select_sentence_indices_for_removal(labels, cap):
            edited = _augment_redaction(context, spans, labels, index, rng)
            if edited is None:
                edited = remove_sentence_from_context(context, sentences[index], spans[index])
            variants.append((index + 1, edited or context))
        for index, text in variants:
            rendered, _ = build_title_context_text(title, text, tokenizer=teacher_tokenizer)
            texts.append((example["question"], rendered))
            origins.append(example["example_id"])
            indices.append(index)

    teacher = teacher_tokenizer(texts, padding="longest", truncation=True,
                                max_length=teacher_max_length, return_tensors="pt")
    return {
        **student,
        **{f"teacher_{key}": teacher[key] for key in ("input_ids", "attention_mask", "token_type_ids")
           if key in teacher},
        "teacher_origin_ids": torch.tensor(origins, dtype=torch.long),
        "teacher_context_indices": torch.tensor(indices, dtype=torch.long),
    }


def collate_legacy_validation(examples, *, tokenizer, max_length):
    import torch
    from amortized_data import build_title_context_text, normalize_removed_context
    from data_load_a import MAX_SENTS_FOR_REMOVAL as cap, rng

    texts, origins, indices = [], [], []
    labels_map = {}
    for example in examples:
        labels = example["labels"]
        labels_map[example["example_id"]] = torch.tensor(labels, dtype=torch.long)
        if len(labels) <= cap:
            selected = list(range(len(labels)))
            rng.shuffle(selected)
        else:
            critical = [i for i, label in enumerate(labels) if label == 1]
            if len(critical) >= cap:
                selected = rng.sample(critical, cap)
            else:
                others = [i for i, label in enumerate(labels) if label == 0]
                slots = cap - len(critical)
                selected = critical + (rng.sample(others, slots) if len(others) > slots else others)
                selected = list(set(selected))
                rng.shuffle(selected)

        context = example["full_context"]
        variants = [(0, context)]
        for index in selected:
            redacted = context.replace(example["sentence_texts"][index], "")
            variants.append((index + 1, normalize_removed_context(redacted)))
        for index, text in variants:
            rendered, _ = build_title_context_text(example.get("title", ""), text, tokenizer=tokenizer)
            texts.append((example["question"], rendered))
            origins.append(example["example_id"])
            indices.append(index)

    tokenized = tokenizer(texts, padding="longest", truncation=True, max_length=max_length, return_tensors="pt")
    return {
        **tokenized,
        "origin_ids": torch.tensor(origins, dtype=torch.long),
        "context_indices": torch.tensor(indices, dtype=torch.long),
        "labels_map": labels_map,
    }


def build_model(args, amp_dtype=None, *, export=False):
    if args.profile != LEGACY:
        from train_m3_amortized import build_training_model

        return build_training_model(args, amp_dtype, for_serialization=export)

    from model3 import TextProbNet
    from peft import LoraConfig, TaskType, get_peft_model

    attention = None if args.attn_implementation == "none" else args.attn_implementation
    model = TextProbNet(
        model_name=args.model_name, dropout_rate=args.dropout_rate,
        attn_implementation="eager" if export else attention,
        gradient_checkpointing=False if export else args.gradient_checkpointing,
    )
    model.bert = get_peft_model(model.bert, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", target_modules=["attn.Wo", "attn.Wqkv", "mlp.Wi", "mlp.Wo"],
        task_type=TaskType.FEATURE_EXTRACTION,
    ))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(any(part in name for part in ("lora_", "attention_pooling_head", "final_classifier")))
    return model


def load_profile(args):
    # Import the original trainer before CUDA initialization to retain its runtime setup.
    import importlib
    import torch

    trainer = importlib.import_module(args.profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.profile == LEGACY:
        amp_dtype, use_amp, use_scaler = trainer.resolve_precision(args.precision, device)
    else:
        amp_dtype = trainer.resolve_amp_dtype(device, args.amp_dtype)
        use_amp = amp_dtype is not None
        use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    if args.profile == CONSERVATIVE:
        teacher_device = trainer.resolve_teacher_device(device, args.teacher_device)
    else:
        teacher_device = None
    return trainer, device, amp_dtype, use_amp, use_scaler, teacher_device


@dataclass
class TrainingProfile:
    model: object
    train_loader: object
    loss: object
    validate: object
    selection_key: object
    top_k: int
    tokenizer: object
    teacher_tokenizer: object = None
    teacher_model: object = None


def prepare_training(args, runtime, tokenizer_source=None):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    trainer, device, amp_dtype, use_amp, _, teacher_device = runtime
    legacy = args.profile == LEGACY
    if legacy:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
    source = tokenizer_source / "tokenizer" if tokenizer_source else args.model_name
    tokenizer = AutoTokenizer.from_pretrained(source, **({} if legacy else {"use_fast": True}))
    if not legacy and not tokenizer.is_fast:
        raise ValueError("Amortized training requires a fast student tokenizer")

    train_data, val_data = read_training_data(args)
    if not train_data:
        raise ValueError("No training records after splitting")
    print(f"Data split: {len(train_data)} train, {len(val_data)} validation examples", flush=True)
    label = "label_f" if args.labelf else getattr(args, "label_key", "label")
    loader_options = {
        "batch_size": args.per_device_batch_size, "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    model = build_model(args, amp_dtype).to(device)

    if legacy:
        train_loader = DataLoader(
            trainer.SentImpSet(train_data, tokenizer, label), shuffle=not args.checkvram,
            collate_fn=functools.partial(trainer.collate_fn_sent_imp, tokenizer=tokenizer,
                                         max_length=args.max_seq_length), **loader_options,
        )
        criterion = trainer.SentenceImportanceLoss(
            m1=args.margin_m1, m2=args.margin_m2, m3=args.margin_m3,
            alpha=args.alpha, beta=args.beta, gamma=args.gamma, reduction="mean",
        )

        def loss(batch):
            tensors = (
                batch["input_ids"].to(device, non_blocking=True),
                batch["attention_mask"].to(device, non_blocking=True),
                batch["origin_ids"], batch["context_indices"], batch["labels_map"],
            )
            return trainer.forward_loss(model, criterion, tensors, device, amp_dtype, use_amp)[1]

        validate = None
        if val_data:
            val_loader = DataLoader(
                trainer.SentImpSet(val_data, tokenizer, label), shuffle=False,
                collate_fn=functools.partial(collate_legacy_validation, tokenizer=tokenizer,
                                             max_length=args.max_seq_length), **loader_options,
            )

            def validate():
                val_loss = trainer.validate_model(model, val_loader, criterion, device, amp_dtype, use_amp)
                return {"val_loss": val_loss}

        return TrainingProfile(model, train_loader, loss, validate, lambda metrics: (-metrics["val_loss"],),
                               1, tokenizer)

    from amortized_data import AmortizedSentImpSet
    from train_m3_amortized import (
        build_sentence_bucket_weights, build_validation_strategy, get_checkpoint_selection_key,
        validate_compression_metrics,
    )

    teacher_amp = amp_dtype if teacher_device is not None and teacher_device.type == "cuda" else None
    teacher_model = None
    teacher_tokenizer = None
    weights = build_sentence_bucket_weights()
    if args.profile == CONSERVATIVE:
        teacher_tokenizer = (
            AutoTokenizer.from_pretrained(tokenizer_source / "teacher_tokenizer", use_fast=True)
            if tokenizer_source else trainer.load_tokenizer_with_fallback(args.teacher_model_path)
        )
        teacher_model = trainer.load_frozen_teacher(
            args.teacher_model_path, teacher_device, teacher_amp, args.teacher_attn_implementation,
        )
        criterion = trainer.ConservativeAmortizedSentenceImportanceLoss(
            m1=args.margin_m1, m2=args.margin_m2, m3=args.margin_m3,
            alpha=args.alpha, beta=args.beta, gamma=args.gamma,
            distill_weight=args.distill_weight, no_answer_zero_weight=args.no_answer_zero_weight,
            bce_weight=args.bce_weight, bce_pos_weight=args.bce_pos_weight,
            distill_on_unanswerable=args.distill_on_unanswerable, reduction="mean",
        )
        loss = functools.partial(
            trainer.compute_conservative_amortized_loss, student_model=model, teacher_model=teacher_model,
            loss_criterion=criterion, device=device, teacher_device=teacher_device,
            student_amp_dtype=amp_dtype, teacher_amp_dtype=teacher_amp,
            teacher_micro_batch_size=args.teacher_micro_batch_size, sentence_bucket_weights=weights,
        )
    else:
        criterion = trainer.AmortizedSentenceImportanceLoss(
            rank_margin=args.rank_margin, rank_weight=args.rank_weight,
            zero_anchor_weight=args.zero_anchor_weight, distill_weight=args.distill_weight,
            bce_weight=args.bce_weight, reduction="mean",
        )
        criterion.doc_pos_weight.fill_(getattr(args, "bce_pos_weight", 5.0))
        loss = functools.partial(
            trainer.compute_amortized_loss, model=model, loss_criterion=criterion,
            device=device, amp_dtype=amp_dtype, sentence_bucket_weights=weights,
        )

    train_loader = DataLoader(
        AmortizedSentImpSet(train_data, label_tag=label), shuffle=True, **loader_options,
        collate_fn=functools.partial(
            collate_amortized_train, tokenizer=tokenizer, teacher_tokenizer=teacher_tokenizer or tokenizer,
            max_length=args.max_seq_length, teacher_max_length=(getattr(args, "teacher_max_seq_length", None)
                                                                 or args.max_seq_length),
            cap=args.max_sents_for_removal, disable_teacher_title=getattr(args, "teacher_disable_title", False),
        ),
    )
    validate = None
    if val_data:
        examples = list(AmortizedSentImpSet(val_data, label_tag=label))
        strategy = build_validation_strategy(args)
        validate = functools.partial(
            validate_compression_metrics, model, examples, tokenizer, device, amp_dtype,
            args.val_max_seq_length, args.val_infer_batch_size, strategy,
        )
    return TrainingProfile(model, train_loader, lambda batch: loss(batch=batch), validate,
                           get_checkpoint_selection_key, args.top_k_checkpoints, tokenizer,
                           teacher_tokenizer, teacher_model)

"""Prepare HotpotQA distractor Parquet files for EnComp."""

import argparse
import json
import random
from contextlib import ExitStack, closing
from pathlib import Path


QA_COLUMNS = ("id", "question", "answer", "context")
TRAIN_COLUMNS = (*QA_COLUMNS, "supporting_facts")
SPLIT_SEED = 24
DATASET_ID = "hotpotqa/hotpot_qa"
DATASET_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
PARQUET_FILES = (
    "train-00000-of-00002.parquet",
    "train-00001-of-00002.parquet",
    "validation-00000-of-00001.parquet",
)


def resolve_distractor_parquet(parquet_dir):
    parquet_dir = parquet_dir.resolve()
    paths = []
    for name in PARQUET_FILES:
        filename = f"distractor/{name}"
        local_path = parquet_dir / name
        if not local_path.is_file():
            local_path = parquet_dir / filename
        if not local_path.is_file():
            from huggingface_hub import hf_hub_download

            print(f"Downloading {DATASET_ID}/{filename} to {parquet_dir}", flush=True)
            local_path = Path(hf_hub_download(
                repo_id=DATASET_ID,
                repo_type="dataset",
                revision=DATASET_REVISION,
                filename=filename,
                local_dir=parquet_dir,
            ))
        paths.append(local_path)
    return paths[:2], paths[2]


def iter_rows(path, columns, seen_ids):
    from pyarrow.parquet import ParquetFile

    try:
        with closing(ParquetFile(path)) as parquet:
            missing = set(columns).difference(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
            for batch in parquet.iter_batches(batch_size=1024, columns=list(columns)):
                for row in batch.to_pylist():
                    row_id = row["id"]
                    if not isinstance(row_id, str) or not row_id.strip():
                        raise ValueError(f"invalid question ID: {row_id!r}")
                    if row_id in seen_ids:
                        raise ValueError(f"duplicate question ID: {row_id!r}")
                    seen_ids.add(row_id)
                    yield row
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def paired_values(row, field, value_key):
    data = row[field]
    if not isinstance(data, dict):
        raise ValueError(f"{field} must be a struct")

    titles = data.get("title")
    values = data.get(value_key)
    if not isinstance(titles, list) or not isinstance(values, list) or len(titles) != len(values):
        raise ValueError(f"{field}.title and {field}.{value_key} must be lists of equal length")
    if not all(isinstance(title, str) for title in titles):
        raise ValueError(f"{field}.title must contain strings")
    return list(zip(titles, values, strict=True))


def format_record(row, path, *, training):
    try:
        record = {key: row[key] for key in ("id", "question", "answer")}
        if not isinstance(record["question"], str) or not isinstance(record["answer"], str):
            raise ValueError("question and answer must be strings")

        context = paired_values(row, "context", "sentences")
        for title, sentences in context:
            if not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
                raise ValueError(f"context for {title!r} must contain a list of sentence strings")

        if training:
            supporting_facts = paired_values(row, "supporting_facts", "sent_id")
            if not all(type(index) is int and index >= 0 for _, index in supporting_facts):
                raise ValueError("supporting_facts.sent_id must contain non-negative integer indices")
            record["context"] = context
            record["supporting_facts"] = supporting_facts
            return record

        if len(context) != 10:
            raise ValueError(f"expected 10 distractor passages, found {len(context)}")
        record["answers"] = [record.pop("answer")]
        record["ctxs"] = [
            {
                "title": title,
                "text": " ".join(sentence.strip() for sentence in sentences),
                "score": len(context) - index,
                "hasanswer": False,
            }
            for index, (title, sentences) in enumerate(context)
        ]
        return record
    except ValueError as error:
        raise ValueError(f"{path}: question {row['id']!r}: {error}") from error


def prepare_hotpotqa(train_paths, validation_path, output_dir):
    train_paths = sorted((path.resolve() for path in train_paths), key=lambda path: (path.name, path))
    validation_path = validation_path.resolve()
    if len({*train_paths, validation_path}) != 3:
        raise ValueError("provide two distinct train files and a separate validation file")

    source_ids = set()
    ordered_ids = [row["id"] for path in train_paths for row in iter_rows(path, ("id",), source_ids)]
    split_index = len(ordered_ids) * 9 // 10
    if split_index == 0:
        raise ValueError("at least two train questions are needed for a 90/10 split")
    random.Random(SPLIT_SEED).shuffle(ordered_ids)
    train_ids = set(ordered_ids[:split_index])

    output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    counts = {"train_raw.json": 0, "train_val_raw.json": 0, "inference.jsonl": 0}
    written_ids = set()

    try:
        with ExitStack() as stack:
            outputs = {}
            for name in counts:
                path = output_dir / name
                outputs[name] = stack.enter_context(path.open("x", encoding="utf-8", newline="\n"))
                created.append(path)

            for name in ("train_raw.json", "train_val_raw.json"):
                outputs[name].write("[")
            for path in train_paths:
                for row in iter_rows(path, TRAIN_COLUMNS, written_ids):
                    name = "train_raw.json" if row["id"] in train_ids else "train_val_raw.json"
                    record = format_record(row, path, training=True)
                    separator = ",\n" if counts[name] else "\n"
                    outputs[name].write(separator + json.dumps(record, ensure_ascii=False))
                    counts[name] += 1
            if written_ids != source_ids:
                raise ValueError("train question IDs changed between reading and writing the split")
            for name in ("train_raw.json", "train_val_raw.json"):
                outputs[name].write("\n]\n")

            for row in iter_rows(validation_path, QA_COLUMNS, written_ids):
                record = format_record(row, validation_path, training=False)
                outputs["inference.jsonl"].write(json.dumps(record) + "\n")
                counts["inference.jsonl"] += 1
            if counts["inference.jsonl"] == 0:
                raise ValueError(f"{validation_path}: no validation questions")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise

    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train", nargs=2, type=Path, help="The two local train Parquet shards.")
    source.add_argument("--download-to", type=Path, help="Reuse or download distractor Parquet files in this directory.")
    parser.add_argument("--validation", type=Path, help="The official local validation Parquet file. Required with --train.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the JSON and JSONL files.")
    args = parser.parse_args()
    if args.train is not None and args.validation is None:
        parser.error("--validation is required with --train")
    if args.download_to is not None and args.validation is not None:
        parser.error("--validation cannot be combined with --download-to")

    try:
        train_paths, validation_path = args.train, args.validation
        if args.download_to is not None:
            train_paths, validation_path = resolve_distractor_parquet(args.download_to)
        counts = prepare_hotpotqa(train_paths, validation_path, args.output_dir)
    except ModuleNotFoundError as error:
        if error.name == "pyarrow":
            parser.exit(1, "error: PyArrow is required. Install it with python -m pip install pyarrow.\n")
        if error.name == "huggingface_hub":
            parser.exit(1, "error: Install huggingface-hub to download Parquet files from Hugging Face.\n")
        raise
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")

    for name, count in counts.items():
        print(f"{args.output_dir / name}: {count:,} questions")


if __name__ == "__main__":
    main()

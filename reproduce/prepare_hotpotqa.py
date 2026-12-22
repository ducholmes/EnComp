"""Prepare local HotpotQA distractor Parquet files for EnComp."""

import argparse
import json
import random
from contextlib import ExitStack, closing
from pathlib import Path


QA_COLUMNS = ("id", "question", "answer", "context")
TRAIN_COLUMNS = (*QA_COLUMNS, "supporting_facts")
SPLIT_SEED = 24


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
    parser.add_argument("--train", nargs=2, type=Path, required=True, help="The two train Parquet shards.")
    parser.add_argument("--validation", type=Path, required=True, help="The official validation Parquet file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the JSON and JSONL files.")
    args = parser.parse_args()

    try:
        counts = prepare_hotpotqa(args.train, args.validation, args.output_dir)
    except ModuleNotFoundError as error:
        if error.name != "pyarrow":
            raise
        parser.exit(1, "error: PyArrow is required. Install it with python -m pip install pyarrow.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")

    for name, count in counts.items():
        print(f"{args.output_dir / name}: {count:,} questions")


if __name__ == "__main__":
    main()

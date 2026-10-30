"""Prepare original HotpotQA labels; sample and split by question without API calls."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import file_sha256, question_key, read_records, split_by_question, write_json


def prepare_hotpot(records, fraction=0.3, seed=42):
    """Use supplied HotpotQA supporting facts without API-generated relabeling.

    Sample at question level, then merge adjacent short passages within the
    same question up to 12 sentences. Original sentence indices determine labels.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    records = sorted(records, key=lambda r: (question_key(r), str(r.get("_id", ""))))
    random.Random(seed).shuffle(records)
    records = records[: max(1, int(len(records) * fraction))]
    output = []
    for row in records:
        supporting = {(title, int(index)) for title, index in row["supporting_facts"]}
        chunks = []
        for title, sentences in row["context"]:
            annotated = [
                {
                    "sentence": sentence.strip(),
                    "label": "yes" if (title, i) in supporting else "no",
                }
                for i, sentence in enumerate(sentences)
                if sentence.strip()
            ]
            if annotated:
                chunks.append(
                    {
                        "titles": [title],
                        "sentences": annotated,
                        "full_context": " ".join(s["sentence"] for s in annotated),
                    }
                )
        grouped = []
        pending = None
        for chunk in chunks:
            if len(chunk["sentences"]) >= 4:
                if pending:
                    grouped.append(pending)
                    pending = None
                grouped.append(chunk)
            elif pending and len(pending["sentences"]) + len(chunk["sentences"]) <= 12:
                pending["sentences"].extend(chunk["sentences"])
                pending["titles"].extend(chunk["titles"])
                pending["full_context"] += "\n" + chunk["full_context"]
            else:
                if pending:
                    grouped.append(pending)
                pending = chunk
        if pending:
            grouped.append(pending)
        for chunk in grouped:
            output.append(
                {
                    "question": row["question"],
                    "question_id": row.get("_id"),
                    "title": "; ".join(chunk["titles"]),
                    **chunk,
                }
            )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Original HotpotQA train JSON")
    parser.add_argument(
        "output_dir", help="New directory for train/validation JSON and manifest"
    )
    parser.add_argument("--fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    destination = Path(args.output_dir)
    if destination.exists() and any(destination.iterdir()):
        parser.error("Output directory must be empty")
    data = prepare_hotpot(read_records(args.input), args.fraction, args.seed)
    train, validation = split_by_question(data, args.seed)
    write_json(destination / "train.json", train)
    write_json(destination / "validation.json", validation)
    write_json(
        destination / "manifest.json",
        {
            "source_sha256": file_sha256(args.input),
            "fraction": args.fraction,
            "seed": args.seed,
            "train_passages": len(train),
            "validation_passages": len(validation),
            "labels": "original supporting_facts",
            "cross_question_pairing": False,
        },
    )


if __name__ == "__main__":
    main()

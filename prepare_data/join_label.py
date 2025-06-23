#!/usr/bin/env python3
"""
unify_labels.py
---------------
Add a `label_f` field that is (label OR soft) for every sentence object.

Usage
-----
    python unify_labels.py data.json            # writes data_processed.json
    python unify_labels.py data.json -o out.json
"""

import argparse
import json
from pathlib import Path


TRUE_VALUES  = {"yes", "true", "1", "y", "t"}
FALSE_VALUES = {"no",  "false", "0", "n", "f"}


def logical_or(label: str | None, soft: str | None) -> str:
    """Return 'yes' if either value is truthy, else 'no'."""
    l = (str(label).strip().lower() if label is not None else "")
    s = (str(soft).strip().lower()  if soft  is not None else "")
    if l in TRUE_VALUES or s in TRUE_VALUES:
        return "yes"
    return "no"      # reaches here only if both are falsy / missing


def process_file(src: Path, dst: Path) -> None:
    """Read, transform, and write the JSON."""
    with src.open(encoding="utf-8") as f:
        data = json.load(f)

    for item in data:                          # each question
        for sent in item.get("sentences", []): # each sentence
            sent["label_f"] = logical_or(sent.get("label"), sent.get("soft"))

    with dst.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✓ Wrote {dst} ({dst.stat().st_size:,} bytes)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Add a label_f field (label OR soft) to every sentence."
    )
    p.add_argument("input", help="path to the original JSON file")
    p.add_argument("-o", "--output",
                   help="name of the processed file (default: <input>_processed.json)")
    args = p.parse_args()

    src = Path(args.input)
    dst = Path(args.output) if args.output else src.with_stem(src.stem + "_processed")
    process_file(src, dst)

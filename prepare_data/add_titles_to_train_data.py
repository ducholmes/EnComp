#!/usr/bin/env python3
"""Recover HotpotQA document titles for derived sentence-importance data."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, DefaultDict, Dict, Iterable, List, Sequence, Tuple


SPACE_RE = re.compile(r"\s+")


def normalize_text(text: Any) -> str:
    return SPACE_RE.sub(" ", str(text or "").strip())


def append_unique(items: List[str], value: str) -> None:
    value = value.strip()
    if value and value not in items:
        items.append(value)


def title_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        titles: List[str] = []
        for item in value:
            append_unique(titles, str(item))
        return titles
    text = str(value).strip()
    return [text] if text else []


def reconstruct_hotpot_doc(sentences: Sequence[Any]) -> str:
    return " ".join(str(sentence).strip() for sentence in sentences if isinstance(sentence, str) and sentence.strip())


def build_title_indices(
    hotpot_records: Iterable[Dict[str, Any]],
) -> Tuple[Dict[Tuple[str, str], List[str]], Dict[str, List[str]]]:
    by_question: DefaultDict[Tuple[str, str], List[str]] = defaultdict(list)
    global_index: DefaultDict[str, List[str]] = defaultdict(list)

    for record in hotpot_records:
        question = record.get("question", "")
        for doc_item in record.get("context", []):
            if not (
                isinstance(doc_item, list)
                and len(doc_item) == 2
                and isinstance(doc_item[0], str)
                and isinstance(doc_item[1], list)
            ):
                continue

            title, sentences = doc_item
            doc_text = normalize_text(reconstruct_hotpot_doc(sentences))
            if not doc_text:
                continue

            append_unique(by_question[(question, doc_text)], title)
            append_unique(global_index[doc_text], title)

    return dict(by_question), dict(global_index)


def lookup_titles(
    question: str,
    context_text: str,
    by_question: Dict[Tuple[str, str], List[str]],
    global_index: Dict[str, List[str]],
) -> Tuple[List[str], int, int]:
    titles: List[str] = []
    chunks = [chunk.strip() for chunk in context_text.splitlines() if chunk.strip()]
    if not chunks:
        chunks = [context_text.strip()] if context_text.strip() else []

    matched_chunks = 0
    for chunk in chunks:
        normalized_chunk = normalize_text(chunk)
        if not normalized_chunk:
            continue

        chunk_titles = by_question.get((question, normalized_chunk))
        if not chunk_titles:
            chunk_titles = global_index.get(normalized_chunk, [])

        if chunk_titles:
            matched_chunks += 1
            for title in chunk_titles:
                append_unique(titles, title)

    if not titles and context_text.strip():
        normalized_context = normalize_text(context_text)
        context_titles = by_question.get((question, normalized_context))
        if not context_titles:
            context_titles = global_index.get(normalized_context, [])
        for title in context_titles:
            append_unique(titles, title)
        matched_chunks = 1 if context_titles else 0

    return titles, matched_chunks, len(chunks)


def add_titles_to_examples(
    examples: List[Dict[str, Any]],
    by_question: Dict[Tuple[str, str], List[str]],
    global_index: Dict[str, List[str]],
    overwrite_title: bool = False,
) -> Dict[str, int]:
    stats = {
        "examples": 0,
        "examples_with_title": 0,
        "examples_with_multiple_titles": 0,
        "examples_preserved_existing_title": 0,
        "examples_without_title": 0,
        "chunks": 0,
        "matched_chunks": 0,
    }

    for example in examples:
        stats["examples"] += 1
        existing_titles = title_list(example.get("title")) or title_list(example.get("titles"))
        if existing_titles and not overwrite_title:
            titles = existing_titles
            matched_chunks = 0
            chunk_count = 0
            stats["examples_preserved_existing_title"] += 1
        else:
            titles, matched_chunks, chunk_count = lookup_titles(
                question=example.get("question", ""),
                context_text=example.get("full_context", ""),
                by_question=by_question,
                global_index=global_index,
            )

        example["titles"] = titles
        example["title"] = "; ".join(titles)

        stats["chunks"] += chunk_count
        stats["matched_chunks"] += matched_chunks
        if titles:
            stats["examples_with_title"] += 1
        else:
            stats["examples_without_title"] += 1
        if len(titles) > 1:
            stats["examples_with_multiple_titles"] += 1

    return stats


def read_json_list(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add HotpotQA title fields to a derived sentence-importance JSON file."
    )
    parser.add_argument("--hotpot", default="hqa/hotpot_train_v1.1.json", help="Original HotpotQA train JSON.")
    parser.add_argument("--input", default="hqa/new_train_group3.json", help="Derived training JSON.")
    parser.add_argument("--output", default="hqa/new_train_group3_with_title.json", help="Output JSON path.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it already exists.")
    parser.add_argument(
        "--overwrite-title",
        action="store_true",
        help="Recompute title fields even when input examples already have them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hotpot_path = Path(args.hotpot)
    input_path = Path(args.input)
    output_path = Path(args.output)

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output_path}. Pass --overwrite to replace it.")

    print(f"Loading original HotpotQA data: {hotpot_path}")
    hotpot_records = read_json_list(hotpot_path)
    print(f"Building title index from {len(hotpot_records)} HotpotQA records")
    by_question, global_index = build_title_indices(hotpot_records)

    print(f"Loading derived data: {input_path}")
    examples = read_json_list(input_path)
    stats = add_titles_to_examples(
        examples=examples,
        by_question=by_question,
        global_index=global_index,
        overwrite_title=args.overwrite_title,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing title-augmented data: {output_path}")
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)

    print("Done.")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

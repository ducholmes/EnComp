"""Create a HotpotQA train ID list using the original EnComp cluster sampler."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_hotpotqa import iter_rows, paired_values, read_train_ids, resolve_distractor_parquet


SAMPLER_DIR = Path(__file__).resolve().parents[1] / "prepare_data" / "subset_sampling2train"
SAMPLE_COLUMNS = ("id", "question", "context", "type", "level")
N_CLUSTERS = 200
N_SAMPLES = 28_000
SAMPLE_SEED = 42


def write_embedding_input(train_paths, output):
    records = []
    seen_ids = set()
    for path in train_paths:
        for row in iter_rows(path, SAMPLE_COLUMNS, seen_ids):
            for field in ("question", "type", "level"):
                if not isinstance(row[field], str) or not row[field].strip():
                    raise ValueError(f"{path}: question {row['id']!r} has invalid {field}")
            context = paired_values(row, "context", "sentences")
            if not context:
                raise ValueError(f"{path}: question {row['id']!r} has no context titles")
            records.append({
                "_id": row["id"],
                "question": row["question"],
                "context": [[title, []] for title, _ in context],
                "type": row["type"],
                "level": row["level"],
            })
    if len(records) < N_SAMPLES:
        raise ValueError(f"Need at least {N_SAMPLES:,} train questions, found {len(records):,}")
    with output.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False)
    return [record["_id"] for record in records]


def check_embeddings(path, expected_ids):
    import numpy as np

    # The legacy script writes a pickled dict. Read only the file it just generated locally.
    data = np.load(path, allow_pickle=True).item()
    vectors = data["embedding"]
    if data["_id"] != expected_ids or vectors.ndim != 2 or vectors.shape[0] != len(expected_ids):
        raise ValueError("The embedding script did not generate one vector per input ID in order.")


def sample_hotpotqa(parquet_dir, output):
    if output.exists():
        raise FileExistsError(f"Sampled IDs already exist: {output}")
    subprocess.run([
        sys.executable, "-c",
        "import faiss; from sentence_transformers import SentenceTransformer; "
        "resources = faiss.StandardGpuResources(); faiss.index_cpu_to_gpu(resources, 0, faiss.IndexFlatL2(2))",
    ], check=True)
    train_paths, _ = resolve_distractor_parquet(parquet_dir)
    with TemporaryDirectory(prefix="encomp-embedding-") as stage:
        stage = Path(stage)
        embedding_input = stage / "train_metadata.json"
        embeddings = stage / "embeddings.npy"
        sampled_ids = stage / "sampled_ids.txt"
        expected_ids = write_embedding_input(train_paths, embedding_input)
        print(f"Embedding {len(expected_ids):,} train questions with the original EnComp script.", flush=True)
        subprocess.run([
            sys.executable, "-X", "utf8", str(SAMPLER_DIR / "embedding.py"), str(embedding_input), str(embeddings),
        ], check=True)
        check_embeddings(embeddings, expected_ids)
        subprocess.run([
            sys.executable, str(SAMPLER_DIR / "sampling.py"), "--data", str(embeddings),
            "--output", str(sampled_ids), "--n_clusters", str(N_CLUSTERS),
            "--n_samples", str(N_SAMPLES), "--seed", str(SAMPLE_SEED),
        ], check=True)
        selected = read_train_ids(sampled_ids, set(expected_ids))
        if len(selected) > N_SAMPLES:
            raise ValueError(f"Sampler returned {len(selected):,} IDs for a target of {N_SAMPLES:,}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".hotpotqa-ids-", dir=output.parent) as dest:
            staged_output = Path(dest) / output.name
            staged_output.write_bytes(sampled_ids.read_bytes())
            if output.exists():
                raise FileExistsError(f"Sampled IDs already exist: {output}")
            staged_output.rename(output)
    print(f"{output}: {len(selected):,} sampled IDs (target {N_SAMPLES:,})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-to", type=Path, required=True, help="HotpotQA distractor Parquet cache.")
    parser.add_argument("--output", type=Path, required=True, help="Output text file of sampled question IDs.")
    args = parser.parse_args()
    try:
        sample_hotpotqa(args.download_to, args.output)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()

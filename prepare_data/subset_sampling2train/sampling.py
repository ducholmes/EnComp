import argparse
import numpy as np
import faiss
from collections import Counter
import random


def main():
    parser = argparse.ArgumentParser(description="Cluster embeddings with FAISS and sample IDs.")
    parser.add_argument("--data", type=str, required=True, help="Path to .npy file containing a dict with '_id' and 'embedding' keys")
    parser.add_argument("--output", type=str, required=True, help="Path to output .txt file of sampled IDs")
    parser.add_argument("--n_clusters", type=int, default=200, help="Number of clusters for FAISS")
    parser.add_argument("--n_samples", type=int, default=28000, help="Total number of samples to draw")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("[INFO] Loading data (embeddings + IDs)...")
    data = np.load(args.data, allow_pickle=True).item()
    embeddings = np.array(data['embedding'], dtype=np.float32)
    ids = list(data['_id'])

    assert len(ids) == len(embeddings), "Number of IDs must match number of embeddings"

    n, d = embeddings.shape
    print(f"[DEBUG] Loaded {n} embeddings with dimension {d}.")

    print("[INFO] Running FAISS clustering...")
    res = faiss.StandardGpuResources()
    index = faiss.IndexFlatL2(d)
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index)

    clustering = faiss.Clustering(d, args.n_clusters)
    clustering.niter = 25
    clustering.max_points_per_centroid = 50000  # increased for better training

    clustering.train(embeddings, gpu_index)
    print(f"[DEBUG] Clustering trained centroids: {args.n_clusters} (expected)")
    try:
        print(f"[DEBUG] Clustering loss per iteration: {clustering.obj}")
    except AttributeError:
        print("[DEBUG] Clustering loss not available (FAISS version may not support it).")

    print("[INFO] Assigning cluster IDs...")
    _, cluster_ids = gpu_index.search(embeddings, 1)
    cluster_ids = cluster_ids.flatten()

    cluster_counts = Counter(cluster_ids)
    print(f"[DEBUG] Top 10 cluster sizes: {cluster_counts.most_common(10)}")

    print("[INFO] Sampling from clusters...")
    samples_per_cluster = {
        cid: int(count / n * args.n_samples)
        for cid, count in cluster_counts.items()
    }

    sampled_indices = []
    for cid, n_samples in samples_per_cluster.items():
        indices = np.where(cluster_ids == cid)[0]
        if len(indices) <= n_samples:
            sampled_indices.extend(indices.tolist())
        else:
            sampled_indices.extend(np.random.choice(indices, n_samples, replace=False).tolist())

    print(f"[INFO] Sampled {len(sampled_indices)} IDs. Writing to {args.output}...")
    with open(args.output, 'w', encoding='utf-8') as f:
        for idx in sampled_indices:
            f.write(f"{ids[idx]}\n")

    print("[INFO] Done.")


if __name__ == "__main__":
    main()

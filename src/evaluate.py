from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

def cosine_similarity(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    qn = np.linalg.norm(query) + 1e-12
    mn = np.linalg.norm(matrix, axis=1) + 1e-12
    return (matrix @ query) / (mn * qn)


def nearest_neighbors(word: str, top_k: int, embeddings: np.ndarray, itos: list[str], stoi: dict[str, int]) -> list[tuple[str, float]]:
    if word not in stoi:
        raise ValueError(f"'{word}' is not in vocabulary")

    idx = stoi[word]
    sims = cosine_similarity(embeddings, embeddings[idx])
    sims[idx] = -np.inf

    best = np.argpartition(-sims, top_k)[:top_k]
    best = best[np.argsort(-sims[best])]
    return [(itos[i], float(sims[i])) for i in best]


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple nearest-neighbor probe for trained embeddings.")
    parser.add_argument("--artifacts", type=str, default="artifacts")
    parser.add_argument("--word", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--matrix", choices=["W_in", "W_out", "W_avg"], default="W_avg")
    args = parser.parse_args()

    artifacts = Path(args.artifacts)
    arrs = np.load(artifacts / "embeddings.npz")
    embeddings = arrs[args.matrix]

    with open(artifacts / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    itos = vocab["itos"]
    stoi = {w: i for i, w in enumerate(itos)}

    results = nearest_neighbors(args.word.lower(), args.top_k, embeddings, itos, stoi)
    for w, s in results:
        print(f"{w:20s} {s:.4f}")


if __name__ == "__main__":
    main()

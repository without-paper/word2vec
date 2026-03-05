from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data_utils import (
    UnigramNegativeSampler,
    build_vocab,
    encode_tokens,
    generate_skipgram_pairs,
    read_corpus,
    tokenize,
)
from model import SkipGramNegativeSampling


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train skip-gram word2vec with negative sampling in pure NumPy.")
    parser.add_argument("--corpus", type=str, default="data/tiny_corpus.txt", help="Path to plain-text corpus file")
    parser.add_argument("--embedding-dim", type=int, default=50)
    parser.add_argument("--window-size", type=int, default=2)
    parser.add_argument("--negatives", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=2000)
    parser.add_argument("--outdir", type=str, default="artifacts")
    return parser


def train(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)

    text = read_corpus(args.corpus)
    tokens = tokenize(text)
    vocab = build_vocab(tokens, min_count=args.min_count)
    token_ids = encode_tokens(tokens, vocab.stoi)
    pairs = generate_skipgram_pairs(token_ids, args.window_size)

    model = SkipGramNegativeSampling(
        vocab_size=len(vocab.itos),
        embedding_dim=args.embedding_dim,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    sampler = UnigramNegativeSampler(vocab.counts, seed=args.seed)

    rng = np.random.default_rng(args.seed)

    print(f"Corpus tokens: {len(tokens)}")
    print(f"Vocab size: {len(vocab.itos)}")
    print(f"Training pairs per epoch: {len(pairs)}")

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        indices = rng.permutation(len(pairs))
        running_loss = 0.0
        running_count = 0
        epoch_loss = 0.0

        for pair_idx in indices:
            center, positive = pairs[int(pair_idx)]
            negatives = sampler.sample(args.negatives, forbidden={center, positive})

            loss = model.train_step(center, positive, negatives)
            running_loss += loss
            running_count += 1
            epoch_loss += loss
            global_step += 1

            if global_step % args.log_every == 0:
                avg = running_loss / max(1, running_count)
                print(f"step={global_step:7d} epoch={epoch:2d} loss={avg:.4f}")
                running_loss = 0.0
                running_count = 0

        avg_epoch = epoch_loss / max(1, len(pairs))
        print(f"epoch {epoch} finished. avg_loss={avg_epoch:.4f}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    np.savez(
        outdir / "embeddings.npz",
        W_in=model.get_input_embeddings(),
        W_out=model.get_output_embeddings(),
        W_avg=model.get_combined_embeddings(),
    )

    with open(outdir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({"itos": vocab.itos, "counts": vocab.counts.tolist()}, f, ensure_ascii=False, indent=2)

    with open(outdir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(f"Saved artifacts to: {outdir.resolve()}")


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

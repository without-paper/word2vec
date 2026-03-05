"""Utilities for corpus processing, vocabulary, pair generation, and negative sampling."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np

TOKEN_PATTERN = re.compile(r"[a-z']+")
UNK_TOKEN = "<UNK>"


@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: list[str]
    counts: np.ndarray


def read_corpus(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def tokenize(text: str) -> list[str]:
    text = text.lower()
    return TOKEN_PATTERN.findall(text)


def build_vocab(tokens: Iterable[str], min_count: int = 1) -> Vocab:
    counter = Counter(tokens)

    kept = [(w, c) for w, c in counter.items() if c >= min_count]
    kept.sort(key=lambda x: (-x[1], x[0]))

    itos = [UNK_TOKEN] + [w for w, _ in kept]
    stoi = {w: i for i, w in enumerate(itos)}

    counts = np.zeros(len(itos), dtype=np.int64)
    counts[0] = sum(c for w, c in counter.items() if w not in stoi)
    for w, c in kept:
        counts[stoi[w]] = c

    return Vocab(stoi=stoi, itos=itos, counts=counts)


def encode_tokens(tokens: Iterable[str], stoi: dict[str, int]) -> np.ndarray:
    unk = stoi[UNK_TOKEN]
    return np.array([stoi.get(t, unk) for t in tokens], dtype=np.int64)


def generate_skipgram_pairs(token_ids: np.ndarray, window_size: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    n = len(token_ids)
    for i, center in enumerate(token_ids):
        left = max(0, i - window_size)
        right = min(n, i + window_size + 1)
        for j in range(left, right):
            if j == i:
                continue
            pairs.append((int(center), int(token_ids[j])))
    return pairs


class UnigramNegativeSampler:
    """Samples negatives from unigram distribution ^ 0.75."""

    def __init__(self, counts: np.ndarray, power: float = 0.75, seed: int = 42) -> None:
        counts = counts.astype(np.float64)
        probs = np.power(counts, power)
        probs_sum = probs.sum()
        if probs_sum <= 0:
            raise ValueError("Invalid counts: cannot build negative sampling distribution.")
        self.probs = probs / probs_sum
        self.vocab_size = len(counts)
        self.rng = np.random.default_rng(seed)

    def sample(self, k: int, forbidden: set[int] | None = None) -> np.ndarray:
        """Sample k negatives, excluding forbidden indices if provided."""
        if not forbidden:
            return self.rng.choice(self.vocab_size, size=k, replace=True, p=self.probs)

        samples = []
        while len(samples) < k:
            draws = self.rng.choice(self.vocab_size, size=(k - len(samples)) * 2, replace=True, p=self.probs)
            for d in draws:
                if int(d) not in forbidden:
                    samples.append(int(d))
                    if len(samples) == k:
                        break
        return np.array(samples, dtype=np.int64)

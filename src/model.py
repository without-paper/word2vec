from __future__ import annotations
import numpy as np

class SkipGramNegativeSampling:
    def __init__(self, vocab_size: int, embedding_dim: int, learning_rate: float = 0.025, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate

        rng = np.random.default_rng(seed)
        bound = 0.5 / embedding_dim
        self.W_in = rng.uniform(-bound, bound, size=(vocab_size, embedding_dim)).astype(np.float64)
        self.W_out = np.zeros((vocab_size, embedding_dim), dtype=np.float64)

    @staticmethod
    def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
        x = np.clip(x, -15.0, 15.0)
        return 1.0 / (1.0 + np.exp(-x))

    def train_step(self, center_idx: int, positive_idx: int, negative_indices: np.ndarray) -> float:
        """Run one SGD update for one (center, positive) pair with negatives.

        Loss:
            L = -log sigma(v'_o^T v_c) - sum_i log sigma(-v'_{n_i}^T v_c)
        """
        u = self.W_in[center_idx]             # (D,)
        v_pos = self.W_out[positive_idx]      # (D,)
        v_negs = self.W_out[negative_indices] # (K, D)

        score_pos = float(np.dot(v_pos, u))
        score_negs = np.dot(v_negs, u)  # (K,)

        sig_pos = float(self._sigmoid(score_pos))
        sig_negs = self._sigmoid(score_negs)  # (K,)

        eps = 1e-12
        loss = -np.log(sig_pos + eps) - np.sum(np.log(1.0 - sig_negs + eps))

        grad_score_pos = sig_pos - 1.0 # dL/d(score_pos)
        grad_score_negs = sig_negs     # dL/d(score_neg_i)

        grad_u = grad_score_pos * v_pos + np.dot(grad_score_negs, v_negs)  # (D,)
        grad_v_pos = grad_score_pos * u                                    # (D,)
        grad_v_negs = np.outer(grad_score_negs, u)                         # (K, D)

        lr = self.learning_rate
        self.W_in[center_idx] -= lr * grad_u
        self.W_out[positive_idx] -= lr * grad_v_pos

        np.add.at(self.W_out, negative_indices, -lr * grad_v_negs)

        return float(loss)

    def get_input_embeddings(self) -> np.ndarray:
        return self.W_in

    def get_output_embeddings(self) -> np.ndarray:
        return self.W_out

    def get_combined_embeddings(self) -> np.ndarray:
        return 0.5 * (self.W_in + self.W_out)

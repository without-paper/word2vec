# Word2Vec from Scratch (Pure NumPy)

This project implements the **core training loop** of Word2Vec using only NumPy.
Implemented variant: **Skip-gram with Negative Sampling (SGNS)**.

No PyTorch, TensorFlow, or other ML frameworks are used.

## 1) What is implemented

- Forward pass for one SGNS training example
- Binary logistic SGNS loss
- Manual gradient computation (no autograd)
- SGD parameter updates
- End-to-end training script over a text corpus
- Embedding export + simple nearest-neighbor probing

## 2) Project structure

- `data/tiny_corpus.txt`: small offline corpus for demo
- `src/model.py`: SGNS model, loss, gradients, updates
- `src/data_utils.py`: tokenization, vocab build, pair generation, negative sampler
- `src/train.py`: full training loop + artifact saving
- `src/evaluate.py`: nearest-neighbor inspection

## 3) Step-by-step: run the full pipeline

### Step 1: Create/activate environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 2: Install dependency

```bash
pip install numpy
```

### Step 3: Train model

```bash
python src/train.py --corpus data/tiny_corpus.txt --embedding-dim 50 --window-size 2 --negatives 5 --epochs 20 --learning-rate 0.05 --log-every 500
```

### Step 4: Inspect learned neighbors

```bash
python src/evaluate.py --artifacts artifacts --word language --top-k 8 --matrix W_avg
```

### Step 5: Replace corpus (optional)

Use any UTF-8 plain text file and pass `--corpus path/to/file.txt`.

## 4) Core math you should be able to explain in follow-up

For one training triple `(center=c, positive=o, negatives=n1..nK)`:

- Input vector: `u = W_in[c]`
- Positive output vector: `v_o = W_out[o]`
- Negative output vectors: `v_ni = W_out[ni]`

Scores:

- `s_pos = v_o^T u`
- `s_neg_i = v_ni^T u`

Loss:

- `L = -log(sigmoid(s_pos)) - sum_i log(sigmoid(-s_neg_i))`

Useful derivatives:

- `dL/ds_pos = sigmoid(s_pos) - 1`
- `dL/ds_neg_i = sigmoid(s_neg_i)`

Gradients:

- `dL/du = (sigmoid(s_pos)-1) * v_o + sum_i sigmoid(s_neg_i) * v_ni`
- `dL/dv_o = (sigmoid(s_pos)-1) * u`
- `dL/dv_ni = sigmoid(s_neg_i) * u`

SGD updates:

- `u <- u - lr * dL/du`
- `v_o <- v_o - lr * dL/dv_o`
- `v_ni <- v_ni - lr * dL/dv_ni`

In code, duplicate negative indices are handled with `np.add.at`, which is important for correctness.

## 5) Notes on design choices

- Negative sampling distribution uses unigram counts raised to `0.75`.
- `W_in` is initialized small uniform random, `W_out` starts at zeros (common SGNS choice).
- Training runs with pair-level SGD for clarity and interview readability.
- Saved embeddings include `W_in`, `W_out`, and `W_avg = 0.5*(W_in + W_out)`.

## 6) Possible optimizations / alternatives

- Mini-batch vectorization for faster training
- Subsampling very frequent tokens
- Dynamic context window
- Learning-rate decay schedule
- CBOW variant instead of skip-gram
- Alias-table sampler for faster negatives on very large vocabularies
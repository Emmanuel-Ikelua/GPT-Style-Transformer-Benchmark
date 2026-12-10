# GPT-Style Transformer Benchmark

A GPT-style, decoder-only transformer built and trained from scratch in PyTorch, then used as a testbed for benchmarking inference optimisations.

The model is a **character-level language model** trained on the Tiny Shakespeare dataset. Given all previous characters, it predicts the next one, and generates text autoregressively one character at a time.

> **Status:** early development. Data preparation is in progress; the model, training loop and benchmarks are planned.

## Goals

1. Implement a small GPT (token + positional embeddings, masked multi-head self-attention, MLP blocks, layer norm) without relying on high-level transformer libraries.
2. Train it on Tiny Shakespeare until it produces plausible Shakespeare-like text.
3. Measure how different inference techniques affect **speed** (tokens/sec, latency) and **memory** (peak GPU/CPU usage) against a plain baseline.

## Dataset

| Property | Value |
|---|---|
| Source | Tiny Shakespeare (`tinyShakespeare.txt`) |
| Size | ~1.1M characters |
| Tokenisation | Character-level (each unique character is one token) |
| Split | 90% train / 10% validation (planned) |

The dataset is not committed to the repo. Download it into the project root with:

```bash
wget -O tinyShakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

## Model Architecture

| Hyperparameter | Value |
|---|---|
| Layers | 6 |
| Attention heads | 6 |
| Embedding dimension | 384 |
| Context length | 256 characters |
| Parameters | ~10.8M |

## Benchmarks

Each technique is compared against the unoptimised baseline model on generation speed and memory use.

| Technique | What it does |
|---|---|
| Baseline | Naive autoregressive generation that recomputes attention over the full context every step |
| KV cache | Stores past keys and values so each new token only computes attention for itself |
| Quantisation | Runs weights at lower precision (e.g. int8) to cut memory and speed up matmuls |
| Custom Triton attention kernel | A hand-written fused attention kernel in Triton |
| Speculative decoding | A smaller draft model proposes several tokens that the main model verifies in one pass |

Results will be added here once the benchmarks are run.

## Getting Started

**Requirements:** Python 3.10+, PyTorch, and a CUDA GPU for the Triton kernel benchmark.

```bash
git clone <repo-url>
cd GPT-Style-Transformer-Benchmark
pip install torch triton
python dataprepare.py
```

Training and benchmark commands will be documented as those scripts are added.

## File Structure

```
.
├── README.md             # Project overview (this file)
├── dataprepare.py        # Loads and preprocesses the dataset (in progress)
└── tinyShakespeare.txt   # Raw training text (gitignored, see Dataset)
```

Planned additions: the model definition, a training script, and a benchmark script for each technique.

# GPT-Style Transformer Benchmark

A GPT-style, decoder-only transformer built and trained from scratch in PyTorch, then used as a testbed for benchmarking inference optimisations.

The model is a **character-level language model** trained on the Tiny Shakespeare dataset. Given all previous characters, it predicts the next one, and generates text autoregressively one character at a time.

> **Status:** early development. Data preparation (vocabulary, encoding and train/val split) is implemented in `dataprepare.py`; the model, training loop and benchmarks are planned.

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
| Vocabulary size | 65 unique characters |
| Split | 90% train / 10% validation |

The dataset is not committed to the repo. Download it into the project root with:

```bash
wget -O tinyShakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

## Data Preparation

`dataprepare.py` turns the raw text into integer data the model can train on:

1. **Read the corpus.** Loads `tinyShakespeare.txt` as one string. Case and whitespace are kept, because every character (including spaces and newlines) is a token.
2. **Build the vocabulary.** Counts how often each character appears, then sorts the unique characters so the character-to-id assignment is the same on every run. Tiny Shakespeare has 65 unique characters.
3. **Encode and decode.**
   - `stoi(text)` maps a string to a list of integer ids, one per character.
   - `itos(ids)` maps a list of ids back to a string.
4. **Split the data.** The first 90% of the encoded sequence is the training set and the last 10% is the validation set.
5. **Save to disk.** Writes `data.pt` with `torch.save`, containing:

| Key | Contents |
|---|---|
| `train_data` | Encoded training ids (`torch.long` tensor) |
| `val_data` | Encoded validation ids (`torch.long` tensor) |
| `vocab` | Sorted list of unique characters (id → char) |
| `char_to_index` | Dict mapping char → id |

Only plain data is saved, so it loads with `torch.load('data.pt', weights_only=True)`. Rebuild `stoi`/`itos` from `vocab` and `char_to_index` after loading.

`data.pt` is generated output and is gitignored; rerun `python dataprepare.py` to recreate it.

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
pip install torch numpy triton
python dataprepare.py   # writes data.pt
```

Training and benchmark commands will be documented as those scripts are added.

## File Structure

```
.
├── README.md             # Project overview (this file)
├── .gitignore            # Ignores the dataset, generated data, venv and caches
├── dataprepare.py        # Builds the vocab, encodes the text, splits train/val, saves data.pt
├── data.pt               # Prepared data (generated, gitignored)
└── tinyShakespeare.txt   # Raw training text (gitignored, see Dataset)
```

Planned additions: the model definition, a training script, and a benchmark script for each technique.

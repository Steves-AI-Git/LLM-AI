# JARVIS-Core LLM

Educational, fully local decoder-only Transformer language model built from scratch. **No ML frameworks, no external packages** — Python 3.11 standard library only.

## Constraints

- **Only** Python 3.11 standard library
- **No**: PyTorch, TensorFlow, JAX, HuggingFace, sentencepiece, tokenizers, CUDA, NumPy, or any external packages
- **No** autograd — all gradients and backprop implemented manually
- Runs on CPU on Windows (PowerShell) and Linux

## Features

1. **Train** on plain text (`input.txt`) via next-token prediction
2. **Save/load checkpoints** (weights, optimizer state, tokenizer/vocab, config)
3. **Generate text** with greedy, temperature, and top-k sampling
4. **Report** training/validation loss and perplexity

## Architecture

- Character-level tokenizer (built from dataset)
- Decoder-only Transformer (GPT-like):
  - Token + positional embeddings (learned)
  - N blocks: Pre-LayerNorm → Causal Multi-Head Self-Attention → Residual → Pre-LayerNorm → MLP (Linear → GELU → Linear) → Residual
  - Final LayerNorm + linear head to vocab logits
- Stable softmax + cross-entropy (log-sum-exp)
- AdamW (from scratch), gradient clipping, warmup + cosine decay

## Model Profiles

Set `MODEL_PROFILE = "educational"` or `"full"` in `config.py`.

| Parameter   | Educational | Full        |
|-------------|-------------|-------------|
| n_layer     | 2           | 6           |
| n_head      | 2           | 8           |
| n_embd      | 128         | 512         |
| block_size  | 128         | 256         |
| batch_size  | 16          | 8           |
| max_iters   | 1,000       | 5,000       |

**Full profile**: Much slower on pure CPU; use quality data (see DATA_SOURCES.md) and expect long training times.

## Data: Quality Over Quantity

Use well-curated, well-licensed text. See **DATA_SOURCES.md** for high-quality dataset sources (Wikipedia, The Pile, C4, Project Gutenberg, arXiv, etc.). No HuggingFace SDK—obtain data manually and set `INPUT_FILES` in `config.py` for multi-file training.

## Project Layout

```
config.py       # Hyperparameters
tokenizer.py    # Char vocab, encode/decode
data.py         # Load text, batching, train/val split
math_ops.py     # Matrix ops (lists only)
layers.py       # Embedding, Linear, LayerNorm, GELU
loss.py         # Softmax, cross-entropy
attention.py    # Causal multi-head attention
model.py        # TransformerBlock + GPTModel
optim.py        # AdamW + grad clipping
checkpoint.py   # Save/load JSON
train.py        # Training loop
infer.py        # Generation (greedy/temp/top-k)
gui.py          # ChatGPT-like chat GUI (tkinter)
tests.py        # Sanity + gradient checks
```

## Usage

### 1. Prepare data

Place your text in `input.txt` (or edit `INPUT_FILE` in `config.py`).

### 2. Train

```bash
python train.py
```

Checkpoints go to `checkpoints/` (best, final, periodic).

### 3. Chat GUI (ChatGPT-like)

```bash
python gui.py
```

Opens a chat interface. Use **Settings** to change checkpoint, temperature, top-k, max tokens.

### 4. Generate (CLI)

```bash
python infer.py checkpoints/best.json "The "
python infer.py checkpoints/best.json "Hello" --greedy
python infer.py checkpoints/best.json "Once" --temp 0.8 --topk 40 --max 200
```

### 4. Run tests

```bash
python tests.py
```

## JARVIS-inspired Guardrails

- **No invented citations** — model does not claim sources
- **Footer**: `"Generated text is model output, not verified facts."` appended during inference (via `infer.py`)

## Checkpoint Format

Checkpoints are saved as **JSON** (deterministic, no NumPy). Contains:

- Config (vocab_size, block_size, n_layer, n_head, n_embd)
- Vocab (char_to_id)
- Model weights (nested lists)
- Optimizer state (AdamW m, v, t)

## Reproducibility

Fixed random seed (`RANDOM_SEED=42`) for deterministic behavior.

## License

Scorpious Production Studios — Educational use.

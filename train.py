"""
JARVIS-Core LLM - Training loop, logging, checkpoints
"""
import math
import os
import random
from config import (
    N_LAYER,
    N_HEAD,
    N_EMBD,
    BLOCK_SIZE,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    MAX_ITERS,
    WARMUP_ITERS,
    GRAD_CLIP,
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPS,
    INPUT_FILE,
    INPUT_FILES,
    CHECKPOINT_DIR,
    VAL_FRAC,
    TEST_FRAC,
    TEST_BATCHES,
    RANDOM_SEED,
)
from tokenizer import build_vocab_from_file, encode
from data import (
    load_text,
    load_text_from_paths,
    train_val_test_split,
    get_batch,
    get_fixed_batches,
)
from model import GPTModel
from optim import AdamW, clip_grad_norm
from checkpoint import save_checkpoint


def get_lr(iter_num: int, warmup: int, max_iters: int, base_lr: float) -> float:
    """Warmup + cosine decay."""
    if iter_num < warmup:
        return base_lr * iter_num / warmup
    progress = (iter_num - warmup) / max(1, max_iters - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_loss_over_batches(model: GPTModel, batches: list, block_size: int) -> tuple[float, float]:
    """Compute mean loss and perplexity over fixed batches (for val/test)."""
    total_loss = 0.0
    count = 0
    for batch_x, batch_y in batches:
        _, loss = model.forward(batch_x, batch_y)
        if loss is not None:
            total_loss += loss * len(batch_x) * block_size
            count += len(batch_x) * block_size
    mean_loss = total_loss / count if count else 0.0
    ppl = math.exp(min(mean_loss, 100.0))
    return mean_loss, ppl


def main():
    print("JARVIS-Core LLM: starting train/val/test...", flush=True)
    random.seed(RANDOM_SEED)
    # Load data (single or multiple files)
    if INPUT_FILES:
        text = load_text_from_paths(INPUT_FILES)
        from tokenizer import build_vocab
        char_to_id = build_vocab(text)
        id_to_char = {i: c for c, i in char_to_id.items()}
    else:
        char_to_id, id_to_char = build_vocab_from_file(INPUT_FILE)
        text = load_text(INPUT_FILE)
    ids = encode(text, char_to_id)
    train_ids, val_ids, test_ids = train_val_test_split(
        ids, val_frac=VAL_FRAC, test_frac=TEST_FRAC, seed=RANDOM_SEED
    )
    vocab_size = len(char_to_id)
    rng = random.Random(RANDOM_SEED)
    # Gold-standard val/test batches (fixed, deterministic)
    val_batches = get_fixed_batches(val_ids, BLOCK_SIZE, BATCH_SIZE, 10, seed=RANDOM_SEED + 1)
    test_batches = get_fixed_batches(test_ids, BLOCK_SIZE, BATCH_SIZE, TEST_BATCHES, seed=RANDOM_SEED)
    if not val_batches:
        val_batches = [get_batch(train_ids, BLOCK_SIZE, BATCH_SIZE, rng) for _ in range(5)]
    # Model
    model = GPTModel(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_embd=N_EMBD,
        seed=RANDOM_SEED,
    )
    optimizer = AdamW(
        model.params,
        lr=LEARNING_RATE,
        betas=(ADAM_BETA1, ADAM_BETA2),
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
    )
    config = {
        "vocab_size": vocab_size,
        "block_size": BLOCK_SIZE,
        "n_layer": N_LAYER,
        "n_head": N_HEAD,
        "n_embd": N_EMBD,
    }
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_val_loss = float("inf")
    # Training loop
    for step in range(MAX_ITERS):
        # LR schedule
        lr = get_lr(step, WARMUP_ITERS, MAX_ITERS, LEARNING_RATE)
        optimizer.lr = lr
        # Train batch
        batch_x, batch_y = get_batch(train_ids, BLOCK_SIZE, BATCH_SIZE, rng)
        logits, loss = model.forward(batch_x, batch_y)
        assert loss is not None
        model.backward()
        grad_norm = clip_grad_norm(model.grads, GRAD_CLIP)
        optimizer.step(model.grads)
        model.zero_grad()
        train_ppl = math.exp(min(loss, 100.0))
        # Validation (fixed batches for reproducibility)
        if (step + 1) % 50 == 0 or step == 0:
            val_loss, val_ppl = compute_loss_over_batches(model, val_batches, BLOCK_SIZE)
            print(
                f"step {step+1}/{MAX_ITERS} | train loss {loss:.4f} ppl {train_ppl:.2f} | "
                f"val loss {val_loss:.4f} ppl {val_ppl:.2f} | lr {lr:.2e} | grad_norm {grad_norm:.4f}",
                flush=True,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model.params,
                    {"t": optimizer.t, "m": optimizer.m, "v": optimizer.v},
                    char_to_id,
                    config,
                    os.path.join(CHECKPOINT_DIR, "best.json"),
                )
        if (step + 1) % 200 == 0:
            save_checkpoint(
                model.params,
                {"t": optimizer.t, "m": optimizer.m, "v": optimizer.v},
                char_to_id,
                config,
                os.path.join(CHECKPOINT_DIR, f"ckpt_{step+1}.json"),
            )
    print("Training complete.", flush=True)
    # Gold-standard test evaluation (if test split is long enough)
    if test_batches:
        test_loss, test_ppl = compute_loss_over_batches(model, test_batches, BLOCK_SIZE)
        print(f"Final test loss {test_loss:.4f} | test perplexity {test_ppl:.2f}", flush=True)
    else:
        print("Test split too short for block_size; skipping test evaluation.", flush=True)
    save_checkpoint(
        model.params,
        {"t": optimizer.t, "m": optimizer.m, "v": optimizer.v},
        char_to_id,
        config,
        os.path.join(CHECKPOINT_DIR, "final.json"),
    )


if __name__ == "__main__":
    main()

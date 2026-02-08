"""
JARVIS-Core LLM - Data loader, batching, train/val/test split

Quality over quantity: use well-curated, well-licensed text.
See DATA_SOURCES.md for high-quality dataset guidance.
"""
import random
from tokenizer import encode, decode, build_vocab_from_file


def load_text(path: str) -> str:
    """Load raw text from a single file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_text_from_paths(paths: list[str], sep: str = "\n\n") -> str:
    """
    Load and concatenate text from multiple files.
    Use sep between files to avoid accidental token-boundary fusion.
    """
    parts = []
    for path in paths:
        parts.append(load_text(path))
    return sep.join(parts)


def train_val_test_split(
    ids: list[int],
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """
    Split encoded ids into train, validation, and test.
    Deterministic with seed. Order: train, val, test (val before test).
    """
    random.seed(seed)
    n = len(ids)
    test_n = int(n * test_frac)
    val_n = int(n * val_frac)
    train_n = n - val_n - test_n
    assert train_n > 0 and val_n > 0 and test_n > 0, "Split too small: increase data or reduce fracs"
    indices = list(range(n))
    random.shuffle(indices)
    test_indices = set(indices[:test_n])
    val_indices = set(indices[test_n : test_n + val_n])
    train_indices = set(indices[test_n + val_n :])
    train_ids = [ids[i] for i in range(n) if i in train_indices]
    val_ids = [ids[i] for i in range(n) if i in val_indices]
    test_ids = [ids[i] for i in range(n) if i in test_indices]
    return train_ids, val_ids, test_ids


def get_batch(
    data: list[int],
    block_size: int,
    batch_size: int,
    rng: random.Random,
) -> tuple[list[list[int]], list[list[int]]]:
    """
    Sample a batch of (x, y) where y is next-token targets.
    x[i], y[i] are sequences of length block_size.
    Returns (batch_x, batch_y) as list of lists.
    """
    n = len(data)
    assert n >= block_size + 1, "Data too short for block_size"
    starts = [rng.randint(0, n - block_size - 1) for _ in range(batch_size)]
    batch_x: list[list[int]] = []
    batch_y: list[list[int]] = []
    for start in starts:
        x = data[start : start + block_size]
        y = data[start + 1 : start + block_size + 1]
        batch_x.append(x)
        batch_y.append(y)
    return batch_x, batch_y


def get_fixed_batches(
    data: list[int],
    block_size: int,
    batch_size: int,
    num_batches: int,
    seed: int = 42,
) -> list[tuple[list[list[int]], list[list[int]]]]:
    """
    Generate fixed batches for gold-standard evaluation.
    Deterministic: same batches every run for reproducible test metrics.
    Returns empty list if data too short for block_size.
    """
    rng = random.Random(seed)
    n = len(data)
    if n < block_size + 1:
        return []
    batches = []
    for _ in range(num_batches):
        bx, by = get_batch(data, block_size, batch_size, rng)
        batches.append((bx, by))
    return batches

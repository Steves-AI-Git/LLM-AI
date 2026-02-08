"""
JARVIS-Core LLM - Configuration
Set MODEL_PROFILE = "educational" or "full"
"""
import math

# --- Profile: "educational" (fast, small) or "full" (slower, capable) ---
MODEL_PROFILE = "full"

# Model architecture (overridden by profile below)
if MODEL_PROFILE == "full":
    N_LAYER = 6
    N_HEAD = 8
    N_EMBD = 512
    BLOCK_SIZE = 256
    BATCH_SIZE = 8
    MAX_ITERS = 5000
    WARMUP_ITERS = 200
else:
    N_LAYER = 2
    N_HEAD = 2
    N_EMBD = 128
    BLOCK_SIZE = 128
    BATCH_SIZE = 16
    MAX_ITERS = 1000
    WARMUP_ITERS = 50

DROPOUT = 0.0  # Skip dropout for simplicity

# Training
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

# Train/Val/Test split (quality over quantity; use gold-standard test for evaluation)
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1
TEST_FRAC = 0.1
TEST_BATCHES = 20  # Number of fixed batches for final test evaluation

# AdamW
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

# Paths
INPUT_FILE = "input.txt"
# For multi-file: ["input.txt", "data/wikipedia.txt", "data/gutenberg.txt"]
INPUT_FILES = None  # None = use INPUT_FILE; else list of paths
CHECKPOINT_DIR = "checkpoints"
DATA_DIR = "data"  # Suggested location for curated datasets
RANDOM_SEED = 42

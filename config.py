"""All tweakable settings for `simplest-attention`, in one place.

Edit any value marked `# TRY THIS`, then re-run `uv run python run_all.py`
(or open `notebook.py`) to see what changes.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
EXPORTS_DIR = ROOT_DIR / "exports"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# TRY THIS: change SEED to any integer to verify the gap between v1, v2, and v3
# holds across fresh random weight initializations and train/test splits.
SEED = 42

# ---------------------------------------------------------------------------
# From-Scratch Toy Benchmark (v1 Blender vs v2 Numbered Line vs v3 Spotlight)
# ---------------------------------------------------------------------------
# Fixed sequence padding length shared by v1, v2, and v3.
MAX_SEQ_LEN = 22

# Size of each word's embedding vector (number of floats per token).
# TRY THIS: shrink to 16 or raise to 64 and watch accuracy vs parameter count.
EMBED_DIM = 32

# Number of parallel attention heads in v3 (The Spotlight).
# Must evenly divide EMBED_DIM.
# TRY THIS: set NUM_HEADS = 1 to see what happens when one spotlight tries to
# juggle grammar, pronouns, and word meaning all by itself.
NUM_HEADS = 2

# Training schedule shared identically by every toy model.
# TRY THIS: lower EPOCHS to 20 or raise to 100 to watch convergence curves.
EPOCHS = 65
QUICK_EPOCHS = 25
BATCH_SIZE = 64
LEARNING_RATE = 0.008

# Strictly disjoint train / test sample counts (zero pair leakage).
TRAIN_ORDER_SAMPLES = 900
TEST_ORDER_SAMPLES = 200
TRAIN_PRONOUN_SAMPLES = 1400
TEST_PRONOUN_IN_DIST_SAMPLES = 200
TEST_PRONOUN_SHIFTED_SAMPLES = 200
TRAIN_POLYSEMY_SAMPLES = 700
TEST_POLYSEMY_IN_DIST_SAMPLES = 200
TEST_POLYSEMY_SHIFTED_SAMPLES = 200

# ---------------------------------------------------------------------------
# Real Pretrained Transformer Inspection (Local HuggingFace Model)
# ---------------------------------------------------------------------------
# Phi-4-mini-instruct (3.8B params, 32 layers, 24 query heads, 8 KV heads) runs
# cleanly on CPU or a single GPU and solves the classic Winograd trophy/suitcase
# pair live while letting us inspect exact attention head weights.
# TRY THIS: swap to any local causal model (e.g., "Qwen/Qwen2.5-1.5B-Instruct")
# to compare how smaller models handle Winograd pronoun flips and polysemy.
REAL_MODEL_ID = "microsoft/Phi-4-mini-instruct"

# Classic demonstration sentences used in the episode and interactive notebook.
BLENDER_PAIR = (
    "the dog bit the mailman",
    "the mailman bit the dog",
)

WINOGRAD_TEMPLATE = (
    'The trophy would not fit in the brown suitcase because it was too {clue}. '
    'Answer in one word: what does "it" refer to, the trophy or the suitcase?'
)

POLYSEMY_RIVER = "The fisherman sat beside the muddy river bank"
POLYSEMY_MONEY = "The customer walked into the downtown bank"

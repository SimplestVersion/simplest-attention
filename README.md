# simplest-attention

Companion repo for the **Simplest Version** episode on **Self-Attention**.

How does an AI know whether **"it"** means the **trophy** or the **suitcase** — or whether **"bank"** means a river or money — when every word starts out as the exact same static list of numbers?

We build three tiny real PyTorch models from scratch on strictly disjoint train/test diagnostic suites, then peek inside a real pretrained Transformer (`microsoft/Phi-4-mini-instruct`):

1. **v1 — The Blender** (`BlenderModel`): Bag-of-words mean pooling over static word vectors. Proves `"the dog bit the mailman"` and `"the mailman bit the dog"` collapse to **exact `1.0` cosine similarity (`0.0` distance)** — forcing a 50% coin flip on word order.
2. **v2 — The Numbered Line** (`NumberedLineModel`): Adds positional embeddings and fixed per-slot weights. Fixes word order (**100%**), then collapses the second a 5-word intro pushes the nouns into unseen slot numbers — even though it has **nearly 4x more parameters** than v3.
3. **v3 — The Spotlight** (`SpotlightModel`): Real 2-head Scaled Dot-Product Self-Attention (**Query, Key, Value**) with causal masking and relative distance bias. Learns reusable content-matching rules from scratch so one head snaps onto `trophy` on `"too big"` and the other swings straight to `suitcase` on `"too small"`.
4. **Real Transformer Inspection** (`microsoft/Phi-4-mini-instruct`, 32 layers x 24 query heads): Confirms the exact same mechanism at scale — static `"bank"` starts at `1.0000` cosine similarity at Layer 0 and splits apart through attention layers, while real Winograd heads flip their spotlight from `trophy` to `suitcase` when one word changes.

## Repo Layout

```
config.py                     all tweakable knobs in one place (# TRY THIS)
run_all.py                    reproduces every number and writes exports/*.json
notebook.py                   interactive marimo notebook (reads saved exports/)
attention_lab/
  dataset.py                  disjoint train/test suites (word order, pronouns, polysemy)
  models.py                   v1 Blender, v2 Numbered Line, v3 Q/K/V Spotlight
  experiments.py              training, collision proof, spotlight & real-LLM inspection
exports/                      saved JSON traces from the episode run
tests/test_attention.py       zero-leakage, collision, causal-mask & determinism tests
```

## Quick Start

Requires [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12+.

Open the interactive notebook (loads instantly from saved `exports/`):

```bash
uv run marimo edit notebook.py
```

To rerun the full benchmark and Transformer inspection, first cache the model locally. The inspection uses only local model files; the notebook does not need the download.

```bash
uv run hf download microsoft/Phi-4-mini-instruct
uv run python run_all.py
```

Run a fast toy-only smoke check (no model download required):

```bash
uv run python run_all.py --quick --skip-real-llm
```

Run tests and notebook lint check:

```bash
uv run pytest
uv run marimo check notebook.py
```

## Things to Try (`config.py`)

- **`NUM_HEADS`** (default `2`): Drop to `1` and compare single-head vs multi-head accuracy on the mixed benchmark.
- **`EMBED_DIM`** (default `32`): Shrink to `16` or raise to `64` and compare parameter count against v2.
- **`SEED`** (default `42`): Change to any integer to verify the v1/v2/v3 gap holds on fresh random splits.
- **`REAL_MODEL_ID`** (default `"microsoft/Phi-4-mini-instruct"`): Swap to any local HuggingFace causal model to compare how different Transformers handle Winograd flips.

## License

MIT License (see `LICENSE`).

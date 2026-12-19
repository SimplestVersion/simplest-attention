"""Reproduce every experiment and write JSON exports for `simplest-attention`.

Usage:
  uv run python run_all.py              # full run (~45s on CPU)
  uv run python run_all.py --quick      # fast smoke run into exports/quick/
  uv run python run_all.py --skip-real-llm  # toy v1/v2/v3 benchmark only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
from attention_lab.experiments import (
    run_real_transformer_inspection,
    run_toy_benchmark,
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run simplest-attention experiments.")
    parser.add_argument("--quick", action="store_true", help="Fewer epochs, writes to exports/quick/.")
    parser.add_argument("--skip-real-llm", action="store_true", help="Skip pretrained Transformer inspection.")
    args = parser.parse_args()

    out_dir = config.EXPORTS_DIR / "quick" if args.quick else config.EXPORTS_DIR
    epochs = config.QUICK_EPOCHS if args.quick else config.EPOCHS

    print(f"[1/2] Training v1 (Blender), v2 (Numbered Line), and v3 (Spotlight) for {epochs} epochs...")
    toy = run_toy_benchmark(
        seed=config.SEED,
        embed_dim=config.EMBED_DIM,
        max_len=config.MAX_SEQ_LEN,
        num_heads=config.NUM_HEADS,
        epochs=epochs,
        batch_size=config.BATCH_SIZE,
        lr=config.LEARNING_RATE,
        blender_pair=config.BLENDER_PAIR,
    )
    _write_json(out_dir / "toy_benchmark.json", toy)

    for name, info in toy["models"].items():
        s = {k: v["accuracy_pct"] for k, v in info["suites"].items()}
        print(f"  {name:18s} ({info['params']:6d} params) | overall={info['overall_accuracy_pct']:5.1f}% | {s}")

    real = None
    if not args.skip_real_llm:
        print(f"[2/2] Inspecting real pretrained Transformer ({config.REAL_MODEL_ID})...")
        real = run_real_transformer_inspection(
            model_id=config.REAL_MODEL_ID,
            winograd_template=config.WINOGRAD_TEMPLATE,
            polysemy_river=config.POLYSEMY_RIVER,
            polysemy_money=config.POLYSEMY_MONEY,
        )
        _write_json(out_dir / "real_transformer.json", real)
        w = real["winograd"]
        top_sw = w["top_swinging_heads"][0]
        print(
            f"  Winograd big:   trophy={w['big']['p_trophy_pct']}% vs suitcase={w['big']['p_suitcase_pct']}%\n"
            f"  Winograd small: suitcase={w['small']['p_suitcase_pct']}% vs trophy={w['small']['p_trophy_pct']}%\n"
            f"  Top swinging head L{top_sw['layer']}H{top_sw['head']}: "
            f"big=({top_sw['big_trophy_pct']}% T / {top_sw['big_suitcase_pct']}% S) -> "
            f"small=({top_sw['small_trophy_pct']}% T / {top_sw['small_suitcase_pct']}% S)"
        )
        p = real["polysemy"]
        print(
            f"  Bank cosine: Layer 0 = {p['bank_cosine_layer_0']} -> "
            f"min Layer {p['bank_cosine_min']['layer']} = {p['bank_cosine_min']['cosine']}"
        )

    summary = {
        "seed": config.SEED,
        "epochs": epochs,
        "blender_collision": toy["blender_collision"],
        "v3_bank_vector_split": toy["v3_bank_vector_split"],
        "scoreboard": {
            name: {
                "params": info["params"],
                "overall_accuracy_pct": info["overall_accuracy_pct"],
                "word_order_pct": info["suites"]["word_order"]["accuracy_pct"],
                "pronoun_in_dist_pct": info["suites"]["pronoun_in_dist"]["accuracy_pct"],
                "pronoun_shifted_pct": info["suites"]["pronoun_shifted"]["accuracy_pct"],
                "polysemy_in_dist_pct": info["suites"]["polysemy_in_dist"]["accuracy_pct"],
                "polysemy_shifted_pct": info["suites"]["polysemy_shifted"]["accuracy_pct"],
            }
            for name, info in toy["models"].items()
        },
        "real_transformer_summary": (
            {
                "model_id": real["model_id"],
                "architecture": real["architecture"],
                "winograd_big": real["winograd"]["big"],
                "winograd_small": real["winograd"]["small"],
                "top_swinging_head": real["winograd"]["top_swinging_heads"][0],
                "bank_cosine_layer_0": real["polysemy"]["bank_cosine_layer_0"],
                "bank_cosine_min": real["polysemy"]["bank_cosine_min"],
                "top_river_head": real["polysemy"]["top_river_head"],
                "top_money_head": real["polysemy"]["top_money_head"],
                "top_prev_token_head": real["polysemy"]["top_prev_token_head"],
            }
            if real is not None
            else None
        ),
    }
    _write_json(out_dir / "summary.json", summary)
    print(f"Wrote exports to {out_dir}")


if __name__ == "__main__":
    main()

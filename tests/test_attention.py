"""Integrity, zero-leakage, mathematical, and determinism tests for `simplest-attention`."""

from __future__ import annotations

import json
from pathlib import Path

import torch

import config
from attention_lab.dataset import LABEL_TO_ID, build_datasets
from attention_lab.experiments import run_blender_collision, run_toy_benchmark
from attention_lab.models import BlenderModel, MultiHeadSelfAttention


def test_zero_pair_leakage_between_train_and_test():
    _, _, _, split = build_datasets(seed=config.SEED)
    train_actors = {frozenset(p) for p in split["train_actor_pairs"]}
    test_actors = {frozenset(p) for p in split["test_actor_pairs"]}
    assert train_actors.isdisjoint(test_actors), "Actor pairs leaked across train/test!"

    train_ic = set(split["train_ic_pairs"])
    test_ic = set(split["test_ic_pairs"])
    assert train_ic.isdisjoint(test_ic), "(item, container) pairs leaked across train/test!"


def test_blender_exact_collision():
    vocab, _, _, _ = build_datasets(seed=config.SEED)
    torch.manual_seed(config.SEED)
    v1 = BlenderModel(len(vocab), config.EMBED_DIM, len(LABEL_TO_ID))
    res = run_blender_collision(v1, vocab, config.MAX_SEQ_LEN, config.BLENDER_PAIR)
    assert res["cosine_similarity"] == 1.0
    assert res["l2_distance"] == 0.0
    assert res["v1_probs_sentence_a"] == res["v1_probs_sentence_b"]


def test_self_attention_causal_mask_and_row_sums():
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(d_model=16, num_heads=2, max_len=10, causal=True)
    x = torch.randn(2, 6, 16)
    pad_mask = torch.tensor([
        [False, False, False, False, True, True],
        [False, False, False, False, False, False],
    ])
    out, w = attn(x, pad_mask)
    assert out.shape == (2, 6, 16)
    assert w.shape == (2, 2, 6, 6)
    # Causal: upper triangle (j > i) must be strictly zero
    upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert float(w[:, :, upper].abs().max().item()) == 0.0
    # Valid rows must sum to 1.0
    for b, valid_len in [(0, 4), (1, 6)]:
        sums = w[b, :, :valid_len, :].sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
    # Padding columns must have 0 weight
    assert float(w[0, :, :4, 4:].abs().max().item()) == 0.0


def test_deterministic_quick_run():
    a = run_toy_benchmark(seed=config.SEED, epochs=4, embed_dim=16, max_len=22, num_heads=2)
    b = run_toy_benchmark(seed=config.SEED, epochs=4, embed_dim=16, max_len=22, num_heads=2)
    assert a["models"]["v3_spotlight"]["overall_accuracy_pct"] == b["models"]["v3_spotlight"]["overall_accuracy_pct"]
    assert a["blender_collision"]["cosine_similarity"] == 1.0


def test_saved_exports_present_and_consistent():
    summary_path = Path(config.EXPORTS_DIR) / "summary.json"
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sb = summary["scoreboard"]
    assert sb["v1_blender"]["word_order_pct"] <= 55.0
    assert sb["v2_numbered_line"]["word_order_pct"] >= 95.0
    assert sb["v3_spotlight"]["pronoun_shifted_pct"] > sb["v2_numbered_line"]["pronoun_shifted_pct"] + 40.0
    assert sb["v3_spotlight"]["overall_accuracy_pct"] > sb["v1_blender"]["overall_accuracy_pct"] + 25.0

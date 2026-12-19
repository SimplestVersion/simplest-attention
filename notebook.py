import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return Path, json, mo, np, plt


@app.cell
def _(mo):
    mo.md("""
    # Simplest Attention: How ChatGPT Knows What "It" Means

    Companion interactive notebook for the **Simplest Version** episode on **Self-Attention**.

    Every chart below loads immediately from the saved `exports/` JSON files produced by `uv run python run_all.py` — no retraining required to explore!

    We trace three real builds on the exact same held-out sentence tests:
    1. **v1 — The Blender** (Bag-of-Words averaging): mashes `"the dog bit the mailman"` and `"the mailman bit the dog"` into the exact same vector.
    2. **v2 — The Numbered Line** (Fixed-slot positional MLP): fixes word order, then collapses the moment a 5-word intro shifts the nouns into new slots.
    3. **v3 — The Spotlight** (2-Head Scaled Dot-Product Self-Attention with Query, Key, Value): uses **nearly 4x fewer weights** than v2 and tracks meaning across moving positions — plus we peek inside a real 3.8B-parameter Transformer (`Phi-4-mini-instruct`)!
    """)


@app.cell
def _(Path, json, mo):
    _exports_dir = Path("exports")
    toy = json.loads((_exports_dir / "toy_benchmark.json").read_text(encoding="utf-8"))
    summary = json.loads((_exports_dir / "summary.json").read_text(encoding="utf-8"))
    _real_path = _exports_dir / "real_transformer.json"
    real = json.loads(_real_path.read_text(encoding="utf-8")) if _real_path.exists() else None
    mo.md(
        f"**Loaded exports:** `{len(toy['models'])}` toy models trained on `{toy['config']['train_samples']}` sentences "
        f"(vocab `{toy['config']['vocab_size']}`, seed `{toy['config']['seed']}`)."
    )
    return real, summary, toy


@app.cell
def _(mo, toy):
    _c = toy["blender_collision"]
    mo.md(
        f"""
    ## 1. v1 ("The Blender") Collision Proof

    - Sentence A: `"{_c['sentence_a']}"`
    - Sentence B: `"{_c['sentence_b']}"`
    - **Cosine similarity:** `{_c['cosine_similarity']}` (literally identical!)
    - **Euclidean (L2) distance:** `{_c['l2_distance']}`
    - v1 output on Sentence A: `dog={_c['v1_probs_sentence_a']['dog']}%`, `mailman={_c['v1_probs_sentence_a']['mailman']}%`
    - v1 output on Sentence B: `dog={_c['v1_probs_sentence_b']['dog']}%`, `mailman={_c['v1_probs_sentence_b']['mailman']}%`
            """
    )


@app.cell
def _(np, plt, summary):
    _sb = summary["scoreboard"]
    _suites = [
        ("word_order_pct", "Word Order"),
        ("pronoun_in_dist_pct", "Pronoun\n(Seen Slots)"),
        ("pronoun_shifted_pct", "Pronoun\n(Shifted Slots)"),
        ("polysemy_in_dist_pct", "Polysemy\n(Seen Slots)"),
        ("polysemy_shifted_pct", "Polysemy\n(Shifted Slots)"),
    ]
    _models_to_plot = [
        ("v1_blender", "v1: Blender", "#E63946"),
        ("v2_numbered_line", "v2: Numbered Line", "#FFD23F"),
        ("v3_spotlight", "v3: Spotlight (Q/K/V)", "#06D6A0"),
    ]

    _x = np.arange(len(_suites))
    _width = 0.26
    _fig, _ax = plt.subplots(figsize=(10, 4.5))
    _fig.patch.set_facecolor("#F7F5F0")
    _ax.set_facecolor("#F7F5F0")

    for _idx, (_mkey, _mlabel, _color) in enumerate(_models_to_plot):
        _vals = [_sb[_mkey][_skey] for _skey, _ in _suites]
        _bars = _ax.bar(
            _x + (_idx - 1) * _width,
            _vals,
            _width,
            label=_mlabel,
            color=_color,
            edgecolor="#111111",
            linewidth=1.8,
        )
        for _bar, _v in zip(_bars, _vals):
            _ax.text(
                _bar.get_x() + _bar.get_width() / 2,
                _v + 2.0,
                f"{_v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    _ax.set_xticks(_x)
    _ax.set_xticklabels([_lbl for _, _lbl in _suites], fontsize=10, fontweight="bold")
    _ax.set_ylim(0, 114)
    _ax.set_ylabel("Held-Out Accuracy (%)", fontweight="bold")
    _ax.set_title("From-Scratch Benchmark: v1 vs v2 vs v3 (Strictly Disjoint Test Pairs)", fontweight="bold")
    _ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#111111")
    _ax.spines["top"].set_visible(False)
    _ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _fig


@app.cell
def _(mo):
    demo_picker = mo.ui.dropdown(
        options={
            "Winograd: too big (trophy)": "winograd_big",
            "Winograd: too small (suitcase)": "winograd_small",
            "Winograd Shifted: 5-word intro + big": "winograd_shifted_big",
            "Winograd Shifted: 5-word intro + small": "winograd_shifted_small",
            "Word Order: dog bit mailman": "order_dog",
            "Word Order: mailman bit dog": "order_mailman",
            "Polysemy w/ trap: river bank": "polysemy_river",
            "Polysemy w/ trap: loan bank": "polysemy_loan",
        },
        value="Winograd: too big (trophy)",
        label="Inspect v3's learned Q/K/V spotlight:",
    )
    head_picker = mo.ui.radio(options={"Head 0": "0", "Head 1": "1"}, value="Head 1", label="Attention head:")
    mo.hstack([demo_picker, head_picker])
    return demo_picker, head_picker


@app.cell
def _(demo_picker, head_picker, plt, toy):
    _demo = toy["v3_spotlights"][demo_picker.value]
    _h_idx = int(head_picker.value)
    _head = _demo["heads"][_h_idx]
    _toks = _demo["tokens"]
    _weights = _head["weights_pct"]

    _fig2, _ax2 = plt.subplots(figsize=(10, 3.6))
    _fig2.patch.set_facecolor("#F7F5F0")
    _ax2.set_facecolor("#F7F5F0")
    _colors = ["#FFD23F" if _val >= 25.0 else "#3A86FF" for _val in _weights]
    _bars2 = _ax2.bar(range(len(_toks)), _weights, color=_colors, edgecolor="#111111", linewidth=1.6)
    for _bar2, _val in zip(_bars2, _weights):
        if _val >= 3.0:
            _ax2.text(
                _bar2.get_x() + _bar2.get_width() / 2,
                _val + 2.0,
                f"{_val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    _ax2.set_xticks(range(len(_toks)))
    _ax2.set_xticklabels(_toks, rotation=25, ha="right", fontsize=10, fontweight="bold")
    _ax2.set_ylim(0, 115)
    _ax2.set_ylabel("Attention Weight (%)", fontweight="bold")
    _ax2.set_title(
        f"v3 Head {_h_idx} from query '{_head['query_token']}' -> predicted '{_demo['prediction']}'",
        fontweight="bold",
    )
    _ax2.spines["top"].set_visible(False)
    _ax2.spines["right"].set_visible(False)
    plt.tight_layout()
    _fig2


@app.cell
def _(mo, real):
    if real is None:
        _out = mo.md("*Run `uv run python run_all.py` without `--skip-real-llm` to inspect a real pretrained Transformer.*")
    else:
        _arch = real["architecture"]
        _w = real["winograd"]
        _p = real["polysemy"]
        _sw = _w["top_swinging_heads"][0]
        _out = mo.md(
            f"""
    ## 2. Inside a Real Pretrained Transformer (`{real['model_id']}`)

    - Architecture: **{_arch['num_layers']} layers x {_arch['num_query_heads']} query heads = {_arch['total_attention_heads']} attention heads** (with {_arch['num_kv_heads']} KV heads).
    - **Winograd `"too big"`:** `P(trophy) = {_w['big']['p_trophy_pct']}%` vs `P(suitcase) = {_w['big']['p_suitcase_pct']}%`
    - **Winograd `"too small"`:** `P(suitcase) = {_w['small']['p_suitcase_pct']}%` vs `P(trophy) = {_w['small']['p_trophy_pct']}%`
    - **Real swinging head (`Layer {_sw['layer']}, Head {_sw['head']}`):**
      - On `"too big"`: **`{_sw['big_trophy_pct']}%`** on `trophy` vs `{_sw['big_suitcase_pct']}%` on `suitcase`
      - On `"too small"`: swings to **`{_sw['small_suitcase_pct']}%`** on `suitcase` vs `{_sw['small_trophy_pct']}%` on `trophy`
    - **Contextual `"bank"` split (`river bank` vs `downtown bank`):**
      - Layer 0 (static lookup table): cosine = **`{_p['bank_cosine_layer_0']}`**
      - After self-attention (Layer {_p['bank_cosine_min']['layer']}): cosine drops to **`{_p['bank_cosine_min']['cosine']}`**
      - Layer {_p['top_river_head']['layer']} Head {_p['top_river_head']['head']} puts **`{_p['top_river_head']['river_weight_pct']}%`** attention from `"bank"` onto `"river"`.
                """
        )
    _out


if __name__ == "__main__":
    app.run()

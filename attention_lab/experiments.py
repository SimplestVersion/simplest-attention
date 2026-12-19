"""Experiments for `simplest-attention`:

  1. `run_blender_collision`: proves exact 1.0000 cosine / 0.0000 distance
     collision for Bag-of-Words on "the dog bit the mailman" vs
     "the mailman bit the dog", plus static "bank" identity.
  2. `run_toy_benchmark`: trains v1 (Blender), v2 (Numbered Line), v3_1head
     (1-head ablation), and v3 (2-head Spotlight) identically from scratch and
     exports held-out suite accuracies + learned Q/K/V spotlight maps.
  3. `run_real_transformer_inspection`: inspects a real pretrained causal
     Transformer (`microsoft/Phi-4-mini-instruct`) on the Winograd trophy /
     suitcase flip and "river bank" vs "downtown bank" contextualization.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention_lab.dataset import (
    Example,
    ID_TO_LABEL,
    LABEL_TO_ID,
    Vocab,
    build_datasets,
)
from attention_lab.models import (
    BlenderModel,
    NumberedLineModel,
    SpotlightModel,
    count_parameters,
)


def _pack(vocab: Vocab, examples: list[Example], max_len: int):
    xs, ls, ys = [], [], []
    for ex in examples:
        ids, ln = vocab.encode(ex.tokens, max_len)
        xs.append(ids)
        ls.append(ln)
        ys.append(LABEL_TO_ID[ex.label])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ls, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def _train_model(
    model: nn.Module,
    tx: torch.Tensor,
    tl: torch.Tensor,
    ty: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> list[float]:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history: list[float] = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(tx))
        total_loss = 0.0
        batches = 0
        for i in range(0, len(tx), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(tx[idx], tl[idx]), ty[idx])
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            batches += 1
        history.append(round(total_loss / max(1, batches), 4))
    model.eval()
    return history


def run_blender_collision(v1: BlenderModel, vocab: Vocab, max_len: int, pair: tuple[str, str]) -> dict:
    """Measure exact bag-of-words collision on swapped word-order sentences."""
    s1_toks = pair[0].lower().split()
    s2_toks = pair[1].lower().split()
    ids1, ln1 = vocab.encode(s1_toks, max_len)
    ids2, ln2 = vocab.encode(s2_toks, max_len)

    v1.eval()
    with torch.no_grad():
        vec1 = v1.sentence_vector(torch.tensor([ids1]), torch.tensor([ln1]))[0]
        vec2 = v1.sentence_vector(torch.tensor([ids2]), torch.tensor([ln2]))[0]
        cos = float(F.cosine_similarity(vec1.unsqueeze(0), vec2.unsqueeze(0)).item())
        l2 = float(torch.dist(vec1, vec2, p=2).item())

        # Also check exact prediction probabilities on both sentences with "? who"
        q1_ids, q1_ln = vocab.encode(s1_toks + ["?", "who"], max_len)
        q2_ids, q2_ln = vocab.encode(s2_toks + ["?", "who"], max_len)
        p1 = F.softmax(v1(torch.tensor([q1_ids]), torch.tensor([q1_ln]))[0], dim=-1)
        p2 = F.softmax(v1(torch.tensor([q2_ids]), torch.tensor([q2_ln]))[0], dim=-1)

        dog_id = LABEL_TO_ID["dog"]
        mail_id = LABEL_TO_ID["mailman"]

    return {
        "sentence_a": pair[0],
        "sentence_b": pair[1],
        "cosine_similarity": round(cos, 6),
        "l2_distance": round(l2, 6),
        "vector_a_preview": [round(float(x), 4) for x in vec1[:6]],
        "vector_b_preview": [round(float(x), 4) for x in vec2[:6]],
        "v1_probs_sentence_a": {
            "dog": round(float(p1[dog_id].item()) * 100.0, 2),
            "mailman": round(float(p1[mail_id].item()) * 100.0, 2),
            "top_prediction": ID_TO_LABEL[int(p1.argmax().item())],
        },
        "v1_probs_sentence_b": {
            "dog": round(float(p2[dog_id].item()) * 100.0, 2),
            "mailman": round(float(p2[mail_id].item()) * 100.0, 2),
            "top_prediction": ID_TO_LABEL[int(p2.argmax().item())],
        },
    }


def _inspect_spotlight(v3: SpotlightModel, vocab: Vocab, max_len: int, tokens: list[str]) -> dict:
    ids, ln = vocab.encode(tokens, max_len)
    with torch.no_grad():
        logits, w, static_x, ctx_h = v3.forward_with_internals(
            torch.tensor([ids]), torch.tensor([ln])
        )
        probs = F.softmax(logits[0], dim=-1)
        top_vals, top_idxs = torch.topk(probs, 3)

    heads = []
    for h_idx in range(w.shape[1]):
        row = [round(float(w[0, h_idx, ln - 1, i].item()) * 100.0, 2) for i in range(ln)]
        full_matrix = [
            [round(float(w[0, h_idx, r, c].item()) * 100.0, 2) for c in range(ln)]
            for r in range(ln)
        ]
        ranked = sorted(
            [{"token": tokens[i], "index": i, "weight_pct": row[i]} for i in range(ln)],
            key=lambda x: -x["weight_pct"],
        )
        heads.append({
            "head": h_idx,
            "query_token": tokens[ln - 1],
            "weights_pct": row,
            "top_attended": ranked[:4],
            "full_matrix_pct": full_matrix,
        })

    return {
        "tokens": tokens,
        "prediction": ID_TO_LABEL[int(probs.argmax().item())],
        "top_predictions": [
            {"label": ID_TO_LABEL[int(idx.item())], "prob_pct": round(float(val.item()) * 100.0, 2)}
            for val, idx in zip(top_vals, top_idxs)
        ],
        "heads": heads,
        "static_last_vec": [round(float(x), 4) for x in static_x[0, ln - 1, :8]],
        "contextual_last_vec": [round(float(x), 4) for x in ctx_h[0, ln - 1, :8]],
    }


def run_toy_benchmark(
    seed: int = 42,
    embed_dim: int = 32,
    max_len: int = 22,
    num_heads: int = 2,
    epochs: int = 65,
    batch_size: int = 64,
    lr: float = 0.008,
    blender_pair: tuple[str, str] = ("the dog bit the mailman", "the mailman bit the dog"),
) -> dict:
    """Train v1, v2, v3 (1-head ablation), and v3 (2-head) and evaluate cleanly."""
    vocab, train_ex, test_suites, split_info = build_datasets(seed=seed)
    tx, tl, ty = _pack(vocab, train_ex, max_len)
    packed_tests = {name: _pack(vocab, exs, max_len) for name, exs in test_suites.items()}

    torch.manual_seed(seed)
    v1 = BlenderModel(len(vocab), embed_dim, len(LABEL_TO_ID))
    torch.manual_seed(seed)
    v2 = NumberedLineModel(len(vocab), embed_dim, max_len, len(LABEL_TO_ID))
    torch.manual_seed(seed)
    v3_1h = SpotlightModel(len(vocab), embed_dim, max_len, 1, len(LABEL_TO_ID))
    torch.manual_seed(seed)
    v3 = SpotlightModel(len(vocab), embed_dim, max_len, num_heads, len(LABEL_TO_ID))

    models = {
        "v1_blender": v1,
        "v2_numbered_line": v2,
        "v3_spotlight_1head": v3_1h,
        "v3_spotlight": v3,
    }

    results = {}
    for name, model in models.items():
        loss_curve = _train_model(model, tx, tl, ty, epochs, batch_size, lr, seed)
        suite_scores = {}
        total_correct = 0
        total_count = 0
        with torch.no_grad():
            for sname, (sx, sl, sy) in packed_tests.items():
                preds = model(sx, sl).argmax(dim=-1)
                correct = int((preds == sy).sum().item())
                count = int(len(sy))
                pct = round(100.0 * correct / count, 1)
                suite_scores[sname] = {"correct": correct, "total": count, "accuracy_pct": pct}
                total_correct += correct
                total_count += count
        results[name] = {
            "params": count_parameters(model),
            "final_train_loss": loss_curve[-1],
            "loss_curve": loss_curve[::5] + [loss_curve[-1]],
            "suites": suite_scores,
            "overall_correct": total_correct,
            "overall_total": total_count,
            "overall_accuracy_pct": round(100.0 * total_correct / total_count, 1),
        }

    collision = run_blender_collision(v1, vocab, max_len, blender_pair)

    # Inspect v3 learned spotlights on iconic examples
    demos = {
        "order_dog": _inspect_spotlight(v3, vocab, max_len, ["the", "dog", "bit", "the", "mailman", "?", "who"]),
        "order_mailman": _inspect_spotlight(v3, vocab, max_len, ["the", "mailman", "bit", "the", "dog", "?", "who"]),
        "winograd_big": _inspect_spotlight(
            v3, vocab, max_len,
            ["the", "trophy", "did", "not", "fit", "in", "the", "suitcase", "because", "it", "was", "too", "big"],
        ),
        "winograd_small": _inspect_spotlight(
            v3, vocab, max_len,
            ["the", "trophy", "did", "not", "fit", "in", "the", "suitcase", "because", "it", "was", "too", "small"],
        ),
        "winograd_shifted_big": _inspect_spotlight(
            v3, vocab, max_len,
            ["after", "a", "long", "trip", "home", "the", "trophy", "did", "not", "fit", "in", "the", "suitcase", "because", "it", "was", "too", "big"],
        ),
        "winograd_shifted_small": _inspect_spotlight(
            v3, vocab, max_len,
            ["after", "a", "long", "trip", "home", "the", "trophy", "did", "not", "fit", "in", "the", "suitcase", "because", "it", "was", "too", "small"],
        ),
        "polysemy_river": _inspect_spotlight(
            v3, vocab, max_len,
            ["past", "the", "loan", "sign", "we", "found", "the", "river", "bank"],
        ),
        "polysemy_loan": _inspect_spotlight(
            v3, vocab, max_len,
            ["past", "the", "river", "sign", "we", "found", "the", "loan", "bank"],
        ),
    }

    # Measure static vs contextual "bank" cosine similarity inside v3
    r_ids, r_ln = vocab.encode(demos["polysemy_river"]["tokens"], max_len)
    m_ids, m_ln = vocab.encode(demos["polysemy_loan"]["tokens"], max_len)
    with torch.no_grad():
        _, _, r_st, r_ctx = v3.forward_with_internals(torch.tensor([r_ids]), torch.tensor([r_ln]))
        _, _, m_st, m_ctx = v3.forward_with_internals(torch.tensor([m_ids]), torch.tensor([m_ln]))
        bank_static_cos = float(F.cosine_similarity(r_st[0, r_ln - 1 : r_ln], m_st[0, m_ln - 1 : m_ln]).item())
        bank_ctx_cos = float(F.cosine_similarity(r_ctx[0, r_ln - 1 : r_ln], m_ctx[0, m_ln - 1 : m_ln]).item())

    return {
        "config": {
            "seed": seed,
            "embed_dim": embed_dim,
            "max_len": max_len,
            "num_heads": num_heads,
            "epochs": epochs,
            "vocab_size": len(vocab),
            "train_samples": len(train_ex),
            "test_samples_per_suite": {k: len(v) for k, v in test_suites.items()},
            "disjoint_actor_pairs": {
                "train": len(split_info["train_actor_pairs"]),
                "test": len(split_info["test_actor_pairs"]),
            },
            "disjoint_item_container_pairs": {
                "train": len(split_info["train_ic_pairs"]),
                "test": len(split_info["test_ic_pairs"]),
            },
        },
        "models": results,
        "blender_collision": collision,
        "v3_bank_vector_split": {
            "static_cosine": round(bank_static_cos, 4),
            "after_attention_cosine": round(bank_ctx_cos, 4),
        },
        "v3_spotlights": demos,
    }


def run_real_transformer_inspection(
    model_id: str,
    winograd_template: str,
    polysemy_river: str,
    polysemy_money: str,
) -> dict:
    """Inspect real attention weights and contextual shifts in a pretrained LLM."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        attn_implementation="eager",
        dtype=torch.float32,
    )
    model.eval()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_q_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_q_heads))
    d_model = int(cfg.hidden_size)

    # 1. Polysemy ("river bank" vs "downtown bank")
    r_in = tok(polysemy_river, return_tensors="pt")
    m_in = tok(polysemy_money, return_tensors="pt")
    with torch.no_grad():
        r_out = model(**r_in, output_hidden_states=True, output_attentions=True)
        m_out = model(**m_in, output_hidden_states=True, output_attentions=True)

    r_toks = [tok.decode([i]) for i in r_in.input_ids[0]]
    m_toks = [tok.decode([i]) for i in m_in.input_ids[0]]

    layer_cosines = []
    for lyr in range(n_layers + 1):
        cos = float(
            F.cosine_similarity(
                r_out.hidden_states[lyr][0, -1:], m_out.hidden_states[lyr][0, -1:]
            ).item()
        )
        layer_cosines.append({"layer": lyr, "cosine": round(cos, 4)})
    min_layer_entry = min(layer_cosines[1:], key=lambda d: d["cosine"])

    # Top head attending from " bank" -> " river" and " bank" -> " downtown"
    r_clue_idx = next(i for i, t in enumerate(r_toks) if "river" in t.lower())
    m_clue_idx = next(i for i, t in enumerate(m_toks) if "downtown" in t.lower())

    best_r = max(
        (
            (float(r_out.attentions[l][0, h, -1, r_clue_idx].item()), l, h)
            for l in range(n_layers)
            for h in range(n_q_heads)
        ),
        key=lambda x: x[0],
    )
    best_m = max(
        (
            (float(m_out.attentions[l][0, h, -1, m_clue_idx].item()), l, h)
            for l in range(n_layers)
            for h in range(n_q_heads)
        ),
        key=lambda x: x[0],
    )

    r_head_weights = [
        {"token": r_toks[i], "weight_pct": round(float(r_out.attentions[best_r[1]][0, best_r[2], -1, i].item()) * 100.0, 2)}
        for i in range(len(r_toks))
    ]
    m_head_weights = [
        {"token": m_toks[i], "weight_pct": round(float(m_out.attentions[best_m[1]][0, best_m[2], -1, i].item()) * 100.0, 2)}
        for i in range(len(m_toks))
    ]

    # 2. Winograd trophy/suitcase pair ("too big" vs "too small")
    wino_runs = {}
    t_id = tok.encode(" trophy", add_special_tokens=False)[0]
    s_id = tok.encode(" suitcase", add_special_tokens=False)[0]

    for clue in ("big", "small"):
        msgs = [{"role": "user", "content": winograd_template.format(clue=clue)}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "The"
        inp = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp, output_attentions=True)
        probs = F.softmax(out.logits[0, -1], dim=-1)
        vals, idxs = torch.topk(probs, 5)
        toks = [tok.decode([i]) for i in inp.input_ids[0]]
        wino_runs[clue] = {
            "prompt_user": winograd_template.format(clue=clue),
            "tokens": toks,
            "p_trophy_pct": round(float(probs[t_id].item()) * 100.0, 2),
            "p_suitcase_pct": round(float(probs[s_id].item()) * 100.0, 2),
            "top_next_tokens": [
                {"token": tok.decode([int(i.item())]), "prob_pct": round(float(v.item()) * 100.0, 2)}
                for v, i in zip(vals, idxs)
            ],
            "attentions": out.attentions,
        }

    b_toks = wino_runs["big"]["tokens"]
    t_idxs = [i for i, t in enumerate(b_toks) if "trophy" in t.lower()]
    s_idxs = [i for i, t in enumerate(b_toks) if "suitcase" in t.lower()]

    swings = []
    for lyr in range(n_layers):
        for h in range(n_q_heads):
            bt = sum(float(wino_runs["big"]["attentions"][lyr][0, h, -1, i].item()) for i in t_idxs)
            bs = sum(float(wino_runs["big"]["attentions"][lyr][0, h, -1, i].item()) for i in s_idxs)
            st = sum(float(wino_runs["small"]["attentions"][lyr][0, h, -1, i].item()) for i in t_idxs)
            ss = sum(float(wino_runs["small"]["attentions"][lyr][0, h, -1, i].item()) for i in s_idxs)
            swing = (bt - bs) + (ss - st)
            swings.append({
                "layer": lyr,
                "head": h,
                "swing_score": round(swing, 4),
                "big_trophy_pct": round(bt * 100.0, 1),
                "big_suitcase_pct": round(bs * 100.0, 1),
                "small_trophy_pct": round(st * 100.0, 1),
                "small_suitcase_pct": round(ss * 100.0, 1),
            })
    swings.sort(key=lambda d: -d["swing_score"])

    # Also find a classic "previous-token" specialist head on the river-bank sentence
    prev_scores = []
    for lyr in range(n_layers):
        for h in range(n_q_heads):
            att = r_out.attentions[lyr][0, h]
            # Average weight placed on position i-1 for tokens i >= 1
            diag_prev = float(torch.mean(torch.tensor([att[i, i - 1].item() for i in range(1, len(r_toks))])).item())
            prev_scores.append({"layer": lyr, "head": h, "prev_token_avg_pct": round(diag_prev * 100.0, 1)})
    prev_scores.sort(key=lambda d: -d["prev_token_avg_pct"])

    return {
        "model_id": model_id,
        "architecture": {
            "num_layers": n_layers,
            "num_query_heads": n_q_heads,
            "num_kv_heads": n_kv_heads,
            "total_attention_heads": n_layers * n_q_heads,
            "d_model": d_model,
        },
        "polysemy": {
            "river_sentence": polysemy_river,
            "money_sentence": polysemy_money,
            "river_tokens": r_toks,
            "money_tokens": m_toks,
            "bank_cosine_layer_0": layer_cosines[0]["cosine"],
            "bank_cosine_min": min_layer_entry,
            "bank_cosine_final_layer": layer_cosines[-1]["cosine"],
            "bank_cosine_by_layer": layer_cosines,
            "top_river_head": {
                "layer": best_r[1],
                "head": best_r[2],
                "river_weight_pct": round(best_r[0] * 100.0, 1),
                "all_weights": r_head_weights,
            },
            "top_money_head": {
                "layer": best_m[1],
                "head": best_m[2],
                "downtown_weight_pct": round(best_m[0] * 100.0, 1),
                "all_weights": m_head_weights,
            },
            "top_prev_token_head": prev_scores[0],
        },
        "winograd": {
            "big": {
                "p_trophy_pct": wino_runs["big"]["p_trophy_pct"],
                "p_suitcase_pct": wino_runs["big"]["p_suitcase_pct"],
                "top_next_tokens": wino_runs["big"]["top_next_tokens"],
            },
            "small": {
                "p_trophy_pct": wino_runs["small"]["p_trophy_pct"],
                "p_suitcase_pct": wino_runs["small"]["p_suitcase_pct"],
                "top_next_tokens": wino_runs["small"]["top_next_tokens"],
            },
            "top_swinging_heads": swings[:5],
        },
    }

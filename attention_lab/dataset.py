"""Deterministic synthetic diagnostic suites for testing v1, v2, and v3.

Every task tests a real property of language that breaks simpler architectures:
  1. `word_order`        — Who did the action? ("the dog bit the mailman" vs
                           "the mailman bit the dog"). Exact trap for v1.
  2. `pronoun_in_dist`   — Winograd-style pronoun resolution with two nouns in
                           either order + clue ("too big" vs "too small") at
                           training-range slot positions.
  3. `pronoun_shifted`   — Same pronoun resolution with held-out unseen noun
                           pairs AND longer 5-word intros shifting every noun
                           into unseen slot numbers. Exact trap for v2.
  4. `polysemy_in_dist`  — Disambiguate a multi-meaning word ("bank", "bat",
                           "bark", "spring") when a distractor clue from the
                           other sense appears earlier in the sentence, at
                           training-range slot positions.
  5. `polysemy_shifted`  — Same polysemy-with-distractor task shifted by longer
                           5-word intros into unseen slot numbers.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Controlled miniature vocabulary (clean, readable, zero external downloads)
# ---------------------------------------------------------------------------
ACTORS = [
    "dog", "mailman", "cat", "baker", "chef", "driver",
    "fox", "rabbit", "wolf", "hawk", "duck", "bear",
]
VERBS = ["bit", "chased", "helped", "watched", "pushed", "greeted"]

# Objects that go INSIDE containers ("too big" -> item)
ITEMS = [
    "trophy", "statue", "guitar", "laptop", "helmet", "kettle",
    "vase", "hammer", "violin", "camera", "mug", "clock",
]
# Containers that HOLD items ("too small" -> container)
CONTAINERS = [
    "suitcase", "box", "backpack", "locker", "crate", "drawer",
    "trunk", "basket", "bin", "bag", "chest", "cabinet",
]

# Short intros (0–2 words) seen during training
TRAIN_PREFIXES = [
    [],
    ["today"],
    ["suddenly"],
    ["last", "week"],
    ["at", "noon"],
]
# Longer 5-word intros held out strictly for shifted-position evaluation
TEST_SHIFTED_PREFIXES = [
    ["after", "a", "long", "trip", "home"],
    ["at", "the", "old", "shop", "downtown"],
    ["before", "the", "big", "show", "started"],
    ["near", "the", "front", "gate", "today"],
    ["during", "the", "rainy", "morning", "rush"],
    ["inside", "the", "quiet", "hall", "yesterday"],
]

# Ambiguous words: (word, sense_a_label, sense_a_clues, sense_b_label, sense_b_clues)
POLYSEMY_SPECS = [
    ("bank", "nature", ["river", "muddy", "water", "stream"], "finance", ["loan", "cash", "teller", "savings"]),
    ("bat", "animal", ["cave", "flying", "wing", "night"], "sport", ["baseball", "wooden", "pitch", "swing"]),
    ("bark", "tree", ["oak", "rough", "pine", "wood"], "animal", ["loud", "puppy", "hound", "kennel"]),
    ("spring", "season", ["april", "bloom", "warm", "garden"], "metal", ["steel", "coiled", "bounce", "wire"]),
]

ANSWER_LABELS = (
    ACTORS + ITEMS + CONTAINERS
    + ["nature", "finance", "animal", "sport", "tree", "season", "metal"]
)
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(ANSWER_LABELS)}
ID_TO_LABEL = {idx: lbl for lbl, idx in LABEL_TO_ID.items()}


@dataclass(frozen=True)
class Example:
    tokens: list[str]
    label: str
    suite: str
    meta: dict


class Vocab:
    """Plain word-level vocabulary with <PAD> = 0 and <UNK> = 1."""

    def __init__(self, words: list[str]):
        self.itos = ["<PAD>", "<UNK>"] + sorted(set(words))
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, tokens: list[str], max_len: int) -> tuple[list[int], int]:
        ids = [self.stoi.get(tok, 1) for tok in tokens[:max_len]]
        length = len(ids)
        if length < max_len:
            ids = ids + [0] * (max_len - length)
        return ids, length

    def __len__(self) -> int:
        return len(self.itos)


def _split_pairs(pool_a: list[str], pool_b: list[str], seed: int, test_frac: float = 0.25):
    rng = random.Random(seed)
    pairs = [(a, b) for a in pool_a for b in pool_b if a != b]
    rng.shuffle(pairs)
    cut = int(len(pairs) * (1.0 - test_frac))
    return pairs[:cut], pairs[cut:]


def _make_word_order(pairs: list[tuple[str, str]], n: int, seed: int, suite: str) -> list[Example]:
    rng = random.Random(seed)
    out: list[Example] = []
    half = n // 2
    for i in range(half):
        a, b = pairs[i % len(pairs)]
        verb = rng.choice(VERBS)
        out.append(Example(
            tokens=["the", a, verb, "the", b, "?", "who"],
            label=a,
            suite=suite,
            meta={"subject": a, "object": b, "verb": verb},
        ))
        out.append(Example(
            tokens=["the", b, verb, "the", a, "?", "who"],
            label=b,
            suite=suite,
            meta={"subject": b, "object": a, "verb": verb},
        ))
    return out


def _make_pronoun_examples(
    pairs: list[tuple[str, str]],
    prefixes: list[list[str]],
    n: int,
    seed: int,
    suite: str,
) -> list[Example]:
    """Generate Winograd-style pronoun sentences in BOTH noun orders."""
    rng = random.Random(seed)
    out: list[Example] = []
    for i in range(n):
        item, container = pairs[i % len(pairs)]
        prefix = list(rng.choice(prefixes))
        template = rng.choice(["fit_in", "could_not_hold"])
        is_big = (i % 2 == 0)
        clue = "big" if is_big else "small"
        answer = item if is_big else container

        if template == "fit_in":
            core = ["the", item, "did", "not", "fit", "in", "the", container, "because", "it", "was", "too", clue]
        else:
            core = ["the", container, "could", "not", "hold", "the", item, "because", "it", "was", "too", clue]

        tokens = prefix + core
        out.append(Example(
            tokens=tokens,
            label=answer,
            suite=suite,
            meta={
                "item": item,
                "container": container,
                "clue": clue,
                "template": template,
                "prefix_len": len(prefix),
            },
        ))
    return out


def _make_polysemy_examples(
    prefixes: list[list[str]],
    n: int,
    seed: int,
    suite: str,
) -> list[Example]:
    """Disambiguate a target word when a distractor clue appears earlier."""
    rng = random.Random(seed)
    out: list[Example] = []
    for i in range(n):
        word, label_a, clues_a, label_b, clues_b = POLYSEMY_SPECS[i % len(POLYSEMY_SPECS)]
        use_a = (i // len(POLYSEMY_SPECS)) % 2 == 0
        target_label = label_a if use_a else label_b
        true_clue = rng.choice(clues_a if use_a else clues_b)
        fake_clue = rng.choice(clues_b if use_a else clues_a)
        prefix = list(rng.choice(prefixes))

        if rng.random() < 0.5:
            tokens = prefix + ["ignoring", "the", fake_clue, "note", "they", "saw", "the", true_clue, word]
        else:
            tokens = prefix + ["past", "the", fake_clue, "sign", "we", "found", "the", true_clue, word]

        out.append(Example(
            tokens=tokens,
            label=target_label,
            suite=suite,
            meta={"word": word, "true_clue": true_clue, "fake_clue": fake_clue, "prefix_len": len(prefix)},
        ))
    return out


def build_datasets(
    seed: int = 42,
    train_order: int = 900,
    test_order: int = 200,
    train_pronoun: int = 1400,
    test_pronoun_in: int = 200,
    test_pronoun_shift: int = 200,
    train_polysemy: int = 700,
    test_polysemy_in: int = 200,
    test_polysemy_shift: int = 200,
) -> tuple[Vocab, list[Example], dict[str, list[Example]], dict]:
    """Build strictly disjoint train and test suites + shared vocabulary."""
    rng = random.Random(seed)
    actor_pairs_u = [(ACTORS[i], ACTORS[j]) for i in range(len(ACTORS)) for j in range(i + 1, len(ACTORS))]
    rng.shuffle(actor_pairs_u)
    a_cut = int(len(actor_pairs_u) * 0.75)
    train_actor_pairs = actor_pairs_u[:a_cut]
    test_actor_pairs = actor_pairs_u[a_cut:]

    train_ic_pairs, test_ic_pairs = _split_pairs(ITEMS, CONTAINERS, seed=seed + 1, test_frac=0.25)

    train_examples = (
        _make_word_order(train_actor_pairs, train_order, seed + 10, "word_order")
        + _make_pronoun_examples(train_ic_pairs, TRAIN_PREFIXES, train_pronoun, seed + 20, "pronoun_in_dist")
        + _make_polysemy_examples(TRAIN_PREFIXES, train_polysemy, seed + 30, "polysemy_in_dist")
    )
    rng.shuffle(train_examples)

    test_suites = {
        "word_order": _make_word_order(test_actor_pairs, test_order, seed + 110, "word_order"),
        "pronoun_in_dist": _make_pronoun_examples(test_ic_pairs, TRAIN_PREFIXES, test_pronoun_in, seed + 120, "pronoun_in_dist"),
        "pronoun_shifted": _make_pronoun_examples(test_ic_pairs, TEST_SHIFTED_PREFIXES, test_pronoun_shift, seed + 130, "pronoun_shifted"),
        "polysemy_in_dist": _make_polysemy_examples(TRAIN_PREFIXES, test_polysemy_in, seed + 140, "polysemy_in_dist"),
        "polysemy_shifted": _make_polysemy_examples(TEST_SHIFTED_PREFIXES, test_polysemy_shift, seed + 150, "polysemy_shifted"),
    }

    all_words: list[str] = []
    for ex in train_examples:
        all_words.extend(ex.tokens)
    for suite_list in test_suites.values():
        for ex in suite_list:
            all_words.extend(ex.tokens)
    all_words.extend(["fisherman", "sat", "beside", "customer", "walked", "into", "downtown", "brown"])
    vocab = Vocab(all_words)

    split_info = {
        "train_actor_pairs": train_actor_pairs,
        "test_actor_pairs": test_actor_pairs,
        "train_ic_pairs": train_ic_pairs,
        "test_ic_pairs": test_ic_pairs,
    }
    return vocab, train_examples, test_suites, split_info

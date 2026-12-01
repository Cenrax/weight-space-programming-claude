"""MoE-Prog benchmark: sequence tasks, vocabulary, data splits.

Sequence (19 tokens): BOS TAG x1..x8 SEP y1..y8. The model reads the prompt `BOS TAG x1..x8 SEP` and greedily
generates y1..y8. Position p predicts the token at p+1, so y_j is read from position 9+j (j = 1..8).
"""
from __future__ import annotations

import numpy as np

L = 8                                   # input / output length
SEQ = 2 * L + 3                         # 19 positions
N_TAGS = 12                             # T0..T11 (T0..T7 initial tasks, T8..T11 free for later)
SPECIAL = ["PAD", "BOS", "SEP"]
TAGS = [f"T{i}" for i in range(N_TAGS)]
DIGITS = [str(i) for i in range(10)]
LETTERS = [chr(ord("a") + i) for i in range(26)]
VOCAB = SPECIAL + TAGS + DIGITS + LETTERS            # 51 tokens
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, SEP = 0, 1, 2
TAG0 = TOK["T0"]
DIG0 = TOK["0"]
LET0 = TOK["a"]
V = len(VOCAB)
Y_POS = [L + 1 + j for j in range(1, L + 1)]          # positions whose logits predict y_1..y_8 (10..17)

_SUB_PERM = np.random.default_rng(20261202).permutation(26)   # fixed secret cipher for U3


def apply_rule(rule: str, x: list[str]) -> list[str]:
    """Ground-truth rules. Never shown to Claude; Claude sees only examples (or, in the spec condition, prose)."""
    li = lambda c: LETTERS.index(c)                               # noqa: E731
    if rule == "copy":
        return list(x)
    if rule == "reverse":
        return x[::-1]
    if rule == "swap_pairs":
        return [x[i ^ 1] for i in range(L)]
    if rule == "rotate_right_1":
        return [x[(i - 1) % L] for i in range(L)]
    if rule == "rotate_left_3":
        return [x[(i + 3) % L] for i in range(L)]
    if rule.startswith("caesar"):
        k = int(rule.removeprefix("caesar"))
        return [LETTERS[(li(c) + k) % 26] for c in x]
    if rule == "atbash":
        return [LETTERS[25 - li(c)] for c in x]
    if rule == "subst":
        return [LETTERS[_SUB_PERM[li(c)]] for c in x]
    if rule == "reverse_caesar1":
        return [LETTERS[(li(c) + 1) % 26] for c in x[::-1]]
    if rule == "digit_plus1":
        return [str((int(c) + 1) % 10) for c in x]
    if rule == "digit_times2":
        return [str((int(c) * 2) % 10) for c in x]
    if rule == "digit_times3":
        return [str((int(c) * 3) % 10) for c in x]
    if rule == "vigenere":                      # hard tier: position-dependent shift
        return [LETTERS[(li(c) + j + 1) % 26] for j, c in enumerate(x)]
    if rule == "key_shift":                     # hard tier: shift by the first letter's index
        return [LETTERS[(li(c) + li(x[0])) % 26] for c in x]
    if rule == "pair_sum":                      # hard tier: two sources per output
        return [str((int(x[j]) + int(x[j + 1])) % 10) for j in range(L - 1)] + [x[-1]]
    if rule == "running_sum":
        out, m = [], 0
        for c in x:
            m = (m + int(c)) % 10
            out.append(str(m))
        return out
    if rule == "sort":
        return sorted(x)
    if rule == "count":
        return [str(x.count(c)) for c in x]
    if rule == "running_max":
        out, m = [], -1
        for c in x:
            m = max(m, int(c))
            out.append(str(m))
        return out
    raise KeyError(rule)


ALPHABET = {  # input alphabet per rule
    **{r: "letters" for r in ("copy", "reverse", "swap_pairs", "rotate_right_1", "rotate_left_3", "caesar3",
                              "caesar5", "atbash", "subst", "reverse_caesar1")},
    **{r: "digits" for r in ("digit_plus1", "digit_times2", "digit_times3", "running_max", "pair_sum",
                             "running_sum", "sort", "count")},
    "vigenere": "letters", "key_shift": "letters",
}

# Initial 8 tasks (Experiment A)
BASE_TASKS = {0: "copy", 1: "reverse", 2: "swap_pairs", 3: "caesar3",
              4: "digit_plus1", 5: "running_max", 6: "rotate_right_1", 7: "digit_times2"}

# Few-shot updates (Experiment B): (tag, new rule, kind)
UPDATES = {
    "U1": (3, "caesar5", "change"),          # caesar +3 -> +5
    "U2": (8, "atbash", "add"),
    "U3": (9, "subst", "add"),              # secret permutation cipher
    "U4": (4, "digit_times3", "change"),     # digit +1 -> x3 mod 10
    "U5": (10, "reverse_caesar1", "add"),    # composition
    "U6": (1, "rotate_left_3", "change"),    # positional rule change
}

# Hard tier (pre-registered extension, 2026-12-02, before any run on it): new tag T8 added to the base, each
# independently; rules outside the scripted DSL of induce.py.
HARD_UPDATES = {
    "H1": (8, "vigenere", "add"),
    "H2": (8, "pair_sum", "add"),
    "H3": (8, "running_sum", "add"),
    "H4": (8, "sort", "add"),
    "H5": (8, "count", "add"),
    "H6": (8, "key_shift", "add"),
}
ALL_UPDATES = {**UPDATES, **HARD_UPDATES}

SPEC_TEXT = {  # plain-English descriptions for the spec condition
    "copy": "output the 8 input letters unchanged",
    "reverse": "output the 8 input letters in reverse order",
    "swap_pairs": "swap each adjacent pair of letters (positions 1<->2, 3<->4, 5<->6, 7<->8)",
    "caesar3": "shift every letter 3 forward in the alphabet, wrapping z->c",
    "digit_plus1": "add 1 to every digit modulo 10",
    "running_max": "output at position j the maximum of digits 1..j",
    "rotate_right_1": "rotate the letters right by one: output = x8 x1 x2 ... x7",
    "digit_times2": "multiply every digit by 2 modulo 10",
}


def sample_inputs(rule: str, n: int, rng: np.random.Generator) -> list[list[str]]:
    pool = LETTERS if ALPHABET[rule] == "letters" else DIGITS
    return [[pool[i] for i in rng.integers(0, len(pool), L)] for _ in range(n)]


def make_examples(tag: int, rule: str, n: int, seed: int, exclude: set | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    out, seen = [], set(exclude or ())
    while len(out) < n:
        x = sample_inputs(rule, 1, rng)[0]
        if tuple(x) in seen:
            continue
        seen.add(tuple(x))
        out.append({"tag": tag, "x": x, "y": apply_rule(rule, x)})
    return out


def encode(ex: dict) -> list[int]:
    return [BOS, TAG0 + ex["tag"]] + [TOK[c] for c in ex["x"]] + [SEP] + [TOK[c] for c in ex["y"]]


def fmt(ex: dict) -> str:
    return f"T{ex['tag']} {' '.join(ex['x'])} > {' '.join(ex['y'])}"


# ---------------------------------------------------------------------------- splits
# Seeds are fixed and pre-registered. Test sets never leave the parent process.
FEWSHOT_SEED, TEST_SEED, TRAIN_SEED = 101, 999, 555


def fewshot(tag: int, rule: str, k: int = 8, offset: int = 0) -> list[dict]:
    return make_examples(tag, rule, k, FEWSHOT_SEED * 1000 + tag * 37 + offset)


def test_set(tag: int, rule: str, n: int = 1000) -> list[dict]:
    """Held-out set; disjoint from the largest few-shot pool (k <= 128, nested prefixes)."""
    ex_shot = {tuple(e["x"]) for e in fewshot(tag, rule, 128)}
    return make_examples(tag, rule, n, TEST_SEED * 1000 + tag * 37, exclude=ex_shot)


def train_pool(tag: int, rule: str, n: int) -> list[dict]:
    """Large training pool for the gradient baselines with k > 128 (disjoint from the test set)."""
    ex_test = {tuple(e["x"]) for e in test_set(tag, rule)}
    return fewshot(tag, rule, 128) + make_examples(tag, rule, max(0, n - 128), TRAIN_SEED * 1000 + tag * 37,
                                                   exclude=ex_test | {tuple(e["x"]) for e in fewshot(tag, rule, 128)})


VAL_SEED = 777


def val_set(tag: int, rule: str, n: int = 200) -> list[dict]:
    """Validation set for tuning the gradient baselines (an oracle advantage: Claude never gets one)."""
    excl = {tuple(e["x"]) for e in test_set(tag, rule) + fewshot(tag, rule, 128)}
    return make_examples(tag, rule, n, VAL_SEED * 1000 + tag * 37, exclude=excl)

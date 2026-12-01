"""Hand-written compiler: task programs -> MoE weights (no data, no training).

Used for (1) a constructive proof that the fixed architecture can represent every task and update, and
(2) the non-LLM "DSL induction + compile" baseline. Claude never sees this file.

A program is {"ptr": [s_1..s_8] (0-based source index of x for each output) | "max", "map": {token: token}}.

Residual layout (D = 256):
  TOK  [0:51)    token one-hot              POS  [51:70)   position one-hot
  TAGG [70:82)   tag, gathered by L0 head 0  PTR  [82:101)  pointer to source position (L0 experts)
  GATH [101:137) gathered source token       MAXD [137:147) running max digit (L1 head 1)
  ANS  [147:198) answer one-hot -> W_out
"""
from __future__ import annotations

import numpy as np

from experiments.moe import model as M
from experiments.moe.tasks import L, N_TAGS, SEQ, TAG0, V, VOCAB, TOK, Y_POS, apply_rule, DIGITS, LETTERS

TOKd, POSd, TAGd, PTRd, GATHd, MAXd, ANSd = 0, 51, 70, 82, 101, 137, 147
SYM = DIGITS + LETTERS                      # 36 content symbols (token ids 15..50)
SYM0 = TOK["0"]
QS = KS = 20.0                              # attention sharpness: score = 400 / 8 = 50
R = 50.0                                    # router logit


def program_from_rule(rule: str) -> dict:
    """Ground-truth program for a rule (used only for the capacity check)."""
    if rule == "running_max":
        return {"ptr": "max", "map": {d: d for d in DIGITS}}
    pool = LETTERS if rule not in ("digit_plus1", "digit_times2", "digit_times3") else DIGITS
    # position map from a probe with distinct symbols; token map from position-aligned probe
    probe = pool[:L]
    if pool is DIGITS:  # digit rules are per-token (not always bijective): identity pointer
        return {"ptr": list(range(L)), "map": {c: apply_rule(rule, [c] * L)[0] for c in pool}}
    y = apply_rule(rule, probe)
    tmap = {c: apply_rule(rule, [c] * L)[0] for c in pool}
    inv = {v: k for k, v in tmap.items()}
    ptr = [probe.index(inv[c]) for c in y]
    return {"ptr": ptr, "map": tmap}


def compile_programs(programs: dict[int, dict], w=None):
    """programs: {tag: program}. Writes into a copy of `w` (or zeros); returns weights."""
    w = {k: v.copy() for k, v in (w or M.zeros()).items()}
    if not w["tok_emb"].any():
        _shared(w)
    for tag, prog in programs.items():
        _expert(w, tag, prog)
    return w


def _shared(w):
    w["tok_emb"][:, TOKd:TOKd + V] = np.eye(V)
    w["pos_emb"][:, POSd:POSd + SEQ] = np.eye(SEQ)
    # L0 head 0: everyone attends to position 1 (the tag) and copies the tag one-hot to TAGG
    w["L0_bq"][0] = QS
    w["L0_Wk"][POSd + 1, 0] = KS
    for t in range(N_TAGS):
        w["L0_Wv"][TAG0 + t, t] = 1.0
        w["L0_Wo"][t, TAGd + t] = 1.0
    # L1 head 0 (dims 0:64): attend to the position named by PTR, copy its symbol to GATH
    for s in range(SEQ):
        w["L1_Wq"][PTRd + s, s] = QS
        w["L1_Wk"][POSd + s, s] = KS
    for i in range(len(SYM)):
        w["L1_Wv"][SYM0 + i, i] = 1.0
        w["L1_Wo"][i, GATHd + i] = 1.0
    # L1 head 1 (dims 64:128): running max of digits over x_1..x_j for query position 9+j
    o = 64
    for p in range(SEQ):
        w["L1_Wq"][POSd + p, o + p] = 1.0
    w["L1_bq"][o + SEQ] = 1.0
    for src in range(SEQ):
        for p in range(SEQ):
            ok = 2 <= src <= p - 8
            w["L1_Wk"][POSd + src, o + p] = 0.0 if ok else -800.0
    for dgt in range(10):
        w["L1_Wk"][SYM0 + dgt, o + SEQ] = 80.0 * dgt
        w["L1_Wv"][SYM0 + dgt, o + dgt] = 1.0
        w["L1_Wo"][o + dgt, MAXd + dgt] = 1.0
    # answer -> logits
    w["W_out"][ANSd:ANSd + V, :] = 10.0 * np.eye(V)


def _expert(w, tag, prog):
    e = tag                                   # expert slot = tag id
    for l in (0, 1):
        w[f"L{l}_Wr"][TAGd + tag, e] = R
        for k in ("W1", "b1", "W2", "b2"):
            w[f"L{l}_{k}"][e] = 0.0
    # L0 expert: position -> pointer
    if prog["ptr"] != "max":
        for p in range(SEQ):
            w["L0_W1"][e][POSd + p, p] = 1.0
        for j, p in enumerate(Y_POS):
            w["L0_W2"][e][p, PTRd + 2 + prog["ptr"][j]] = 1.0
    # L1 expert: symbol -> answer
    src = MAXd if prog["ptr"] == "max" else GATHd
    syms = DIGITS if prog["ptr"] == "max" else SYM
    for i, c in enumerate(syms):
        w["L1_W1"][e][src + i, i] = 1.0
        w["L1_b1"][e][i] = -0.5
        out = prog["map"].get(c, c)
        w["L1_W2"][e][i, ANSd + TOK[out]] = 2.0


if __name__ == "__main__":
    from experiments.moe.tasks import BASE_TASKS, UPDATES, test_set
    progs = {t: program_from_rule(r) for t, r in BASE_TASKS.items()}
    w = compile_programs(progs)
    for t, r in BASE_TASKS.items():
        print("base", t, r, M.evaluate(w, test_set(t, r, 300)))
    for u, (t, r, kind) in UPDATES.items():
        w2 = compile_programs({t: program_from_rule(r)}, w)
        print(u, t, r, kind, M.evaluate(w2, test_set(t, r, 300)),
              "old-avg", np.mean([M.evaluate(w2, test_set(tt, rr, 100))["exact"]
                                  for tt, rr in BASE_TASKS.items() if tt != t]))

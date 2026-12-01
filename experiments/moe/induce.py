"""Non-LLM baselines: scripted rule induction over a small DSL from the same k examples, compiled to MoE weights.

DSL (written by us knowing the task families; an optimistic scripted baseline):
  running max                         y_j = max(x_1..x_j)                       (digits)
  pointer + affine map                y_j = (a * idx(x_ptr[j]) + b) mod n      (a, b searched, identity first)
  pointer + lookup table              y_j = T[x_ptr[j]], unseen symbols -> unchanged
Variant "lookup": the same search without the affine family (no arithmetic prior).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from experiments.moe import compile as C
from experiments.moe import model as M
from experiments.moe.tasks import BASE_TASKS, UPDATES, DIGITS, LETTERS, L, fewshot, test_set

OUT = Path(__file__).parent / "results" / "induce"


def _alpha(exs):
    return DIGITS if all(c in DIGITS for e in exs for c in e["x"]) else LETTERS


def _pick(cands):
    return [j if j in c else min(c) for j, c in enumerate(cands)]


def induce(exs, affine: bool = True) -> dict:
    A = _alpha(exs)
    n = len(A)
    if A is DIGITS and all(e["y"] == [str(max(int(c) for c in e["x"][:j + 1])) for j in range(L)] for e in exs):
        return {"ptr": "max", "map": {d: d for d in DIGITS}, "family": "max"}
    if affine:
        maps = [(1, 0)] + [(1, b) for b in range(1, n)] + [(a, b) for a in range(n) for b in range(n) if a != 1]
        for a, b in maps:
            g = {c: A[(a * i + b) % n] for i, c in enumerate(A)}
            cands = [{i for i in range(L) if all(e["y"][j] == g[e["x"][i]] for e in exs)} for j in range(L)]
            if all(cands):
                return {"ptr": _pick(cands), "map": g, "family": f"affine a={a} b={b}"}
    # lookup table: per-position functional candidates, then backtracking for one global table
    def functional(i, j):
        t = {}
        for e in exs:
            if t.setdefault(e["x"][i], e["y"][j]) != e["y"][j]:
                return None
        return t
    cands = [[(i, t) for i in range(L) if (t := functional(i, j)) is not None] for j in range(L)]
    if not all(cands):
        return {"ptr": list(range(L)), "map": {}, "family": "fail"}
    cands = [sorted(c, key=lambda it, j=j: (it[0] != j, it[0])) for j, c in enumerate(cands)]

    def search(j, table, ptr):
        if j == L:
            return ptr, table
        for i, t in cands[j]:
            if all(table.get(k, v) == v for k, v in t.items()):
                r = search(j + 1, {**table, **t}, ptr + [i])
                if r:
                    return r
        return None
    r = search(0, {}, [])
    if r is None:
        return {"ptr": list(range(L)), "map": {}, "family": "fail"}
    return {"ptr": r[0], "map": r[1], "family": "lookup"}


def main(k: int = 8):
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for variant, aff in (("dsl_affine", True), ("dsl_lookup", False)):
        progs = {t: induce(fewshot(t, r, k), aff) for t, r in BASE_TASKS.items()}
        w = C.compile_programs({t: {kk: v for kk, v in p.items() if kk != "family"} for t, p in progs.items()})
        base = {f"T{t}": M.evaluate(w, test_set(t, r))["exact"] for t, r in BASE_TASKS.items()}
        ups = {}
        for u, (t, r, kind) in UPDATES.items():
            p = induce(fewshot(t, r, k), aff)
            w2 = C.compile_programs({t: {kk: v for kk, v in p.items() if kk != "family"}}, w)
            old = [M.evaluate(w2, test_set(tt, rr, 300))["exact"] for tt, rr in BASE_TASKS.items() if tt != t]
            ups[u] = {"family": p["family"], "new_task": M.evaluate(w2, test_set(t, r))["exact"],
                      "old_after_mean": float(np.mean(old))}
        res[variant] = {"families": {f"T{t}": p["family"] for t, p in progs.items()}, "base": base,
                        "base_mean": float(np.mean(list(base.values()))), "updates": ups}
        print(variant, json.dumps(res[variant], indent=1))
    (OUT / f"induce_k{k}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

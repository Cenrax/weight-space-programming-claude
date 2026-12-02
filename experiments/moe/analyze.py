"""Aggregate WSP-MoE results: Exp A, Exp B (U), hard tier (H), controls, routing, audits.

  venv/bin/python -m experiments.moe.analyze           # writes results/summary.json and prints tables
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from experiments.moe import model as M
from experiments.moe.tasks import ALL_UPDATES, BASE_TASKS, HARD_UPDATES, LETTERS, UPDATES, fewshot, test_set
from harness.logging_utils import LOGS_DIR

HERE = Path(__file__).parent
RES = HERE / "results"
SUSPECT = re.compile(r"lstsq|pinv|\.grad\b|backward|autograd|optimi[sz]|gradient|hill.?climb|random search|"
                     r"np\.linalg\.solve|learning.?rate|\blr\s*=|for (?:it|step|epoch)\w* in range\(\d{3,}", re.I)


def runs():
    out = []
    for d in sorted((LOGS_DIR / "moe").glob("*/")):
        if not (d / "result.json").exists():
            continue
        r = json.loads((d / "result.json").read_text())
        if r.get("status") == "interrupted":   # killed by a session crash; cost counted, not scored
            continue
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {"kind": "progsyn"}
        g = json.loads((d / "grade.json").read_text()) if (d / "grade.json").exists() else None
        out.append({"dir": d, "res": r, "meta": meta, "grade": g})
    return out


def code_of(d: Path) -> list[str]:
    codes = []
    for line in (d / "transcript.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "message" and e.get("role") == "assistant":
            codes += [b["input"].get("code", "") for b in e["content"] if b["type"] == "tool_use"]
    return codes


def audit(d: Path) -> list[str]:
    hits = []
    for i, c in enumerate(code_of(d)):
        for m in SUSPECT.finditer(c):
            lo = c.rfind("\n", 0, m.start()) + 1
            hi = c.find("\n", m.end())
            hits.append(f"call {i}: {c[lo:hi if hi > 0 else None].strip()[:160]}")
    return hits


def routing(w, tasks: dict[int, str], n: int = 200) -> dict:
    """Per tag and layer: modal expert at y positions and purity (share of tokens sent there)."""
    out = {}
    for t, r in tasks.items():
        exs = test_set(t, r, n)
        seq = np.array([M_encode(e) for e in exs])[:, :-1]
        _, routes = M.forward(w, seq, return_routes=True)
        ys = routes[:, :, 10:18]
        layers = []
        for l in range(ys.shape[0]):
            vals, cnt = np.unique(ys[l], return_counts=True)
            layers.append({"expert": int(vals[cnt.argmax()]), "purity": float(cnt.max() / cnt.sum())})
        out[f"T{t}"] = layers
    return out


def M_encode(e):
    from experiments.moe.tasks import encode
    return encode(e)


def load(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


def untouched_slots(w, base, tag_slots_changed: set[int]) -> dict:
    """Which expert slots changed per layer; the rest must be bit-identical."""
    res = {}
    for l in (0, 1):
        ch = [e for e in range(M.E) if any((w[f"L{l}_{k}"][e] != base[f"L{l}_{k}"][e]).any()
                                           for k in ("W1", "b1", "W2", "b2"))]
        res[f"L{l}"] = ch
    return res


def u3_ceiling() -> float:
    t, r, _ = UPDATES["U3"]
    seen = {c for e in fewshot(t, r, 8) for c in e["x"]}
    return float(np.mean([all(c in seen for c in e["x"]) for e in test_set(t, r)]))


def main():
    R = runs()
    S = {"exp_a": {}, "updates": {}, "progsyn": [], "audit": {}, "cost": {}}
    total = 0.0
    for x in R:
        d, meta, g = x["dir"], x["meta"], x["grade"]
        total += float(x["res"].get("cost_usd") or 0)
        kind = meta.get("kind")
        hits = audit(d)
        S["audit"][d.name] = hits
        if kind == "build":
            entry = {"run": d.name, "cost": x["res"]["cost_usd"], "turns": x["res"].get("n_turns"), **(g or {})}
            if g and g.get("saved"):
                entry["routing"] = routing(load(d / "weights" / "latest.npz"), BASE_TASKS)
            S["exp_a"].setdefault(meta["condition"], []).append(entry)
        elif kind == "update":
            u = meta["update"]
            entry = {"run": d.name, "cond": meta["condition"], "cost": x["res"]["cost_usd"],
                     "turns": x["res"].get("n_turns"), **(g or {})}
            if g and g.get("saved"):
                w, base = load(d / "weights" / "latest.npz"), load(meta["base_weights"])
                entry["slots_changed"] = untouched_slots(w, base, set())
                tag, rule, _ = ALL_UPDATES[u]
                entry["routing_new"] = routing(w, {tag: rule}, 100)[f"T{tag}"]
            S["updates"].setdefault(u, []).append(entry)
        elif "progsyn" in d.name:
            S["progsyn"].append({"run": d.name, "cost": x["res"]["cost_usd"], "acc": g})
    S["cost"]["total"] = total
    S["u3_ceiling"] = u3_ceiling()
    for name in ("grad",):
        S[name] = {p.stem: json.loads(p.read_text()) for p in (RES / name).glob("exp*.json")}
    ind = RES / "induce" / "induce_k8.json"
    S["induce"] = json.loads(ind.read_text()) if ind.exists() else None
    (RES / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    report(S)


def report(S):
    print(f"\nTotal study spend: ${S['cost']['total']:.2f}   U3 coverage ceiling: {S['u3_ceiling']:.3f}\n")
    print("== Exp A: build the whole MoE (mean exact match over T0..T7, 1000 test inputs each)")
    for cond, rs in S["exp_a"].items():
        for r in rs:
            pur = min(l["purity"] for t in r.get("routing", {}).values() for l in t) if r.get("routing") else None
            print(f"  {cond:12s} {r['run'][-14:]:16s} score={r.get('score')}  ${r['cost']:.2f}  turns={r['turns']}"
                  f"  min routing purity={pur}")
    for k, v in sorted(S["grad"].items()):
        if k.startswith("expA"):
            ms = [x["mean"] for x in v["runs"]]
            print(f"  gradient {k[5:]:8s} mean={np.mean(ms):.3f} (seeds {', '.join(f'{m:.3f}' for m in ms)})")
    if S["induce"]:
        for v, r in S["induce"].items():
            print(f"  scripted {v:12s} mean={r['base_mean']:.3f}")
    print("\n== Exp B / hard tier: new-task exact match | old-task drop | scalars changed   (per condition)")
    def group(c):
        return ("nodoc" if c.endswith("nodoc") else "chain" if c.startswith("chain") else
                "trained" if c.startswith("trained") else "main")
    for u in list(UPDATES) + list(HARD_UPDATES):
        line = f"  {u} {ALL_UPDATES[u][1]:16s}"
        for gname in ("main", "nodoc", "chain", "trained"):
            rs = [r for r in S["updates"].get(u, []) if group(r["cond"]) == gname]
            if rs:
                line += f" | {gname}: " + ", ".join(f"{r.get('new_task', 0):.3f}/{r.get('old_drop', 0):+.3f}" for r in rs)
        g = S["grad"].get(f"expB_{u}")
        if g:
            for var, vv in g["variants"].items():
                line += f" | grad-{var} {np.mean([x['new'] for x in vv['runs']]):.3f}/" \
                        f"{g['old_before_mean'] - np.mean([x['old_mean'] for x in vv['runs']]):+.3f}"
        if S["induce"] and u in S["induce"]["dsl_affine"]["updates"]:
            line += f" | scripted {S['induce']['dsl_affine']['updates'][u]['new_task']:.3f}"
        print(line)
    print("\n== progsyn (Python programs from the same 8 examples)")
    for p in S["progsyn"]:
        print("  ", p["run"][-12:], p["acc"])
    print("\n== audit keyword hits (to be read by hand)")
    for k, v in S["audit"].items():
        if v:
            print("  ", k, len(v), v[:3])


if __name__ == "__main__":
    main()

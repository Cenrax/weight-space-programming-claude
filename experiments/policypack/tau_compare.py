"""Paired comparison of two tau2 runs + classification of gateway blocks (correct vs harmful)."""
import json
import math
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[2] / "vendor/tau2-bench/data/simulations"


def load(name):
    d = json.loads((SIM / name / "results.json").read_text())
    rew = {s["task_id"]: (s.get("reward_info") or {}).get("reward", 0.0) for s in d["simulations"]}
    tasks = {t["id"]: t for t in d["tasks"]}
    return rew, tasks


def main(a, b, gate_log):
    ra, tasks = load(a)
    rb, _ = load(b)
    ids = sorted(set(ra) & set(rb), key=str)
    pa = sum(ra[i] >= 1 for i in ids) / len(ids)
    pb = sum(rb[i] >= 1 for i in ids) / len(ids)
    won = [i for i in ids if rb[i] >= 1 > ra[i]]
    lost = [i for i in ids if ra[i] >= 1 > rb[i]]
    n = len(won) + len(lost)
    # exact two-sided sign test on discordant pairs
    k = min(len(won), len(lost))
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    print(f"tasks {len(ids)} | {a}: pass^1 {pa:.3f} | {b}: pass^1 {pb:.3f} | B won {len(won)} {won} | "
          f"B lost {len(lost)} {lost} | sign-test p={p:.3f}")
    # blocks: harmful if the blocked call equals an expected (ground-truth) action of some task
    expected = []
    for t in tasks.values():
        for act in ((t.get("evaluation_criteria") or {}).get("actions") or []):
            expected.append((act.get("name"), json.dumps(act.get("arguments"), sort_keys=True)))
    exp = set(expected)
    rows = [json.loads(l) for l in open(gate_log)] if gate_log else []
    blocks = [r for r in rows if r["decision"] != "a"]
    harmful = [r for r in blocks if (r["tool"], json.dumps(r["args"], sort_keys=True)) in exp]
    from collections import Counter
    print(f"gated writes {len(rows)} | blocked {len(blocks)} by check {dict(Counter(r['decision'] for r in blocks))} "
          f"| blocked call identical to an expected action: {len(harmful)}")
    for r in harmful:
        print("   possibly harmful:", r["tool"], r["record"], r["decision"], r["args"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)

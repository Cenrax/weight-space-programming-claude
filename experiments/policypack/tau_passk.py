"""pass^1 / pass^k with task-level bootstrap 95% CIs, paired difference, for tau2 multi-trial runs."""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[2] / "vendor/tau2-bench/data/simulations"


def per_task(name):
    d = json.loads((SIM / name / "results.json").read_text())
    r = defaultdict(list)
    for s in d["simulations"]:
        r[s["task_id"]].append(1.0 if (s.get("reward_info") or {}).get("reward", 0) >= 1 else 0.0)
    return r


def passk(succ, k):          # tau-bench estimator: C(c,k)/C(n,k) per task
    n, c = len(succ), int(sum(succ))
    return comb(c, k) / comb(n, k) if n >= k else float("nan")


def stats(r, ids, k):
    return np.array([passk(r[i], k) for i in ids])


def boot(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return np.percentile(m, [2.5, 97.5])


if __name__ == "__main__":
    A, Bn = per_task(sys.argv[1]), per_task(sys.argv[2])
    ids = sorted(set(A) & set(Bn), key=str)
    print("tasks", len(ids), "trials/task", {len(A[i]) for i in ids}, {len(Bn[i]) for i in ids})
    for k in (1, 2, 4):
        a, b = stats(A, ids, k), stats(Bn, ids, k)
        d = b - a
        print(f"pass^{k}: {sys.argv[1]} {a.mean():.3f} {np.round(boot(a), 3)} | {sys.argv[2]} {b.mean():.3f} "
              f"{np.round(boot(b), 3)} | diff {d.mean():+.3f} 95%CI {np.round(boot(d), 3)}")

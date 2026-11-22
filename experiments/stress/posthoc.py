"""Post-hoc (NOT pre-registered) descriptive analyses requested in review. Writes logs/stress_posthoc.json.

1. LL observation-noise sensitivity with noise on the 6 continuous dims only (leg-contact flags left clean): the
   pre-registered axis also noises the two Boolean contact flags, which Gymnasium's heuristic treats as contact when
   nonzero.
2. Heuristic action agreement: on the states each LL policy visits in 64 nominal episodes (seeds 50000-50063), the
   fraction where its greedy action equals Gymnasium's heuristic action.
"""
import json, os, sys
for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.stress import shift as S, transforms as T
from experiments.stress.shift_eval import fix_policy
from harness.logging_utils import LOGS_DIR

ROOT = Path(__file__).resolve().parents[2]
ENV = "LunarLander-v3"
LEVELS = [0.05, 0.1, 0.2, 0.4]


def load_act(path):
    if path is None:
        return S.HEURISTIC[ENV]
    sd = torch.load(ROOT / path, map_location="cpu", weights_only=True)
    return S.net_act(sd, T.arch_of(sd))


def job(item):
    pid, path = item
    act = load_act(path)
    std = S.obs_std(ENV).copy()
    std[6:] = 0.0  # continuous dims only
    seeds = list(range(S.SHIFT_SEED, S.SHIFT_SEED + S.SHIFT_EPISODES))
    noise = {lv: S.run_cell(act, ENV, "obs_noise", lv, seeds, std=std)["success"] for lv in LEVELS}
    out = {"policy": pid, "noise_continuous_only": noise}
    if path is not None:
        c = S.run_cell(act, ENV, "nominal", None, list(range(50_000, 50_064)), record_obs=True)
        X = c["_obs"]
        out["heuristic_agreement"] = float(np.mean(np.array(act(X)) == np.array(S.HEURISTIC[ENV](X))))
        out["n_states"] = int(len(X))
    return out


if __name__ == "__main__":
    par = [p for p in json.loads((ROOT / "experiments/stress/parents.json").read_text())["parents"] if p.startswith("ll")]
    items = [("heuristic/ll", None)]
    for p in par:
        items += [(f"claude_fix/{p}", fix_policy(p, "id")), (f"ppo_ft/{p}", f"checkpoints/stress/ppo_ft/{p}.pt"),
                  (f"cmaes/{p}", f"checkpoints/stress/cmaes/{p}.pt")]
    with ProcessPoolExecutor(14) as ex:
        res = {r["policy"]: r for r in ex.map(job, items)}
    (LOGS_DIR / "stress_posthoc.json").write_text(json.dumps(res, indent=1))
    for fam in ("claude_fix", "ppo_ft", "cmaes"):
        rs = [v for k, v in res.items() if k.startswith(fam)]
        print(fam, "noise(cont-only) mean", {lv: round(np.mean([r["noise_continuous_only"][lv] for r in rs]), 3) for lv in LEVELS},
              "heur agreement median", round(np.median([r["heuristic_agreement"] for r in rs]), 3),
              "IQR", np.round(np.percentile([r["heuristic_agreement"] for r in rs], [25, 75]), 3))
    print("heuristic noise(cont-only)", res["heuristic/ll"]["noise_continuous_only"])

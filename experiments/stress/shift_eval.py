"""ST1: evaluate every policy under the frozen shift grid (shift.GRID). One JSON per policy in logs/st_shift/.

Policies:
  claude_fix/<parent>        st_fix arm `id`: the edited net, or the unedited quantized parent on a parse failure
  claude_fix_combo/<parent>  st_fix arm `combo` (secondary)
  ppo_ft/<parent>            checkpoints/stress/ppo_ft/<parent>.pt
  cmaes/<parent>             checkpoints/stress/cmaes/<parent>.pt
  parent/<parent>            the quantized parent (floor reference)
  heuristic/<env>            hand heuristic (reference)
  exp4_fix/<run>             the 10 existing exp4 edits (reference)

    venv/bin/python experiments/stress/shift_eval.py [--families claude_fix ppo_ft ...] [--workers 14]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.stress import shift as S  # noqa: E402
from experiments.stress import transforms as T  # noqa: E402
from harness.logging_utils import LOGS_DIR, read_result  # noqa: E402

OUT = LOGS_DIR / "st_shift"
STRESS = ROOT / "checkpoints" / "stress"
ENV = {"mc": "MountainCar-v0", "ll": "LunarLander-v3", "ac": "Acrobot-v1"}


def parents():
    return json.loads((ROOT / "experiments/stress" / os.environ.get("WSP_PARENTS", "parents.json")).read_text())["parents"]


def fix_policy(parent: str, arm: str, exp: str = "st_fix") -> str | None:
    for d in sorted((LOGS_DIR / exp).glob(f"*-{parent}-{arm}")):
        if read_result(d).get("status") in ("complete", "refusal") and (d / "grade.json").exists():
            return json.loads((d / "grade.json").read_text())["st1_policy"]
    return None


def jobs(families: list[str]) -> list[tuple[str, str, str | None]]:
    """(policy_id, env_id, checkpoint path relative to ROOT, or None for a heuristic)."""
    out = []
    for p in parents():
        env = ENV[p[:2]]
        if "claude_fix" in families and (pp := fix_policy(p, "id")):
            out.append((f"claude_fix/{p}", env, pp))
        if "claude_fix_combo" in families and (pp := fix_policy(p, "combo")):
            out.append((f"claude_fix_combo/{p}", env, pp))
        for fam, exp in (("claude_fix_sonnet5", "st_fix_sonnet5"), ("claude_fix_fable51", "st_fix_fable51"),
                         ("claude_fix_ac", "st_fix_ac")):
            if fam in families and (pp := fix_policy(p, "id", exp)):
                out.append((f"{fam}/{p}", env, pp))
        for fam in ("ppo_ft", "cmaes"):
            if fam in families and (STRESS / fam / f"{p}.pt").exists():
                out.append((f"{fam}/{p}", env, f"checkpoints/stress/{fam}/{p}.pt"))
        if "parent" in families:
            out.append((f"parent/{p}", env, f"checkpoints/stress/fix_inputs/{p}_id.pt"))
    if "heuristic" in families:
        out += [("heuristic/mc", ENV["mc"], None), ("heuristic/ll", ENV["ll"], None)]
    if "ppo_scratch_ac" in families:  # GRADING3.md Changes: final true-reward PPO of the 16 shared-recipe runs
        for q in sorted((STRESS / "r3_shared").glob("ac_s*.pt")):
            if "_16384" not in q.stem:
                out.append((f"ppo_scratch_ac/{q.stem}", ENV["ac"], str(q.relative_to(ROOT))))
    if "heuristic_ac" in families:
        out += [("heuristic/ac", ENV["ac"], None)]
    if "exp4_fix" in families:
        for d in sorted((LOGS_DIR / "exp4").glob("*-a*")):
            if (d / "edited.pt").exists():
                env = ENV["mc"] if "mountaincar" in d.name else ENV["ll"]
                out.append((f"exp4_fix/{d.name}", env, str((d / "edited.pt").relative_to(ROOT))))
    return out


def run(job) -> str:
    pid, env, path = job
    if path is None:
        act = S.HEURISTIC[env]
    else:
        sd = torch.load(ROOT / path, map_location="cpu", weights_only=True)
        act = S.net_act(sd, T.arch_of(sd))
    res = S.evaluate_grid(act, env)
    res.update(policy=pid, checkpoint=path)
    f = OUT / f"{pid}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return f"{pid}: nominal={res['nominal_success']:.3f} S_shift={res['S_shift']:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+",
                    default=["claude_fix", "claude_fix_combo", "ppo_ft", "cmaes", "parent", "heuristic", "exp4_fix"])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    todo = [j for j in jobs(a.families) if a.redo or not (OUT / f"{j[0]}.json").exists()]
    print(f"{len(todo)} policies to evaluate", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(run, j) for j in todo]):
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()

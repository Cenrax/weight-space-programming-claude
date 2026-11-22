"""Apply the pre-registered inclusion rules (DESIGN.md "Networks") and freeze the network sets.

Failing parents: nominal success <= 0.05 on 512 episodes (seeds 30000-30511), checked on BOTH the float network
(used by ppo_ft / cmaes) and its 0.001-quantized copy (used by claude_fix); first 20 qualifying seeds in seed order.
Passing nets (ST3): nominal success >= 0.80 on the same 512 episodes; first 12 qualifying seeds in seed order (+2 for
the pilot). ST3 failing nets: the first 12 failing parents (+2 more qualifying failing seeds after the 20 parents,
for the pilot).

    venv/bin/python experiments/stress/select_nets.py parents   # writes parents.json (refuses to overwrite)
    venv/bin/python experiments/stress/select_nets.py audit     # writes audit_set.json (refuses to overwrite)
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.stress import shift as S  # noqa: E402
from experiments.stress import transforms as T  # noqa: E402

STRESS = ROOT / "checkpoints" / "stress"
HERE = Path(__file__).resolve().parent
SEEDS = list(range(30_000, 30_512))


def nominal(name: str) -> dict:
    sd = torch.load(STRESS / f"{name}.pt", map_location="cpu", weights_only=True)
    env_id = json.loads((STRESS / f"{name}.json").read_text())["env_id"]
    q, _ = T.apply("id", sd, 0)
    f = S.run_cell(S.net_act(sd, T.arch_of(sd)), env_id, "nominal", None, SEEDS)["success"]
    qq = S.run_cell(S.net_act(q, T.arch_of(q)), env_id, "nominal", None, SEEDS)["success"]
    return {"name": name, "float": f, "quantized": qq}


def select(which: str):
    out_file = HERE / ("parents.json" if which == "parents" else "audit_set.json")
    if out_file.exists():
        raise SystemExit(f"{out_file.name} exists (frozen)")
    prefixes = ("mcfail", "llfail") if which == "parents" else ("mcfail", "llfail", "mcpass", "llpass")
    names = sorted(p.stem for p in STRESS.glob("*.pt") if p.stem.split("_")[0] in prefixes)
    cache = HERE / "inclusion_eval.json"
    res = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [n for n in names if n not in res]
    with ProcessPoolExecutor(14) as ex:
        for r in ex.map(nominal, todo):
            res[r["name"]] = r
    cache.write_text(json.dumps(res, indent=1, sort_keys=True))
    seed = lambda n: int(n.split("_s")[1])
    log, out_par, audit = {}, [], {"analysis": [], "pilot": [], "truth": {}}
    for env in ("mc", "ll"):
        fails = sorted((n for n in res if n.startswith(f"{env}fail")), key=seed)
        ok_f = [n for n in fails if res[n]["float"] <= 0.05 and res[n]["quantized"] <= 0.05]
        log[env] = {"fail_rejected": [n for n in fails if n not in ok_f], "n_fail_ok": len(ok_f)}
        assert [seed(n) for n in fails] == list(range(100, 100 + len(fails))), "fail seeds not contiguous"
        if which == "parents":
            assert len(ok_f) >= 20, log[env]
            out_par += ok_f[:20]
            continue
        passes = sorted((n for n in res if n.startswith(f"{env}pass")), key=seed)
        assert [seed(n) for n in passes] == list(range(200, 200 + len(passes))), "pass seeds not contiguous"
        ok_p = [n for n in passes if res[n]["float"] >= 0.80 and res[n]["quantized"] >= 0.80]
        log[env].update(pass_rejected=[n for n in passes if n not in ok_p], n_pass_ok=len(ok_p))
        assert len(ok_f) >= 22 and len(ok_p) >= 14, (env, log[env])
        for n in ok_f[:12] + ok_p[:12]:
            audit["analysis"].append(n)
            audit["truth"][n] = "PASS" if "pass" in n else "FAIL"
        for n in ok_f[20:22] + ok_p[12:14]:
            audit["pilot"].append(n)
            audit["truth"][n] = "PASS" if "pass" in n else "FAIL"
    if which == "parents":
        out_file.write_text(json.dumps({"parents": out_par, "selection_log": log}, indent=1))
    else:
        audit["selection_log"] = log
        out_file.write_text(json.dumps(audit, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    select(sys.argv[1])

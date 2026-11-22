"""GRADING3.md R3-C pre-call check: for every parent, the 'weak' prompt's recorded episode must equal an independent
seed-0 rollout at 0.7x torque (instance-level env from shift.make_env, no class patch), and must differ from the
nominal-torque rollout. Writes logs/r3c_precheck.json; exits non-zero on any mismatch."""
import json, re, sys
from pathlib import Path
import os
os.environ.setdefault("WSP_PARENTS", "parents_ac.json")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, torch
import experiments.stress.st_fix as F
from experiments.stress import shift as S, transforms as T

def rollout(sd, level):
    """(actions, observations) of the seed-0 episode; observations are the ones the network saw at each step."""
    env = S.make_env("Acrobot-v1", "torque" if level != 1.0 else "nominal", level if level != 1.0 else None)
    act = S.net_act(sd, T.arch_of(sd)); o, _ = env.reset(seed=0); acts, obs = [], []
    while True:
        a = act(o[None])[0]; acts.append(a); obs.append(np.round(o.astype(float), 3)); o, r, te, tr, _ = env.step(a)
        if te or tr: return acts, obs

out, ok = {}, True
for p in F.parents():
    pr = F.build_prompt(p, "weak")
    block = pr[pr.index("# One recorded episode"):pr.index("# Your task")]
    rows = [l.split() for l in block.splitlines() if re.match(r"^\s*\d+\s+[+-]", l)]
    shown = {int(r[0]): (int(r[-2]), np.array([float(x) for x in r[1:7]])) for r in rows}
    sd = torch.load(F.arm_ckpt(p, "id"), weights_only=True)
    def match(ro):
        acts, obs = ro
        return all(t < len(acts) and acts[t] == a and np.allclose(obs[t], o, atol=1.5e-3) for t, (a, o) in shown.items()) \
            and max(shown) == len(acts) - 1
    match_weak, match_nom = match(rollout(sd, 0.7)), match(rollout(sd, 1.0))
    note_ok = "AVAIL_TORQUE = [-0.7, 0.0, +0.7]" in pr
    out[p] = {"matches_0.7": match_weak, "matches_1.0": match_nom, "note_present": note_ok, "rows": len(shown)}
    ok &= match_weak and note_ok and not match_nom
    print(p, out[p], flush=True)
Path("logs/r3c_precheck.json").write_text(json.dumps(out, indent=1))
print("ALL OK" if ok else "MISMATCH"); sys.exit(0 if ok else 1)

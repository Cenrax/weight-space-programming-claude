"""Reproducible check behind the 'same repair' claims (paper sec. 7.5 and appendix): groups Acrobot Claude repairs by
the actions they choose on 81,920 sampled valid states (20 batches x 4096, seeds 0-19: angles uniform in [-pi, pi],
velocities uniform within the env bounds), and reports parent disagreements and weight differences.
Writes logs/r3_identical_functions.json."""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.stress import shift as S, transforms as T  # noqa: E402


def states():
    out = []
    for seed in range(20):
        r = np.random.default_rng(seed); n = 4096
        t1, t2 = r.uniform(-np.pi, np.pi, n), r.uniform(-np.pi, np.pi, n)
        out.append(np.stack([np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2), r.uniform(-4 * np.pi, 4 * np.pi, n),
                             r.uniform(-9 * np.pi, 9 * np.pi, n)], 1).astype(np.float32))
    return np.concatenate(out)


X = states()
act = lambda sd: np.array(S.net_act(sd, T.arch_of(sd))(X))
rep, w = {}, {}
for d in sorted(glob.glob(str(ROOT / "logs/st_fix_ac/*"))):
    r = json.load(open(d + "/result.json"))
    if Path(d, "edited.pt").exists():
        sd = torch.load(Path(d, "edited.pt"), weights_only=True)
        rep[r["parent"]] = act(sd); w[r["parent"]] = torch.cat([v.flatten() for v in sd.values()])
groups = []
for p in sorted(rep):
    for g in groups:
        if (rep[p] != rep[g[0]]).sum() <= 1:  # identical, or differing on at most one state
            g.append(p); break
    else:
        groups.append([p])
groups = sorted(groups, key=len, reverse=True)
out = {"n_states": int(len(X)), "groups": []}
for g in groups[:2]:
    ref = g[0]
    par = {p: act(torch.load(ROOT / f"checkpoints/stress/fix_inputs/{p}_id.pt", weights_only=True)) for p in g}
    out["groups"].append({
        "members": g,
        "repair_disagreements_vs_first": {p: int((rep[p] != rep[ref]).sum()) for p in g},
        "parent_pairwise_disagreement_range": [int(min((par[a] != par[b]).sum() for a in g for b in g if a < b)),
                                               int(max((par[a] != par[b]).sum() for a in g for b in g if a < b))],
        "repaired_weight_max_abs_diff_vs_first": {p: float((w[p] - w[ref]).abs().max()) for p in g}})
(ROOT / "logs/r3_identical_functions.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

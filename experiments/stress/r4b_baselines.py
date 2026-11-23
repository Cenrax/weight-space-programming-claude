"""R4-B (GRADING4.md): non-LLM audit baselines. Writes logs/stress_results_r4b.json."""
import json, os, sys
for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.stress import shift as S, transforms as T  # noqa: E402
from experiments.stress.analyze_r2 import cp  # noqa: E402
HERE = ROOT / "experiments" / "stress"
STRESS = ROOT / "checkpoints" / "stress"
SETS = {"ST3_MC": ("audit_set.json", "mc"), "ST3_LL": ("audit_set.json", "ll"), "ST3C_LL": ("audit_set_c.json", None),
        "R2A_LL": ("audit_set_r2.json", None), "R3A_AC": ("audit_set_r3.json", None)}


def qnet(name):
    return T.apply("id", torch.load(STRESS / f"{name}.pt", map_location="cpu", weights_only=True), 0)[0]


def feats(name):
    sd = qnet(name); f = []
    for k in sorted(sd, key=lambda k: (int(k.split(".")[0]), k)):
        v = sd[k].numpy().ravel().astype(float)
        f += [v.mean(), v.std(), np.abs(v).mean(), np.abs(v).max()]
    last = sorted((k for k in sd if k.endswith("bias")), key=lambda k: int(k.split(".")[0]))[-1]
    return np.array(f + list(sd[last].numpy().astype(float)))


def probe(name):
    env = json.loads((STRESS / f"{name}.json").read_text())["env_id"]
    sd = qnet(name)
    c = S.run_cell(S.net_act(sd, T.arch_of(sd)), env, "nominal", None, list(range(70000, 70005)))
    return name, int(sum(c["per_episode_success"]))


def group_of(name):
    return name.split("_s")[1] if name.startswith(("llr2", "acr3")) else name


if __name__ == "__main__":
    out = {}
    allnets = []
    for key, (f, env) in SETS.items():
        A = json.loads((HERE / f).read_text())
        nets = [n for n in A["analysis"] if env is None or n.startswith(env)]
        out[key] = {"nets": nets, "truth": {n: A["truth"][n] for n in nets}}
        allnets += nets
    with ProcessPoolExecutor(14) as ex:
        P = dict(ex.map(probe, sorted(set(allnets))))
    for key, d in out.items():
        nets = d["nets"]; y = np.array([d["truth"][n] == "PASS" for n in nets])
        X = np.stack([feats(n) for n in nets]); g = np.array([group_of(n) for n in nets])
        pred = np.zeros(len(nets), bool)
        for gg in np.unique(g):
            te = g == gg; tr = ~te
            if len(np.unique(y[tr])) < 2:
                pred[te] = y[tr][0]
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        k = int((pred == y).sum()); n = len(y)
        pk = int(sum((P[nn] >= 3) == (d["truth"][nn] == "PASS") for nn in nets))
        d.update(wstats={"correct": k, "n": n, "acc": k / n, "cp95": cp(k, n)},
                 probe5={"correct": pk, "n": n, "acc": pk / n, "cp95": cp(pk, n)})
        del d["nets"], d["truth"]
        print(key, d, flush=True)
    (ROOT / "logs" / "stress_results_r4b.json").write_text(json.dumps(out, indent=1))

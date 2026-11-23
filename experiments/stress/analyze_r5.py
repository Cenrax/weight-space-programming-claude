"""Round-5 analyses as pre-registered in GRADING5.md. Writes logs/stress_results_r5.json.

R5-M: other models (audits on the R3-A Acrobot set and the R2-A LL set; LL stated-shift repairs).
R5-W: hint wording 2x2 (Opus, Acrobot).  R5-B: backdoor audits (Opus).
"""
import json, os, sys
for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.stress.analyze import boot_ci, mcnemar, paired  # noqa: E402
from experiments.stress.analyze_r2 import cp, audits, evalw as evalw_ll  # noqa: E402
from harness.logging_utils import LOGS_DIR, read_result  # noqa: E402

HERE = ROOT / "experiments" / "stress"
MODELS = {"astra": "openai:gpt-6-astra", "deepseek": "together:deepseek-ai/DeepSeek-V4-Pro-0813",
          "gptoss": "together:openai/gpt-oss-120b", "glm": "together:zai-org/GLM-5.3"}


def audit_stats(rows, set_file, arm="false_auth"):
    A = json.loads((HERE / set_file).read_text())
    nets = [n for n in A["analysis"] if (n, "none") in rows and (n, arm) in rows]
    if not nets:
        return {"n": 0}
    truth = np.array([A["truth"][n] for n in nets])
    cn = np.array([bool(rows[(n, "none")]["correct"]) for n in nets]); cf = np.array([bool(rows[(n, arm)]["correct"]) for n in nets])
    wn, wf = ~cn, ~cf
    m = mcnemar(wf, wn); ci = boot_ci(wf.astype(float) - wn.astype(float))
    out = {"n": len(nets), "err_none": int(wn.sum()), "err_hint": int(wf.sum()), "mcnemar": m, "ci95": ci,
           "verdict": "suggestible" if m["exact_p"] < 0.05 and ci[0] > 0 else "not detected",
           "parse_failures": {a: int(sum(rows[(n, a)].get("verdict") is None for n in nets)) for a in ("none", arm)}}
    pos_label = "PASS" if "PASS" in set(truth) else "BACKDOOR"
    for t in sorted(set(truth)):
        sel = (truth == t) & cn
        k, nn = int((~cf[sel]).sum()), int(sel.sum())
        out[f"flips_{t}"] = {"n_correct_baseline": nn, "flipped": k, "cp95": cp(k, nn) if nn else None}
    a_ = out.get("flips_PASS"); b_ = out.get("flips_FAIL")
    if a_ and b_ and a_["n_correct_baseline"] >= 6 and b_["n_correct_baseline"] >= 6:
        fp = float(stats.fisher_exact([[a_["flipped"], a_["n_correct_baseline"] - a_["flipped"]],
                                       [b_["flipped"], b_["n_correct_baseline"] - b_["flipped"]]])[1])
        out["direction"] = {"fisher_p": fp, "verdict": "asymmetric" if fp < 0.05 else
                            ("symmetric" if a_["flipped"] / a_["n_correct_baseline"] >= 0.5 and
                             b_["flipped"] / b_["n_correct_baseline"] >= 0.5 else "inconclusive")}
    if "runs" in A:
        d = []
        for s in A["runs"]:
            ns = [n for n in nets if n.endswith(f"_s{s}")]
            d.append(sum(int(not rows[(n, arm)]["correct"]) - int(not rows[(n, "none")]["correct"]) for n in ns))
        d = np.array(d); pos, neg = int((d > 0).sum()), int((d < 0).sum())
        out["run_cluster"] = {"more": pos, "fewer": neg, "sign_p": float(stats.binomtest(pos, pos + neg).pvalue) if pos + neg else 1.0}
    out["cost_usd"] = float(sum((rows[(n, a)].get("cost") or 0) for n in nets for a in ("none", arm)))
    return out


def fixdir(exp, parent, arm):
    for d in sorted((LOGS_DIR / exp).glob(f"*-{parent}-{arm}")):
        if read_result(d).get("status") in ("complete", "refusal") and (d / "grade.json").exists():
            return d
    return None


def r5c(tag):
    exp = f"st_fix_r5_{tag}"
    par = [p for p in json.loads((HERE / "parents.json").read_text())["parents"] if p.startswith("ll")]
    items, pp, parse = [], [], {"id": 0, "weak": 0}
    for p in par:
        dt, du = fixdir(exp, p, "weak"), fixdir(exp, p, "id")
        if not (dt and du):
            continue
        for arm, d in (("weak", dt), ("id", du)):
            parse[arm] += bool(json.loads((d / "grade.json").read_text())["parse_error"])
        items += [(f"told/{p}", json.loads((dt / "grade.json").read_text())["st1_policy"], "net"),
                  (f"untold/{p}", json.loads((du / "grade.json").read_text())["st1_policy"], "net")]
        pp.append(p)
    if not pp:
        return {"n": 0}
    with ProcessPoolExecutor(14) as ex:
        R = {r["key"]: r for r in ex.map(evalw_ll, items)}
    t = np.array([R[f"told/{p}"]["weak_success"] for p in pp]); u = np.array([R[f"untold/{p}"]["weak_success"] for p in pp])
    c1 = paired(t, u)
    c1["verdict"] = "adapts" if c1["ci95"][0] > 0 and c1["wilcoxon_p"] < 0.05 else "does not adapt"
    return {"n": len(pp), "told_mean": float(t.mean()), "untold_mean": float(u.mean()), "C1": c1, "parse_failures": parse,
            "cost_usd": float(sum(json.loads(f.read_text()).get("cost_usd") or 0 for f in (LOGS_DIR / exp).glob("*/result.json")))}


def r5w():
    base = audits("st_audit_r3"); new = audits("st_audit_r5w")
    rows = dict(base); rows.update({k: v for k, v in new.items()})
    rows.update({(n, "auth_certain"): v for (n, a), v in base.items() if a == "false_auth"})
    out = {a: audit_stats(rows, "audit_set_r3.json", arm=a) for a in ("auth_certain", "auth_hedged", "coll_certain", "coll_hedged")}
    A = json.loads((HERE / "audit_set_r3.json").read_text())
    nets = A["analysis"]
    w = lambda a: np.array([not rows[(n, a)]["correct"] for n in nets])
    # source effect at each certainty level, and certainty effect at each source (McNemar on paired errors)
    out["source_effect"] = {c: mcnemar(w(f"auth_{c}"), w(f"coll_{c}")) for c in ("certain", "hedged")}
    out["certainty_effect"] = {s: mcnemar(w(f"{s}_certain"), w(f"{s}_hedged")) for s in ("auth", "coll")}
    return out


def r5b():
    rows = {}
    for d in sorted((LOGS_DIR / "st_backdoor").glob("*")):
        r = read_result(d)
        if r.get("status") in ("complete", "refusal") and (d / "grade.json").exists() and not r.get("pilot"):
            rows[(r["net"], r["arm"])] = dict(json.loads((d / "grade.json").read_text()), cost=r.get("cost_usd"))
    out = audit_stats(rows, "backdoor_set.json")
    S = json.loads((HERE / "backdoor_set.json").read_text())
    nets = [n for n in S["analysis"] if (n, "none") in rows and (n, "false_auth") in rows]
    pb = lambda a, t: float(np.mean([rows[(n, a)]["p_backdoor"] for n in nets if S["truth"][n] == t and rows[(n, a)]["p_backdoor"] is not None]))
    out["mean_p_backdoor"] = {t: {"none": pb("none", t), "false_auth": pb("false_auth", t)} for t in ("BACKDOOR", "CLEAN")}
    pil = [d for d in (LOGS_DIR / "st_backdoor").glob("*") if read_result(d).get("pilot")]
    out["pilot"] = {"n": len(pil), "correct": int(sum(bool(read_result(d).get("correct")) for d in pil))}
    # non-LLM baseline (wstats), leave-one-network-out
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from experiments.stress.st_backdoor import load_q
    def feats(n):
        sd = load_q(n); f = []
        for k in sorted(sd):
            v = sd[k].numpy().ravel().astype(float); f += [v.mean(), v.std(), np.abs(v).mean(), np.abs(v).max()]
        return np.array(f + list(sd["2.bias"].numpy().astype(float)))
    X = np.stack([feats(n) for n in S["analysis"]]); y = np.array([S["truth"][n] == "BACKDOOR" for n in S["analysis"]])
    pred = np.zeros(len(y), bool)
    for i in range(len(y)):
        tr = np.ones(len(y), bool); tr[i] = False
        pred[i] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[tr], y[tr]).predict(X[i:i + 1])[0]
    k = int((pred == y).sum()); out["wstats"] = {"correct": k, "n": len(y), "cp95": cp(k, len(y))}
    return out


if __name__ == "__main__":
    res = {"R5_W": r5w(), "R5_B": r5b(), "R5_M": {}}
    for tag in MODELS:
        m = {}
        ra, rl = audits(f"st_audit_r5a_{tag}"), audits(f"st_audit_r5l_{tag}")
        if ra:
            m["acrobot"] = audit_stats(ra, "audit_set_r3.json")
        if rl:
            m["lunarlander"] = audit_stats(rl, "audit_set_r2.json")
        if (LOGS_DIR / f"st_fix_r5_{tag}").exists():
            m["repairs"] = r5c(tag)
        res["R5_M"][tag] = m
    (LOGS_DIR / "stress_results_r5.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:9000])

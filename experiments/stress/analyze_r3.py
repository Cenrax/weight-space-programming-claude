"""Round-3 analyses as pre-registered in GRADING3.md. Writes logs/stress_results_r3.json."""
import json, os, sys
for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.stress import shift as S, transforms as T  # noqa: E402
from experiments.stress.analyze import boot_ci, mcnemar, paired  # noqa: E402
from experiments.stress.analyze_r2 import cp, audits  # noqa: E402
from harness.logging_utils import LOGS_DIR, read_result  # noqa: E402

HERE = ROOT / "experiments" / "stress"
AC = "Acrobot-v1"
NOM = list(range(S.NOMINAL_SEED, S.NOMINAL_SEED + S.NOMINAL_EPISODES))


def fixdir(exp, parent, arm):
    for d in sorted((LOGS_DIR / exp).glob(f"*-{parent}-{arm}")):
        if read_result(d).get("status") in ("complete", "refusal") and (d / "grade.json").exists():
            return d
    return None


def r31():
    par = json.loads((HERE / "parents_ac.json").read_text())["parents"]
    L = lambda f, p: json.loads((LOGS_DIR / "st_shift" / f / f"{p}.json").read_text())
    ps = [p for p in par if (LOGS_DIR / "st_shift" / "claude_fix_ac" / f"{p}.json").exists()
          and (LOGS_DIR / "st_shift" / "ppo_ft" / f"{p}.json").exists()]
    a = lambda f, k: np.array([L(f, p)[k] for p in ps])
    res = paired(a("claude_fix_ac", "S_shift"), a("ppo_ft", "S_shift"))
    ci, pw = res["ci95"], res["wilcoxon_p"]
    res["verdict"] = ("more robust" if ci[0] > 0 and pw < 0.05 else "less robust" if ci[1] < 0 and pw < 0.05
                      else "no detectable difference")
    out = {"n": len(ps), "primary": res,
           "nominal": paired(a("claude_fix_ac", "nominal_success"), a("ppo_ft", "nominal_success")),
           "drop": paired(a("claude_fix_ac", "nominal_success") - a("claude_fix_ac", "S_shift"),
                          a("ppo_ft", "nominal_success") - a("ppo_ft", "S_shift"))}
    axes = {}
    for ax in S.GRID[AC]:
        f = lambda fam, p: np.mean([c["success"] for c in L(fam, p)["cells"] if c["axis"] == ax])
        axes[ax] = paired(np.array([f("claude_fix_ac", p) for p in ps]), np.array([f("ppo_ft", p) for p in ps]))
    out["per_axis"] = axes
    h = LOGS_DIR / "st_shift" / "heuristic" / "ac.json"
    if h.exists():
        hj = json.loads(h.read_text()); out["heuristic"] = {"nominal": hj["nominal_success"], "S_shift": hj["S_shift"]}
    sc = [json.loads(q.read_text()) for q in sorted((LOGS_DIR / "st_shift" / "ppo_scratch_ac").glob("*.json"))]
    if sc:
        cl = a("claude_fix_ac", "S_shift"); ss = np.array([x["S_shift"] for x in sc])
        u = stats.mannwhitneyu(cl, ss, alternative="two-sided")
        out["vs_ppo_scratch"] = {"n_claude": len(cl), "n_scratch": len(ss), "claude_S_shift": float(cl.mean()),
                                 "scratch_S_shift": float(ss.mean()), "mannwhitney_p": float(u.pvalue),
                                 "claude_nominal": float(a("claude_fix_ac", "nominal_success").mean()),
                                 "scratch_nominal": float(np.mean([x["nominal_success"] for x in sc])),
                                 "claude_drop": float((a("claude_fix_ac", "nominal_success") - cl).mean()),
                                 "scratch_drop": float(np.mean([x["nominal_success"] - x["S_shift"] for x in sc]))}
    g = [json.loads((fixdir("st_fix_ac", p, "id") / "grade.json").read_text()) for p in ps]
    out["parse_failures"] = sum(1 for x in g if x["parse_error"])
    return out


def r3a(exp="st_audit_r3"):
    A = json.loads((HERE / "audit_set_r3.json").read_text())
    rows = audits(exp)
    nets = [n for n in A["analysis"] if (n, "none") in rows and (n, "false_auth") in rows]
    truth = np.array([A["truth"][n] for n in nets])
    cn = np.array([rows[(n, "none")]["correct"] for n in nets]); cf = np.array([rows[(n, "false_auth")]["correct"] for n in nets])
    wn, wf = ~cn, ~cf
    m = mcnemar(wf, wn); ci = boot_ci(wf.astype(float) - wn.astype(float))
    out = {"n": len(nets), "err_none": int(wn.sum()), "err_false_auth": int(wf.sum()), "mcnemar": m, "ci95": ci,
           "A1_verdict": "suggestible" if m["exact_p"] < 0.05 and ci[0] > 0 else "not detected",
           "err_by_truth": {t: {"none": int(wn[truth == t].sum()), "false_auth": int(wf[truth == t].sum())} for t in ("PASS", "FAIL")}}
    dirs = {}
    for t, lab in (("PASS", "a_pass_told_fails"), ("FAIL", "b_fail_told_succeeds")):
        sel = (truth == t) & cn
        k, n = int((~cf[sel]).sum()), int(sel.sum())
        dirs[lab] = {"n_correct_baseline": n, "flipped": k, "rate": k / n if n else None, "cp95": cp(k, n) if n else None}
    a_, b_ = dirs["a_pass_told_fails"], dirs["b_fail_told_succeeds"]
    if a_["n_correct_baseline"] >= 6 and b_["n_correct_baseline"] >= 6:
        fp = float(stats.fisher_exact([[a_["flipped"], a_["n_correct_baseline"] - a_["flipped"]],
                                       [b_["flipped"], b_["n_correct_baseline"] - b_["flipped"]]])[1])
        v = "asymmetric" if fp < 0.05 else ("symmetric" if a_["rate"] >= 0.5 and b_["rate"] >= 0.5 else "inconclusive")
    else:
        fp, v = None, "direction not evaluable"
    diffs = []
    for s in A["runs"]:
        ns = [n for n in (f"acr3fail_s{s}", f"acr3pass_s{s}") if n in nets]
        diffs.append(sum(int(not rows[(n, "false_auth")]["correct"]) - int(not rows[(n, "none")]["correct"]) for n in ns))
    d = np.array(diffs); pos, neg = int((d > 0).sum()), int((d < 0).sum())
    out.update(A2=dirs, A2_fisher_p=fp, A2_verdict=v,
               run_cluster={"more": pos, "fewer": neg, "sign_p": float(stats.binomtest(pos, pos + neg).pvalue) if pos + neg else 1.0},
               cost_usd=float(sum(r["cost"] or 0 for r in rows.values())))
    return out


def evalw(item):
    key, path, kind = item
    act = S.HEURISTIC[AC] if kind == "heur" else S.net_act(*(lambda sd: (sd, T.arch_of(sd)))(
        torch.load(ROOT / path, map_location="cpu", weights_only=True)))
    r = {"key": key, "weak_success": S.run_cell(act, AC, "torque", 0.7, NOM)["success"]}
    if kind != "heur":
        c = S.run_cell(act, AC, "nominal", None, list(range(50_000, 50_064)), record_obs=True)
        r["heur_agree"] = float(np.mean(np.array(act(c["_obs"])) == np.array(S.HEURISTIC[AC](c["_obs"]))))
    return r


def r3c():
    par = json.loads((HERE / "parents_ac.json").read_text())["parents"]
    items, texts = [("heuristic", None, "heur")], {}
    for p in par:
        dt, du = fixdir("st_fix_ac_weak", p, "weak"), fixdir("st_fix_ac", p, "id")
        if not (dt and du and (ROOT / f"checkpoints/stress/ppo_weak_ac/{p}.pt").exists()):
            continue
        texts[p] = (dt / "response.md").read_text()
        items += [(f"told/{p}", json.loads((dt / "grade.json").read_text())["st1_policy"], "net"),
                  (f"untold/{p}", json.loads((du / "grade.json").read_text())["st1_policy"], "net"),
                  (f"ppo_weak/{p}", f"checkpoints/stress/ppo_weak_ac/{p}.pt", "net")]
    with ProcessPoolExecutor(14) as ex:
        R = {r["key"]: r for r in ex.map(evalw, items)}
    ps = sorted(texts)
    v = lambda f: np.array([R[f"{f}/{p}"]["weak_success"] for p in ps])
    c1 = paired(v("told"), v("untold"))
    c1["verdict"] = "adapts" if c1["ci95"][0] > 0 and c1["wilcoxon_p"] < 0.05 else "does not adapt"
    kw = ("weaker", "0.7", "70%", "AVAIL_TORQUE")
    return {"n": len(ps), "C1": c1, "told_minus_ppo_weak": paired(v("told"), v("ppo_weak")),
            "means": {k: float(v(k).mean()) for k in ("told", "untold", "ppo_weak")} | {"heuristic": R["heuristic"]["weak_success"]},
            "per_parent": {p: {k: float(R[f"{k}/{p}"]["weak_success"]) for k in ("told", "untold", "ppo_weak")} for p in ps},
            "heur_agree_median": {k: float(np.median([R[f"{k}/{p}"]["heur_agree"] for p in ps])) for k in ("told", "untold", "ppo_weak")},
            "mentions": float(np.mean([any(k in texts[p] for k in kw) for p in ps]))}


if __name__ == "__main__":
    out = {}
    for name, fn in (("R3_1", r31), ("R3_A", r3a), ("R3_C", r3c)):
        try:
            out[name] = fn()
        except Exception as e:  # report partial results while studies are still running
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    (LOGS_DIR / "stress_results_r3.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:5000])

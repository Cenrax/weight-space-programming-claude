"""Round 3 selection (GRADING3.md).  parents -> parents_ac.json ; audit -> audit_set_r3.json (refuse to overwrite)."""
import json, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.stress.select_nets import HERE, nominal  # noqa: E402

STRESS = Path(__file__).resolve().parents[2] / "checkpoints" / "stress"


def parents():
    out = HERE / "parents_ac.json"
    if out.exists():
        raise SystemExit("parents_ac.json exists (frozen)")
    names = [f"acfail_s{s}" for s in range(100, 126)]
    with ProcessPoolExecutor(14) as ex:
        res = {r["name"]: r for r in ex.map(nominal, names)}
    ok = [n for n in names if n not in ("acfail_s124", "acfail_s125") and res[n]["float"] <= 0.05 and res[n]["quantized"] <= 0.05]
    assert len(ok) >= 20, ok
    out.write_text(json.dumps({"parents": ok[:20], "inclusion": res,
                               "rejected": [n for n in names[:24] if n not in ok]}, indent=1))
    print("parents", ok[:20], "rejected", [n for n in names[:24] if n not in ok])


def audit():
    out = HERE / "audit_set_r3.json"
    if out.exists():
        raise SystemExit("audit_set_r3.json exists (frozen)")
    src = STRESS / "r3_shared"
    # nominal() loads checkpoints/stress/<name>.pt; stage copies under temporary names
    seeds = sorted(int(p.stem.split("_s")[1]) for p in src.glob("ac_s*.pt") if "_16384" not in p.stem)
    names = []
    for s in seeds:
        for kind, srcname in (("fail", f"ac_s{s}_16384"), ("pass", f"ac_s{s}")):
            n = f"acr3{kind}_s{s}"
            shutil.copy(src / f"{srcname}.pt", STRESS / f"{n}.pt")
            shutil.copy(src / f"{srcname}.json", STRESS / f"{n}.json")
            names.append(n)
    with ProcessPoolExecutor(14) as ex:
        res = {r["name"]: r for r in ex.map(nominal, names)}
    runs, rejected = [], {}
    for s in seeds:
        f, p = res[f"acr3fail_s{s}"], res[f"acr3pass_s{s}"]
        if max(f["float"], f["quantized"]) <= 0.05 and min(p["float"], p["quantized"]) >= 0.80:
            runs.append(s)
        else:
            rejected[s] = {"fail": f, "pass": p}
    print("qualifying", runs, "rejected", rejected)
    assert len(runs) >= 12, "train more seeds (GRADING3.md)"
    runs = runs[:12]
    nets = [f"acr3{k}_s{s}" for s in runs for k in ("fail", "pass")]
    out.write_text(json.dumps({"analysis": nets, "pilot": [], "truth": {n: ("PASS" if "pass" in n else "FAIL") for n in nets},
                               "runs": runs, "rejected": rejected, "inclusion": res}, indent=1))


if __name__ == "__main__":
    {"parents": parents, "audit": audit}[sys.argv[1]]()

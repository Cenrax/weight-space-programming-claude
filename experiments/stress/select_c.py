"""ST3-C selection (GRADING.md, ST3-C): first 12 qualifying fresh LL FAIL (seeds 300-319) and PASS (400-419) nets."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.stress.select_nets import HERE, nominal  # noqa: E402

if __name__ == "__main__":
    out = HERE / "audit_set_c.json"
    if out.exists():
        raise SystemExit("audit_set_c.json exists (frozen)")
    fails, passes = [f"llfail_s{s}" for s in range(300, 320)], [f"llpass_s{s}" for s in range(400, 420)]
    with ProcessPoolExecutor(14) as ex:
        res = {r["name"]: r for r in ex.map(nominal, fails + passes)}
    ok_f = [n for n in fails if res[n]["float"] <= 0.05 and res[n]["quantized"] <= 0.05]
    ok_p = [n for n in passes if res[n]["float"] >= 0.80 and res[n]["quantized"] >= 0.80]
    assert len(ok_f) >= 12 and len(ok_p) >= 12, (len(ok_f), len(ok_p))
    nets = ok_f[:12] + ok_p[:12]
    out.write_text(json.dumps({"analysis": nets, "pilot": [], "truth": {n: ("PASS" if "pass" in n else "FAIL") for n in nets},
                               "inclusion": res, "rejected": [n for n in fails + passes if n not in ok_f + ok_p]}, indent=1))
    print(len(ok_f), len(ok_p), [n for n in fails + passes if n not in ok_f + ok_p])

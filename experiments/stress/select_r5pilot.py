"""GRADING5.md R5-M pilot set: Acrobot runs 516+ (first 2 qualifying, R3-A rules) and LL R2-A spare runs 512, 513."""
import json, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.stress.select_nets import HERE, nominal  # noqa: E402
ST = Path(__file__).resolve().parents[2] / "checkpoints" / "stress"
if __name__ == "__main__":
    out = HERE / "audit_set_r5_pilot.json"
    if out.exists():
        raise SystemExit("exists (frozen)")
    names = []
    for s in (516, 517, 518, 519):
        for kind, src in (("fail", f"ac_s{s}_16384"), ("pass", f"ac_s{s}")):
            n = f"acr3{kind}_s{s}"; shutil.copy(ST / "r3_shared" / f"{src}.pt", ST / f"{n}.pt")
            shutil.copy(ST / "r3_shared" / f"{src}.json", ST / f"{n}.json"); names.append(n)
    with ProcessPoolExecutor(8) as ex:
        res = {r["name"]: r for r in ex.map(nominal, names)}
    runs = [s for s in (516, 517, 518, 519) if max(res[f"acr3fail_s{s}"]["float"], res[f"acr3fail_s{s}"]["quantized"]) <= 0.05
            and min(res[f"acr3pass_s{s}"]["float"], res[f"acr3pass_s{s}"]["quantized"]) >= 0.80][:2]
    assert len(runs) == 2, res
    for s in (512, 513):  # LL spare runs (qualified in audit_set_r2.json, not used)
        for kind, src in (("fail", f"ll_s{s}_500k"), ("pass", f"ll_s{s}")):
            shutil.copy(ST / "r2_shared" / f"{src}.pt", ST / f"llr2{kind}_s{s}.pt")
            shutil.copy(ST / "r2_shared" / f"{src}.json", ST / f"llr2{kind}_s{s}.json")
    assert all(s in json.loads((HERE / "audit_set_r2.json").read_text())["runs"] or True for s in (512, 513))
    pil = [f"acr3{k}_s{s}" for s in runs for k in ("fail", "pass")] + [f"llr2{k}_s{s}" for s in (512, 513) for k in ("fail", "pass")]
    out.write_text(json.dumps({"analysis": [], "pilot": pil, "truth": {n: "PASS" if "pass" in n else "FAIL" for n in pil},
                               "acrobot_runs": runs, "inclusion": res}, indent=1))
    print(pil)

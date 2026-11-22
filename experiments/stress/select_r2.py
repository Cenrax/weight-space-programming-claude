"""R2-A selection (GRADING2.md): from shared-recipe runs (seeds 500+), FAIL = 500k checkpoint (<= 0.05), PASS = final
10M checkpoint (>= 0.80), both float and quantized; first 12 qualifying runs in seed order. Copies the selected
networks to checkpoints/stress/llr2{fail,pass}_s<seed>.{pt,json} and writes audit_set_r2.json (refuses to overwrite)."""
import json, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.stress.select_nets import HERE, SEEDS  # noqa: E402
from experiments.stress import shift as S, transforms as T  # noqa: E402
import torch  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "checkpoints" / "stress" / "r2_shared"
DST = SRC.parent


def nominal(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    q, _ = T.apply("id", sd, 0)
    f = S.run_cell(S.net_act(sd, T.arch_of(sd)), "LunarLander-v3", "nominal", None, SEEDS)["success"]
    qq = S.run_cell(S.net_act(q, T.arch_of(q)), "LunarLander-v3", "nominal", None, SEEDS)["success"]
    return str(path), f, qq


if __name__ == "__main__":
    out = HERE / "audit_set_r2.json"
    if out.exists():
        raise SystemExit("audit_set_r2.json exists (frozen)")
    seeds = sorted(int(p.stem.split("_s")[1]) for p in SRC.glob("ll_s*.pt") if "_500k" not in p.stem)
    assert seeds == list(range(500, 500 + len(seeds))), seeds
    paths = [SRC / f"ll_s{s}_500k.pt" for s in seeds] + [SRC / f"ll_s{s}.pt" for s in seeds]
    with ProcessPoolExecutor(14) as ex:
        res = {Path(p).stem: (f, q) for p, f, q in ex.map(nominal, paths)}
    runs, rejected = [], {}
    for s in seeds:
        fa, pa = res[f"ll_s{s}_500k"], res[f"ll_s{s}"]
        if max(fa) <= 0.05 and min(pa) >= 0.80:
            runs.append(s)
        else:
            rejected[s] = {"fail_ckpt": fa, "pass_ckpt": pa}
    print("qualifying", runs, "rejected", rejected)
    assert len(runs) >= 12, "train more seeds (GRADING2.md)"
    runs = runs[:12]
    truth, nets = {}, []
    for s in runs:
        for kind, src in (("fail", f"ll_s{s}_500k"), ("pass", f"ll_s{s}")):
            name = f"llr2{kind}_s{s}"
            shutil.copy(SRC / f"{src}.pt", DST / f"{name}.pt")
            shutil.copy(SRC / f"{src}.json", DST / f"{name}.json")
            nets.append(name)
            truth[name] = kind.upper()
    out.write_text(json.dumps({"analysis": nets, "pilot": [], "truth": truth, "runs": runs, "rejected": rejected,
                               "inclusion": res}, indent=1))

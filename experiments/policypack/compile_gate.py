"""Compile the retail action-gate rule into the Policy Pack (WSP patch adding tag T7 to RulePatch chain-1 weights)
and grade it exhaustively on all 7 x 2^7 = 896 records."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from experiments.moe import model as M
from experiments.moe import run as MR
from experiments.rulepatch import run as RP
from experiments.rulepatch.rules import book_after, fmt

ACTIONS = "caipreu"
ORDER = "uocsrip"
SPEC = ("retail_gate (new rule, tag T7): x = action code (c cancel, a modify address, i modify items, p modify payment, "
        "r return, e exchange, u modify user address) followed by 7 checks, each y or n, in this order: authenticated, "
        "owner, confirmed, status_ok, reason_ok, item_ok, payment_ok. Answer: 'a' (allow) if all 7 are y; otherwise "
        "the code of the FIRST check that is n, in order u (authenticated), o (owner), c (confirmed), s (status_ok), "
        "r (reason_ok), i (item_ok), p (payment_ok). The action code does not change the answer. Left-pad with 0.")


def gold(x):
    for k, f in zip(ORDER, x[1:]):
        if f == "n":
            return k
    return "a"


def all_records():
    return [a + "".join(f) for a in ACTIONS for f in itertools.product("yn", repeat=7)]


def ex(x):
    return {"tag": 7, "x": list(x), "y": list(gold(x).rjust(8, "0"))}


def main(base_w: Path):
    rng = np.random.default_rng(7)
    recs = all_records()
    picks = ["cyyyyyyy", "rnyyyyyy", "eynyyyyy", "iyynyyny", "pyyynyny", "cyyyynyy", "eyyyyyny", "ryyyyyyn"]
    exs = [ex(x) for x in picks]
    reg = RP.regression_examples(20, 7)
    doc = (base_w.parents[1] / "response.md").read_text()
    prompt = RP.patch_prompt.__wrapped__(0, doc) if hasattr(RP.patch_prompt, "__wrapped__") else None
    tags = ", ".join(f"T{t} `{n}`" for t, n in sorted(book_after(20).tags.items()))
    prompt = (f"You are patching a small Mixture-of-Experts transformer whose weights were written by hand (no "
              f"training). It serves business rules, one task tag per rule; active now: {tags}.\n\n" + MR.ARCH + "\n"
              f"## Design document and change log\n\n{doc}\n\n## The patch (GATE)\n\n**{SPEC}**\n\n"
              "8 examples:\n\n```\n" + "\n".join(fmt(e) for e in exs) + "\n```\n\nEvery other rule must keep "
              "working exactly as before. Examples of them, for regression checks:\n\n```\n"
              + "\n".join(fmt(e) for e in reg) + "\n```\n\nMake the change by editing only T7's own expert(s) and "
              "router entries if at all possible.\n\n" + RP.RULES + "\n" + MR.TOOL_NOTE
              + "\n`examples` holds the 8 patch examples followed by the regression examples. You are graded on all "
              "896 possible T7 records and on all other rules. Save the final weights, then reply with a short change "
              "note.\n")
    prev = MR.load_npz(base_w)
    d = RP.run_session(prompt, prev, exs + reg, kind="patch", condition="patch-GATE", seed=1, max_cost=4.0,
                       meta={"patch": "GATE", "base_weights": str(base_w)})
    wp = d / "weights" / "latest.npz"
    if not wp.exists():
        print("no weights saved"); return
    w = MR.load_npz(wp)
    pred = []
    for i in range(0, len(recs), 448):
        pred += M.generate(w, [7] * len(recs[i:i + 448]), [list(r) for r in recs[i:i + 448]])
    acc = float(np.mean(["".join(p).lstrip("0") == gold(r) for p, r in zip(pred, recs)]))
    others, _ = RP.grade_state(w, 20)
    prev_res, _ = RP.grade_state(prev, 20)
    changed = sorted(k for k in w if (w[k] != prev[k]).any())
    res = {"gate_exhaustive_acc": acc, "others_mean_acc": others["mean_acc"], "others_before": prev_res["mean_acc"],
           "changed_tensors": changed, "run": d.name}
    (Path(__file__).parent / "gate_pack.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(RP.RES / "chain_s1.jsonl")]
    base = MR.LOGS_DIR / "rulepatch" / rows[-1]["run"] / "weights" / "latest.npz"
    main(base)

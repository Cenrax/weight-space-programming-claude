"""RulePatch, WSP arm: Claude writes the rule-expert MoE from the rulebook, then applies P01..P20 one by one.

  venv/bin/python -m experiments.rulepatch.run --show-prompt build | patch-P01
  venv/bin/python -m experiments.rulepatch.run --build --seed 1
  venv/bin/python -m experiments.rulepatch.run --chain <build run dir> --seed 1 [--start 0]
  venv/bin/python -m experiments.rulepatch.run --grade-chain <build run dir> --seed 1
See GRADING.md (pre-registered).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from experiments.moe import model as M
from experiments.moe import run as MR
from experiments.rulepatch.rules import (BASE_TAGS, PATCHES, RuleBook, book_after, build_fewshot, patch_fewshot,
                                         test_inputs, affected_inputs, fmt)
from harness.claude_client import ask
from harness.logging_utils import LOGS_DIR, new_run_id, run_dir, write_result
from harness.sandbox import Sandbox, DEFAULT_BLOCKED

EXP = "rulepatch"
CAP_USD = 75.0                       # user-approved cap for RulePatch (2026-12-03), separate from the MoE study
K = 8
RES = Path(__file__).parent / "results"


def study_spend() -> float:
    tot = 0.0
    for p in (LOGS_DIR / EXP).glob("*/result.json"):
        try:
            tot += float(json.loads(p.read_text()).get("cost_usd") or 0)
        except (ValueError, OSError):
            pass
    return tot


def check_cap(per_run: float) -> None:
    s = study_spend()
    if s + per_run > CAP_USD:
        raise SystemExit(f"rulepatch spend ${s:.2f} + run cap ${per_run:.2f} would exceed ${CAP_USD:.0f}; ask the user")
    # the harness enforces a global budget across all studies; allow this study's cap on top of everything so far
    os.environ["WSP_BUDGET_USD"] = f"{MR.ROOT_SPEND + MR.CAP_USD + CAP_USD:.2f}"


# ----------------------------------------------------------------------------------------------- prompts
SCHEMA = {
    "tax": "x = income as 6 digits (000000-999999), status (s single | m married), dependents (1 digit). "
           "y = tax rate in percent as 2 digits, left-padded with 0 to 8 symbols",
    "discount": "x = quantity as 5 digits, region (a-e), customer tier (g gold | s silver | p platinum), channel "
                "(w web | r retail). y = discount in percent, 2 digits, left-padded with 0 to 8 symbols",
    "screen": "x = country code (2 letters), sku (3 letters), party code (3 letters). y = b (block) or a (allow), "
              "left-padded with 0 to 8 symbols",
    "ship": "x = weight in kg as 3 digits, longest side in cm as 3 digits, zone (1-9), hazmat (y | n). y = y "
            "(eligible) or n, left-padded with 0 to 8 symbols",
    "latefee": "x = days overdue as 3 digits, invoice amount as 5 digits. y = fee as 3 digits, left-padded with 0 "
               "to 8 symbols",
}
BASE_RULE_TEXT = {
    "tax": "rate by income bracket (single): 0-11599 -> 10, 11600-47149 -> 12, 47150-100524 -> 22, "
           "100525-191949 -> 24, 191950-243724 -> 32, 243725-609349 -> 35, 609350+ -> 37. Married: every bracket "
           "threshold is doubled. Then, if dependents >= 3 and the rate is above 10, subtract 2.",
    "discount": "base by quantity: 0-99 -> 0, 100-499 -> 5, 500-1999 -> 10, 2000-9999 -> 15, 10000+ -> 20; add "
                "tier bonus (gold +2, silver +0, platinum +5); add 1 if channel is web; for region e the total is "
                "capped at 10.",
    "screen": "block if the country is in {ir, kp, sy, cu, ru}, or the sku is in {qzx, vvk, jxa, mpt}, or the party "
              "is in {zed, kol, fyr}; otherwise allow.",
    "ship": "eligible if weight <= 70 and longest side <= 150 and 1 <= zone <= 6, and not (hazmat = y and zone >= "
            "4).",
    "latefee": "fee by days overdue: 0-15 -> 0, 16-30 -> 25, 31-60 -> 50, 61-90 -> 100, 91+ -> 200; doubled if the "
               "invoice amount is >= 50000.",
}
INPUT_NOTE = ("Test inputs are realistic records covering every field's full range (numbers spread across all "
              "brackets and tiers, including values right at each threshold; codes drawn from the full sets).")

RULES = """\
## Rules

- No training. You may not fit weights to data by numerical optimisation: no gradient descent or autograd
  (hand-written or otherwise); no least squares / pseudo-inverse / regression whose data are example inputs,
  outputs or activations (hidden states from running the model on inputs); no statistics of activations (means,
  ranges, PCA) written into weights; no loop that tries several values of a weight or scale and keeps the one that
  scores best. Every weight is set by design: you decide what each part computes and write the numbers.
- Allowed: linear algebra on weight matrices alone (e.g. solving W^T v = t for a designed target t, or a basis of
  the null space of a weight matrix); numpy to assemble matrices; testing your weights on the examples and on any
  inputs you construct, reading the failures, and fixing the design by reasoning.
- torch, jax, scipy and sklearn are not available.
"""


def build_prompt() -> str:
    book = RuleBook()
    rules = "\n".join(f"- **T{t} `{n}`**: {SCHEMA[n]}.\n  Rule: {BASE_RULE_TEXT[n]}" for t, n in BASE_TAGS.items())
    exs = "\n".join(fmt(e) for t in BASE_TAGS for e in build_fewshot(t, book))
    return ("You will design the weights of a small Mixture-of-Experts transformer entirely by hand: there is no "
            "training. All weights currently start at zero. The model will serve a company's business rules: "
            "each task tag is one rule, called with a fixed-format record.\n\n" + MR.ARCH
            + "\n## The rules (task tags)\n\n" + rules + "\n\n" + INPUT_NOTE + "\n\nExamples (`Tt x1..x8 > y1..y8`):"
            "\n\n```\n" + exs + "\n```\n\n"
            "## Modularity and future patches\n\nThe rules will change often (thresholds move, list entries are "
            "added or removed, new brackets or tiers appear) and new rules will be added on tags T5-T11. Each future "
            "change must be made by editing only that rule's own expert(s) and router entries, leaving every other "
            "rule bit-identical. Design for this: route each tag to its own expert(s); keep shared parts (embeddings, "
            "attention, readout) generic enough that new rules and new thresholds need no shared-weight changes; "
            "leave expert slots 5-11 free in both layers. Document clearly how a threshold, a list entry or a whole "
            "new rule would be written.\n\n" + RULES + "\n" + MR.TOOL_NOTE
            + "\nYou are graded on 1000 unseen records per rule (exact match of all 8 output symbols). When done, save "
            "the final weights, then reply with a design document precise enough for someone else to patch one rule "
            "by editing only its expert(s).\n")


def regression_examples(n_done: int, skip_tag: int) -> list[dict]:
    """The latest few-shot examples for every active tag except skip_tag, relabelled by the current rule book."""
    book = book_after(n_done)
    out = []
    for t in sorted(book.tags):
        if t == skip_tag:
            continue
        last = max([i for i, p in enumerate(PATCHES[:n_done]) if p.tag == t], default=None)
        src = build_fewshot(t, RuleBook()) if last is None else patch_fewshot(last)
        out += [{"tag": t, "x": e["x"], "y": book(t, e["x"])} for e in src]
    return out


def patch_prompt(pi: int, doc: str) -> str:
    p = PATCHES[pi]
    book = book_after(pi)
    ex = patch_fewshot(pi)
    reg = regression_examples(pi, p.tag)
    tags = ", ".join(f"T{t} `{n}`" for t, n in sorted(book.tags.items()))
    return (f"You are patching a small Mixture-of-Experts transformer whose weights were written by hand (no "
            f"training). It serves business rules, one task tag per rule; active now: {tags}.\n\n" + MR.ARCH + "\n"
            f"## Design document and change log\n\n{doc}\n\n## The patch ({p.pid})\n\n**{p.spec}**\n\n"
            f"{K} examples of the behaviour after the patch:\n\n```\n" + "\n".join(fmt(e) for e in ex) + "\n```\n\n"
            "Every other rule must keep working exactly as before. Examples of them, for regression checks:\n\n"
            "```\n" + "\n".join(fmt(e) for e in reg) + "\n```\n\n" + INPUT_NOTE + "\n\n"
            f"Make the change by editing only T{p.tag}'s own expert(s) and router entries if at all possible; any "
            "change to a shared weight must be justified in your note.\n\n" + RULES + "\n" + MR.TOOL_NOTE
            + f"\n`examples` holds the {K} patch examples followed by the regression examples. You are graded on "
            f"unseen records for T{p.tag} (especially ones the patch changes) and on all other rules. Save the final "
            "weights, then reply with a short change note (what you edited and how to edit it again).\n")


# ----------------------------------------------------------------------------------------------- grading
def predict(w, tag: int, xs: list[list[str]]) -> list[list[str]]:
    out = []
    for i in range(0, len(xs), 500):
        out += M.generate(w, [tag] * len(xs[i:i + 500]), xs[i:i + 500])
    return out


def grade_state(w, n_done: int, prev_w=None, prev_preds: dict | None = None) -> dict:
    """Accuracy of weights w against the rule book after n_done patches, plus patch and locality metrics."""
    book = book_after(n_done)
    res, preds = {"n_done": n_done, "acc": {}}, {}
    for t, name in sorted(book.tags.items()):
        xs = test_inputs(t, name)
        preds[t] = predict(w, t, xs)
        ok = [p == book(t, x) for p, x in zip(preds[t], xs)]
        res["acc"][f"T{t}"] = float(np.mean(ok))
        res.setdefault("acc_sub", {})[f"T{t}"] = float(np.mean(ok[:150]))     # same subset the LLM arms use
    res["mean_acc"] = float(np.mean(list(res["acc"].values())))
    res["mean_acc_sub"] = float(np.mean(list(res["acc_sub"].values())))
    if n_done > 0:
        p = PATCHES[n_done - 1]
        ax = affected_inputs(n_done - 1)
        res["patch"] = p.pid
        ok = [y == book(p.tag, x) for y, x in zip(predict(w, p.tag, ax), ax)]
        res["affected_acc"] = float(np.mean(ok))
        res["affected_acc_sub"] = float(np.mean(ok[:100]))
        if prev_preds is not None:   # locality: other tags' predictions unchanged by this patch
            same = [np.mean([a == b for a, b in zip(preds[t], prev_preds[t])]) for t in prev_preds if t != p.tag]
            res["locality"] = float(np.mean(same)) if same else 1.0
        if prev_w is not None:
            res["n_changed"] = int(sum((w[k] != prev_w[k]).sum() for k in w))
            res["changed_tensors"] = sorted(k for k in w if (w[k] != prev_w[k]).any())
            slots = []
            for k in w:
                if k.endswith(("_W1", "_b1", "_W2", "_b2")):
                    slots += [f"{k}[{e}]" for e in range(w[k].shape[0]) if (w[k][e] != prev_w[k][e]).any()]
                elif k.endswith(("_Wr", "_br")):
                    slots += [f"{k}[{e}]" for e in range(w[k].shape[-1]) if (w[k][..., e] != prev_w[k][..., e]).any()]
            res["changed_slots"] = slots
            res["shared_changed"] = sorted(k for k in res["changed_tensors"]
                                           if not k.endswith(("_W1", "_b1", "_W2", "_b2", "_Wr", "_br")))
    return res, preds


# ----------------------------------------------------------------------------------------------- runs
def run_session(prompt, init_w, examples, *, kind, condition, seed, max_cost, meta) -> Path:
    check_cap(max_cost)
    rid = new_run_id(f"{condition}-s{seed}")
    d = run_dir(EXP, rid)
    (d / "meta.json").write_text(json.dumps({"kind": kind, "condition": condition, "seed": seed, **meta}, indent=1))
    sb = Sandbox(init_w, log_dir=d, timeout=300, max_output_chars=15000, threads=4, preamble=MR.preamble(examples),
                 blocked=DEFAULT_BLOCKED + MR.BLOCKED_EXTRA)
    with sb:
        tools = [t for t in sb.tools() if t["name"] == "python"]
        try:
            ask(prompt, exp_id=EXP, run_id=rid, tools=tools, tool_handlers=sb.handlers(), max_turns=80,
                condition=condition, max_cost_usd=max_cost, effort="high", extra={"kind": kind, "seed": seed, **meta})
        finally:
            sb.close()
    return d


def build(seed: int, max_cost: float) -> Path:
    exs = [e for t in BASE_TAGS for e in build_fewshot(t, RuleBook())]
    d = run_session(build_prompt(), M.zeros(), exs, kind="build", condition="build", seed=seed, max_cost=max_cost,
                    meta={})
    wp = d / "weights" / "latest.npz"
    res = grade_state(MR.load_npz(wp), 0)[0] if wp.exists() else {"saved": False, "mean_acc": 0.0}
    (d / "grade.json").write_text(json.dumps(res, indent=1))
    write_result(d, score=res["mean_acc"])
    print(json.dumps(res, indent=1))
    return d


def chain(base: Path, seed: int, max_cost: float, start: int = 0) -> None:
    """P01..P20 applied cumulatively. A patch that saves no weights is recorded as failed and the chain continues
    from the previous weights (the platform would reject the patch); the doc gets a note that it failed."""
    out = RES / f"chain_s{seed}.jsonl"
    state_p = RES / f"chain_s{seed}_state.json"
    st = json.loads(state_p.read_text()) if start and state_p.exists() else {
        "weights": str(base / "weights" / "latest.npz"), "doc": (base / "response.md").read_text()}
    for pi in range(start, len(PATCHES)):
        p = PATCHES[pi]
        prev_w = MR.load_npz(st["weights"])
        exs = patch_fewshot(pi) + regression_examples(pi, p.tag)
        d = run_session(patch_prompt(pi, st["doc"]), prev_w, exs, kind="patch", condition=f"patch-{p.pid}",
                        seed=seed, max_cost=max_cost, meta={"patch": p.pid, "base_run": base.name,
                                                            "base_weights": st["weights"]})
        wp = d / "weights" / "latest.npz"
        prev_res, prev_preds = grade_state(prev_w, pi)
        if wp.exists():
            res, _ = grade_state(MR.load_npz(wp), pi + 1, prev_w=prev_w, prev_preds=prev_preds)
            res["saved"] = True
            st["weights"] = str(wp)
            st["doc"] += f"\n\n## Change note {p.pid}\n\n" + (d / "response.md").read_text()
        else:   # failed patch: model unchanged, graded against the new rule book
            res, _ = grade_state(prev_w, pi + 1, prev_w=prev_w, prev_preds=prev_preds)
            res["saved"] = False
            st["doc"] += f"\n\n## Change note {p.pid}\n\n(patch failed: no weights saved; model unchanged)"
        res["run"] = d.name
        res["cost_usd"] = json.loads((d / "result.json").read_text()).get("cost_usd")
        (d / "grade.json").write_text(json.dumps(res, indent=1))
        write_result(d, score=res.get("affected_acc", 0.0))
        with open(out, "a") as f:
            f.write(json.dumps(res) + "\n")
        state_p.write_text(json.dumps(st))
        print(p.pid, json.dumps({k: res.get(k) for k in ("saved", "affected_acc", "mean_acc", "locality",
                                                         "shared_changed", "cost_usd")}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-prompt")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--chain")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-cost", type=float)
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.show_prompt:
        if a.show_prompt == "build":
            print(build_prompt())
        else:
            pi = [p.pid for p in PATCHES].index(a.show_prompt.split("-")[1])
            print(patch_prompt(pi, "<design doc + change notes>"))
    elif a.build:
        build(a.seed, a.max_cost or 12.0)
    elif a.chain:
        chain(Path(a.chain), a.seed, a.max_cost or 4.0, a.start)


if __name__ == "__main__":
    main()

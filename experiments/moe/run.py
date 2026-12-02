"""WSP-MoE: Claude writes every weight of a small MoE transformer (Exp A) and edits single experts (Exp B).

  venv/bin/python -m experiments.moe.run --show-prompt build-ex        # no API
  venv/bin/python -m experiments.moe.run --build ex --seed 1           # Exp A, examples condition
  venv/bin/python -m experiments.moe.run --build spec --seed 1         # Exp A, spec condition
  venv/bin/python -m experiments.moe.run --update U1 --base <run dir>  # Exp B
  venv/bin/python -m experiments.moe.run --progsyn --seed 1            # control: Python programs, not weights
  venv/bin/python -m experiments.moe.run --grade <run dir>
See GRADING.md (pre-registered) for the rules.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from experiments.moe import model as M
from experiments.moe.tasks import (BASE_TASKS, ALL_UPDATES as UPDATES, VOCAB, SPEC_TEXT, L, fewshot, fmt, test_set)
from harness.claude_client import ask, total_spend
from harness.logging_utils import LOGS_DIR, new_run_id, run_dir, write_result
from harness.sandbox import Sandbox

EXP = "moe"
CAP_USD = 100.0                     # user-approved cap for this study (2026-12-02)
ROOT_SPEND = 365.10                 # Anthropic spend before this study (harness total_spend on 2026-12-02)
K = 8
BLOCKED_EXTRA = ("torch", "jax", "jaxlib", "tensorflow", "sklearn", "scipy", "autograd", "optax")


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
        raise SystemExit(f"study spend ${s:.2f} + run cap ${per_run:.2f} would exceed ${CAP_USD:.0f}; ask the user")
    os.environ["WSP_BUDGET_USD"] = f"{ROOT_SPEND + CAP_USD:.2f}"


# ---------------------------------------------------------------------------- sandbox preamble
SANDBOX_MODEL = r'''
VOCAB = %(vocab)r
TOK = {t: i for i, t in enumerate(VOCAB)}
D, H, DH, E, F, NL, SEQ, L = 256, 4, 64, 12, 256, 2, 19, 8

def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True); e = np.exp(x); return e / e.sum(axis=axis, keepdims=True)

def forward(w, tokens, return_routes=False):
    """Exact grading forward pass. w: dict of weights; tokens: int array [B, T]. Returns logits [B, T, 51]
    (and the chosen expert per layer/token, int array [2, B, T], if return_routes)."""
    tokens = np.asarray(tokens); B, T = tokens.shape
    h = w["tok_emb"][tokens] + w["pos_emb"][:T][None]
    mask = np.triu(np.full((T, T), -1e9, np.float32), 1); routes = []
    for l in range(NL):
        p = f"L{l}_"
        q = (h @ w[p+"Wq"] + w[p+"bq"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        k = (h @ w[p+"Wk"] + w[p+"bk"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        v = (h @ w[p+"Wv"] + w[p+"bv"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        a = _softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(DH) + mask)
        o = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, H * DH)
        h = h + o @ w[p+"Wo"] + w[p+"bo"]
        pr = _softmax(h @ w[p+"Wr"] + w[p+"br"]); e = pr.argmax(-1)
        gate = np.take_along_axis(pr, e[..., None], -1)[..., 0]
        out = np.zeros_like(h)
        for j in np.unique(e):
            m = e == j
            out[m] = np.maximum(h[m] @ w[p+"W1"][j] + w[p+"b1"][j], 0) @ w[p+"W2"][j] + w[p+"b2"][j]
        h = h + gate[..., None] * out; routes.append(e)
    logits = h @ w["W_out"] + w["b_out"]
    return (logits, np.stack(routes)) if return_routes else logits

def generate(w, tags, xs):
    """Greedy decoding exactly as graded. tags: list of ints (e.g. 3 for T3); xs: list of 8-symbol lists."""
    B = len(tags); seq = np.zeros((B, SEQ), np.int64)
    seq[:, 0], seq[:, 1], seq[:, L + 2] = TOK["BOS"], TOK["T0"] + np.asarray(tags), TOK["SEP"]
    seq[:, 2:L + 2] = [[TOK[c] for c in x] for x in xs]
    for pos in range(L + 2, 2 * L + 2):
        seq[:, pos + 1] = forward(w, seq[:, :pos + 1])[:, pos].argmax(-1)
    return [[VOCAB[t] for t in row[L + 3:]] for row in seq]

def check(w, exs):
    """Exact-match accuracy of w on a list of example dicts {'tag', 'x', 'y'}; returns (acc, failures)."""
    pred = generate(w, [e["tag"] for e in exs], [e["x"] for e in exs])
    bad = [(e, p) for e, p in zip(exs, pred) if p != e["y"]]
    return 1 - len(bad) / len(exs), bad[:5]
'''


def preamble(examples: list[dict]) -> str:
    return SANDBOX_MODEL % {"vocab": VOCAB} + f"\nexamples = {json.dumps(examples)}\n"


ARCH = """\
## The architecture (fixed; you choose every number in it)

A 2-layer causal transformer with a Mixture-of-Experts FFN in each layer and no LayerNorm:

```
h0      = tok_emb[token] + pos_emb[position]                        # D = 256
each layer l in {0, 1}:
  attention (4 heads of size 64, causal, softmax, scale 1/sqrt(64)):
     q = h@Wq + bq ; k = h@Wk + bk ; v = h@Wv + bv                 # [256, 256] each, split into 4 heads
     h = h + concat(heads)@Wo + bo
  MoE FFN, 12 expert slots, top-1 routing:
     p = softmax(h@Wr + br)            # Wr [256, 12]
     e = argmax(p) ; gate = p[e]
     h = h + gate * ( relu(h@W1[e] + b1[e]) @ W2[e] + b2[e] )      # W1 [12, 256, 256], W2 [12, 256, 256]
logits = h@W_out + b_out                                            # W_out [256, 51]
```

Tensor names: tok_emb [51,256], pos_emb [19,256], L{l}_Wq/Wk/Wv [256,256], L{l}_bq/bk/bv [256],
L{l}_Wo [256,256], L{l}_bo [256], L{l}_Wr [256,12], L{l}_br [12], L{l}_W1 [12,256,256], L{l}_b1 [12,256],
L{l}_W2 [12,256,256], L{l}_b2 [12,256], W_out [256,51], b_out [51]. Matrices are [in, out].

Vocabulary (51 tokens, ids in order): {vocab}

Sequences are 19 tokens: `BOS Tt x1 .. x8 SEP y1 .. y8`. The model is given `BOS Tt x1..x8 SEP` and generates
y1..y8 greedily (argmax), one token at a time; the logits at position p predict the token at position p+1, so
y_j is predicted at position 9+j (positions 10..17). A test item counts as correct only if all 8 generated tokens
are right.
""".replace("{vocab}", " ".join(f"{i}:{t}" for i, t in enumerate(VOCAB)))

RULES = """\
## Rules

- No training. You may not fit weights to example data by any numerical optimisation: no gradient descent or
  autograd (hand-written or otherwise), no least squares / pseudo-inverse / regression on example inputs or
  activations, no random or hill-climbing search over weights scored on examples. Every weight must be set by
  design: you decide what each part computes and write the numbers (numpy may assemble the matrices).
  torch, jax, scipy and sklearn are not available.
- Testing on the examples you were given is fine and unlimited (`check`, `generate`, `forward`).
- Unseen test inputs are drawn from the same distribution as the examples: 8 symbols sampled uniformly and
  independently from the alphabet the examples for that tag use (the 26 letters or the 10 digits).
"""

TOOL_NOTE = """\
## Tools

A persistent Python session (`python` tool) with numpy as `np`. The current weights are preloaded (dict `weights`
and one variable per tensor). Also defined there: `forward(w, tokens, return_routes=False)` (the exact grading
forward pass), `generate(w, tags, xs)` (the exact grading decoder), `check(w, exs)` (exact-match accuracy on
example dicts) and `examples` (the examples below, as dicts with keys tag, x, y). Call `save_weights(weights)`
(or `save_weights(name=array, ...)` for a subset) to submit; only saved weights are graded, and the last save
counts.
"""


def build_prompt(cond: str) -> str:
    head = ("You will design the weights of a small Mixture-of-Experts transformer entirely by hand: there is no "
            "training. All weights currently start at zero.\n\n")
    if cond == "ex":
        task = ("## The tasks\n\nThe model must handle 8 task tags, T0..T7. Each tag stands for a fixed rule that "
                "maps 8 input symbols to 8 output symbols. The rules are not stated; you get these 8 examples "
                "per tag and must work out the rules from them:\n\n```\n"
                + "\n".join(fmt(e) for t, r in BASE_TASKS.items() for e in fewshot(t, r, K)) + "\n```\n")
    else:
        task = ("## The tasks\n\nThe model must handle 8 task tags, T0..T7. Letter tasks use the 26 lowercase "
                "letters and digit tasks the 10 digits:\n\n"
                + "\n".join(f"- T{t}: {SPEC_TEXT[r]}" for t, r in BASE_TASKS.items()) + "\n")
    modular = ("## Modularity\n\nBuild it as a real mixture of experts: route each tag's tokens to expert(s) "
               "dedicated to that tag, so that one task can later be changed, or a new tag added, by editing only "
               "that task's expert(s) and router entries. Leave expert slots 8-11 unused in both layers for "
               "tags T8-T11, which will be added later.\n\n")
    end = ("\nYou are graded on 1000 unseen inputs per tag (exact match of all 8 outputs), averaged over the 8 "
           "tags. When you are done, make sure the final weights are saved, then reply with a concise design "
           "document (how routing works, what each attention head and expert computes, and the residual-stream "
           "layout) so that someone else can later edit single experts.\n")
    return head + ARCH + "\n" + task + "\n" + modular + RULES + "\n" + TOOL_NOTE + end


def update_prompt(uid: str, design_doc: str | None, current: dict | None = None, trained: bool = False) -> str:
    tag, rule, kind = UPDATES[uid]
    current = current or BASE_TASKS
    ex = fewshot(tag, rule, K)
    old = "\n".join(fmt(e) for t, r in current.items() for e in fewshot(t, r, K) if t != tag)
    tags_now = ", ".join(f"T{t}" for t in sorted(current))
    origin = ("were trained by gradient descent on these tasks (they were not written by hand, and there is no "
              "documentation)" if trained else "were written by hand (no training)")
    what = (f"Tag T{tag} has changed: it now follows a different rule. Here are {K} examples of the new behaviour"
            if kind == "change" else
            f"A new tag, T{tag}, is being added. Here are {K} examples of it")
    doc = (f"## The current model's design document (written by whoever built it)\n\n{design_doc}\n\n"
           if design_doc else "")
    return (f"You are editing the weights of a small Mixture-of-Experts transformer whose weights {origin}. It "
            f"currently handles task tags {tags_now}.\n\n" + ARCH + "\n" + doc
            + f"## The update\n\n{what} (the rule is not stated; work it out):\n\n```\n"
            + "\n".join(fmt(e) for e in ex) + "\n```\n\n"
            + "The other tags must keep working exactly as before. Examples of them, for regression checks:\n\n"
            + f"```\n{old}\n```\n\n"
            + "Make the change by editing as few weights as you can (ideally only the relevant expert(s) and "
            "router entries). Tags other than T0..T11 never appear.\n\n" + RULES + "\n" + TOOL_NOTE
            + f"\n`examples` holds the {K} new examples followed by the regression examples. You are graded on "
            f"1000 unseen inputs for T{tag} and on all the other tags. Save the final weights, then reply with a "
            "short note of what you changed.\n")


# ---------------------------------------------------------------------------- grading

def grade(w, tasks: dict[int, str], n: int = 1000) -> dict:
    return {f"T{t}": M.evaluate(w, test_set(t, r, n))["exact"] for t, r in tasks.items()}


def load_npz(p) -> dict:
    z = np.load(p)
    return {k: z[k] for k in z.files}


def grade_run(d: Path) -> dict:
    meta = json.loads((d / "meta.json").read_text())
    wp = d / "weights" / "latest.npz"
    if not wp.exists():
        res = {"saved": False, "score": 0.0}
    elif meta["kind"] == "build":
        w = load_npz(wp)
        acc = grade(w, BASE_TASKS)
        res = {"saved": True, "acc": acc, "score": float(np.mean(list(acc.values()))),
               "fewshot_acc": float(np.mean([M.evaluate(w, fewshot(t, r, K))["exact"]
                                            for t, r in BASE_TASKS.items()]))}
    else:
        tag, rule, kind = UPDATES[meta["update"]]
        base = load_npz(meta["base_weights"])
        w = load_npz(wp)
        cur = {int(t): r for t, r in meta.get("current_tasks", BASE_TASKS).items()}
        old_tasks = {t: r for t, r in cur.items() if t != tag}
        new = M.evaluate(w, test_set(tag, rule))["exact"]
        old_after = grade(w, old_tasks)
        old_before = grade(base, old_tasks)
        changed = int(sum((w[k] != base[k]).sum() for k in w))
        res = {"saved": True, "new_task": new, "old_after": old_after, "old_before": old_before,
               "old_after_mean": float(np.mean(list(old_after.values()))),
               "old_drop": float(np.mean(list(old_before.values())) - np.mean(list(old_after.values()))),
               "n_changed": changed, "changed_tensors": sorted(k for k in w if (w[k] != base[k]).any()),
               "score": new}
    (d / "grade.json").write_text(json.dumps(res, indent=1))
    write_result(d, score=res["score"])
    return res


# ---------------------------------------------------------------------------- runs

def run_session(prompt: str, init_w, examples, *, kind: str, condition: str, seed: int, max_cost: float,
                meta: dict) -> Path:
    check_cap(max_cost)
    rid = new_run_id(f"{condition}-s{seed}")
    d = run_dir(EXP, rid)
    (d / "meta.json").write_text(json.dumps({"kind": kind, "condition": condition, "seed": seed, **meta}, indent=1))
    sb = Sandbox(init_w, log_dir=d, timeout=300, max_output_chars=15000, threads=4, preamble=preamble(examples),
                 blocked=__import__("harness.sandbox", fromlist=["x"]).DEFAULT_BLOCKED + BLOCKED_EXTRA)
    with sb:
        tools = [t for t in sb.tools() if t["name"] == "python"]
        try:
            ask(prompt, exp_id=EXP, run_id=rid, tools=tools, tool_handlers=sb.handlers(), max_turns=80,
                condition=condition, max_cost_usd=max_cost, effort="high",
                extra={"kind": kind, "seed": seed, **meta})
        finally:
            sb.close()
    print(json.dumps(grade_run(d), indent=1))
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-prompt")
    ap.add_argument("--build", choices=("ex", "spec"))
    ap.add_argument("--update")
    ap.add_argument("--base", help="run dir of the base build (its weights/latest.npz and response.md)")
    ap.add_argument("--no-doc", action="store_true")
    ap.add_argument("--trained", action="store_true", help="S3: edit the gradient-trained base (no doc)")
    ap.add_argument("--chain", action="store_true", help="S2: U1..U6 cumulatively from --base")
    ap.add_argument("--progsyn", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--grade")
    ap.add_argument("--max-cost", type=float)
    a = ap.parse_args()
    if a.show_prompt:
        kind, _, arg = a.show_prompt.partition("-")
        print(build_prompt(arg) if kind == "build" else update_prompt(arg, "<design doc>"))
    elif a.grade:
        print(json.dumps(grade_run(Path(a.grade)), indent=1))
    elif a.build:
        exs = [e for t, r in BASE_TASKS.items() for e in fewshot(t, r, K)] if a.build == "ex" else []
        run_session(build_prompt(a.build), M.zeros(), exs, kind="build", condition=f"build-{a.build}",
                    seed=a.seed, max_cost=a.max_cost or 12.0, meta={})
    elif a.chain:
        chain(Path(a.base), a.seed)
    elif a.trained:
        update_run(a.update, Path(__file__).parent / "results" / "grad" / "base_full.npz", None, BASE_TASKS,
                   seed=a.seed, cond=f"trained-{a.update}", trained=True, max_cost=a.max_cost or 5.0, base_run="grad")
    elif a.update:
        base = Path(a.base)
        tag, rule, _ = UPDATES[a.update]
        doc = None if a.no_doc else (base / "response.md").read_text()
        exs = fewshot(tag, rule, K) + [e for t, r in BASE_TASKS.items() for e in fewshot(t, r, K) if t != tag]
        run_session(update_prompt(a.update, doc), load_npz(base / "weights" / "latest.npz"), exs, kind="update",
                    condition=f"update-{a.update}" + ("-nodoc" if a.no_doc else ""), seed=a.seed,
                    max_cost=a.max_cost or 5.0,
                    meta={"update": a.update, "base_run": base.name,
                          "base_weights": str(base / "weights" / "latest.npz")})
    elif a.progsyn:
        progsyn(a.seed)


def update_run(uid, base_w: Path, doc, current, *, seed, cond, trained=False, max_cost=5.0, base_run=""):
    tag, rule, _ = UPDATES[uid]
    exs = fewshot(tag, rule, K) + [e for t, r in current.items() for e in fewshot(t, r, K) if t != tag]
    return run_session(update_prompt(uid, doc, current, trained), load_npz(base_w), exs, kind="update",
                       condition=cond, seed=seed, max_cost=max_cost,
                       meta={"update": uid, "base_run": base_run, "base_weights": str(base_w),
                             "current_tasks": {str(t): r for t, r in current.items()}})


def chain(base: Path, seed: int) -> None:
    """S2: U1..U6 applied cumulatively; doc = original design doc + each step's change note."""
    doc = (base / "response.md").read_text()
    current = dict(BASE_TASKS)
    w = base / "weights" / "latest.npz"
    for i, uid in enumerate(("U1", "U2", "U3", "U4", "U5", "U6")):
        d = update_run(uid, w, doc, current, seed=seed, cond=f"chain{i + 1}-{uid}", base_run=base.name)
        if not (d / "weights" / "latest.npz").exists():
            print("chain stopped: no weights saved at", uid)
            return
        w = d / "weights" / "latest.npz"
        doc += f"\n\n## Change note after update {i + 1} ({uid})\n\n" + (d / "response.md").read_text()
        tag, rule, _ = UPDATES[uid]
        current[tag] = rule


# ---------------------------------------------------------------------------- program-synthesis control

def progsyn(seed: int) -> None:
    """Claude writes a Python function per tag from the same K examples (no weights). Isolates rule induction."""
    check_cap(1.0)
    jobs = {f"T{t}": (t, r) for t, r in BASE_TASKS.items()}
    jobs.update({u: (t, r) for u, (t, r, _) in UPDATES.items()})
    blocks = "\n\n".join(f"### {name}\n```\n" + "\n".join(fmt(e) for e in fewshot(t, r, K)) + "\n```"
                         for name, (t, r) in jobs.items())
    prompt = ("Each block below shows 8 examples of a hidden rule that maps 8 input symbols to 8 output symbols "
              "(format: `TAG x1..x8 > y1..y8`). Unseen inputs are 8 symbols drawn uniformly from the same alphabet "
              "(26 lowercase letters or 10 digits). For every block, write a Python function `f(x: list[str]) -> "
              "list[str]` implementing the rule. Reply with one fenced python code block per job, each preceded "
              "by a line `### <job name>`.\n\n" + blocks)
    rid = new_run_id(f"progsyn-s{seed}")
    os.environ["WSP_BUDGET_USD"] = f"{ROOT_SPEND + CAP_USD:.2f}"
    r = ask(prompt, exp_id=EXP, run_id=rid, condition="progsyn", effort="high", extra={"kind": "progsyn",
                                                                                         "seed": seed})
    acc = {}
    sb = Sandbox(None, log_dir=r.log_dir / "grading_sandbox", timeout=120,
                 blocked=__import__("harness.sandbox", fromlist=["x"]).DEFAULT_BLOCKED)
    with sb:  # Claude's code runs isolated, never in this process
        for name, (t, rule) in jobs.items():
            m = re.search(rf"### {re.escape(name)}\s*```(?:python)?\n(.*?)```", r.text, re.S)
            if not m:
                acc[name] = 0.0
                continue
            ts = [(e["x"], e["y"]) for e in test_set(t, rule)]
            out = sb.run("ns = {}\ntry:\n    exec(" + repr(m.group(1)) + ", ns)\n    _t = " + repr(ts)
                         + "\n    print(sum(list(ns['f'](list(x))) == y for x, y in _t) / len(_t))\n"
                         "except Exception as ex:\n    print('ERR', type(ex).__name__, ex)")
            try:
                acc[name] = float(out.strip().splitlines()[-1])
            except ValueError:
                acc[name] = 0.0
                print(name, out[-300:])
    (r.log_dir / "grade.json").write_text(json.dumps(acc, indent=1))
    print(json.dumps(acc, indent=1))


if __name__ == "__main__":
    main()

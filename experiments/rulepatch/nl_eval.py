"""RulePatch-NL evaluation (idea #1). Free-text requests (held-out phrasings) answered by:

  icl       : MiniCPM5-2B with the rulebook (free-text examples) in its prompt; patches appended as amendments
  extract   : MiniCPM5-2B extracts the record (rule + fields, few-shot, rule-independent prompt) -> a rule layer:
                extract+wsp    : the WSP chain's weights at that state (chain seed given)
                extract+python : the RuleBook engine (exact)
  frontier  : Claude Haiku 4.5 with the same rulebook prompt (states 0, 10, 20; budget)

  venv/bin/python -m experiments.rulepatch.nl_eval --extract
  venv/bin/python -m experiments.rulepatch.nl_eval --icl
  venv/bin/python -m experiments.rulepatch.nl_eval --layers --chain-seed 1
  venv/bin/python -m experiments.rulepatch.nl_eval --frontier
"""
from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np

from experiments.rulepatch.nl import COUNTRY_NAME, request
from experiments.rulepatch.rules import (BASE_TAGS, NEW_PARAMS, PATCHES, RuleBook, affected_inputs, answer_text,
                                         as_text, book_after, build_fewshot, patch_fewshot, test_inputs, records)
from experiments.rulepatch.run import BASE_RULE_TEXT, RES, SCHEMA

OUT = RES / "nl"
N, N_AFF, SEED = 100, 60, 1
ALL_RULES = {**BASE_TAGS, 5: "returns", 6: "freeship"}
NEW_TEXT = {"returns": "fields: days since purchase, product category (electronics, apparel, cosmetics, furniture, "
                       "gift cards), condition (unopened, used, damaged), receipt yes/no, member yes/no",
            "freeship": "fields: order total, zone 1-9, member yes/no, promo code yes/no"}


def test_items(n_done: int):
    """(tag, name, record, request) for the held-out general records of every active tag + the patch's affected."""
    book = book_after(n_done)
    gen = {t: [(t, n, x, request(n, x, "test", SEED)) for x in test_inputs(t, n)[:N]] for t, n in sorted(book.tags.items())}
    aff = []
    if n_done:
        p = PATCHES[n_done - 1]
        aff = [(p.tag, p.rule, x, request(p.rule, x, "test", SEED)) for x in affected_inputs(n_done - 1)[:N_AFF]]
    return book, gen, aff


# ------------------------------------------------------------------------------------------- in-context prompt
def rulebook_nl(n_done: int) -> str:
    book0 = RuleBook()
    parts = ["You answer customer and staff requests by applying the company's business rules. Work out which rule "
             "the request is about. Reply with the answer only: a number (no % sign, no units, no $), or "
             "block/allow, or yes/no.\n\n# Rulebook\n"]
    for t, n in BASE_TAGS.items():
        exs = "\n".join(f"  \"{request(n, e['x'], 'shown', SEED)}\" -> {answer_text(n, e['y'])}"
                        for e in build_fewshot(t, book0))
        parts.append(f"## {n}\nRule: {BASE_RULE_TEXT[n]}\nExamples:\n{exs}\n")
    if n_done:
        parts.append("# Amendments (applied in order; each overrides the rule text above where they differ)\n")
        for i, p in enumerate(PATCHES[:n_done]):
            exs = "\n".join(f"  \"{request(p.rule, e['x'], 'shown', SEED)}\" -> {answer_text(p.rule, e['y'])}"
                            for e in patch_fewshot(i))
            parts.append(f"{p.pid}: {p.spec}\nExamples after this amendment:\n{exs}\n")
    return "\n".join(parts)


# ------------------------------------------------------------------------------------------- extractor
EXTRACT_SYS = None


def extract_prompt() -> str:
    """Rule-independent: describes fields only (never thresholds), so it never changes when rules are patched."""
    lines = ["Convert the request into one line of the form `rule=<name> field=value ...`, exactly in the format of "
             "the examples (numbers as plain integers without commas or $; codes lowercase). Rules and fields:"]
    for t, n in ALL_RULES.items():
        lines.append(f"- {n}: " + (SCHEMA[n] if n in SCHEMA else NEW_TEXT[n]))
    lines.append("Country names map to codes: " + ", ".join(f"{v}={k}" for k, v in COUNTRY_NAME.items()) + ".")
    lines.append("Categories map: electronics=a apparel=b cosmetics=c furniture=d gift cards=e. Regions are a-e.")
    lines.append("\nExamples:")
    for t, n in ALL_RULES.items():
        for x in records(n, 3, 8800 + t):
            lines.append(f"\"{request(n, x, 'shown', SEED + 7)}\" -> {as_text(t, n, x)}")
    return "\n".join(lines)


def parse_record(line: str):
    """Inverse of rules.as_text -> (name, record) or None."""
    kv = dict(re.findall(r"(\w+)=([\w.]+)", line))
    n = kv.get("rule")
    try:
        if n == "tax":
            s = f"{int(kv['income']):06d}" + ("m" if kv["status"].startswith("m") else "s") + str(int(kv["dependents"]))
        elif n == "discount":
            s = f"{int(kv['qty']):05d}" + kv["region"][0] + kv["tier"][0] + ("w" if kv["channel"].startswith("w") else "r")
        elif n == "screen":
            s = kv["country"][:2] + kv["sku"][:3] + kv["party"][:3]
        elif n == "ship":
            s = f"{int(kv['weight_kg']):03d}{int(kv['longest_side_cm']):03d}" + str(int(kv["zone"])) + kv["hazmat"][0]
        elif n == "latefee":
            s = f"{int(kv['days_overdue']):03d}{int(kv['invoice_amount']):05d}"
        elif n == "returns":
            s = (f"{int(kv['days_since_purchase']):03d}" + kv["category"][0] + kv["condition"][0] + kv["receipt"][0]
                 + kv["member"][0] + "0")
        elif n == "freeship":
            s = f"{int(kv['order_total']):05d}" + str(int(kv["zone"])) + kv["member"][0] + kv["promo"][0]
        else:
            return None
    except (KeyError, ValueError, IndexError):
        return None
    return (n, list(s.lower())) if len(s) == 8 else None


def run_extract():
    """Extract every held-out request once (extraction does not depend on the rule state)."""
    from experiments.rulepatch.llm_icl import ICL
    OUT.mkdir(parents=True, exist_ok=True)
    icl = ICL()
    sys_ = extract_prompt()
    items = {}
    for n_done in range(len(PATCHES) + 1):
        _, gen, aff = test_items(n_done)
        for lst in list(gen.values()) + [aff]:
            for t, n, x, req in lst:
                items[req] = (t, n, "".join(x))
    reqs = list(items)
    t0 = time.time()
    outs = []
    for i in range(0, len(reqs), 200):
        outs += icl.answer(sys_, reqs[i:i + 200], max_new_tokens=48, raw=True)
        print(f"extracted {len(outs)}/{len(reqs)} ({time.time() - t0:.0f}s)", flush=True)
    res = {}
    for r, o in zip(reqs, outs):
        t, n, x = items[r]
        pr = parse_record(o)
        res[r] = {"tag": t, "rule": n, "x": x, "out": o, "ok": bool(pr and pr[0] == n and "".join(pr[1]) == x),
                  "pred": [pr[0], "".join(pr[1])] if pr else None}
    (OUT / "extract.json").write_text(json.dumps(res))
    acc = np.mean([v["ok"] for v in res.values()])
    by = {n: float(np.mean([v["ok"] for v in res.values() if v["rule"] == n])) for n in ALL_RULES.values()}
    print("extraction exact", round(float(acc), 3), by, flush=True)


# ------------------------------------------------------------------------------------------- scoring helpers
def score_state(n_done, answer_fn, prev=None):
    """answer_fn(list of (tag, name, x, req)) -> list of answer strings (answer_text form)."""
    book, gen, aff = test_items(n_done)
    res, preds = {"n_done": n_done, "acc": {}}, {}
    for t, lst in gen.items():
        preds[t] = answer_fn(lst)
        res["acc"][f"T{t}"] = float(np.mean([p == answer_text(n, book(t, x)) for p, (_, n, x, _) in zip(preds[t], lst)]))
    res["mean_acc"] = float(np.mean(list(res["acc"].values())))
    if aff:
        pa = answer_fn(aff)
        res["affected_acc"] = float(np.mean([p == answer_text(n, book(t, x)) for p, (t, n, x, _) in zip(pa, aff)]))
        if prev is not None:
            tag = PATCHES[n_done - 1].tag
            same = [np.mean([a == b for a, b in zip(preds[t], prev[t])]) for t in prev if t != tag]
            res["locality"] = float(np.mean(same)) if same else 1.0
    return res, preds


def run_icl(states):
    from experiments.rulepatch.llm_icl import ICL
    icl = ICL()
    out = OUT / "icl_minicpm5.jsonl"
    prev = None
    for s in states:
        sys_ = rulebook_nl(s)
        t0 = time.time()
        res, prev = score_state(s, lambda lst: icl.answer(sys_, [r for *_, r in lst]), prev)
        res["sec"] = round(time.time() - t0)
        with open(out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print("icl", json.dumps({k: res.get(k) for k in ("n_done", "mean_acc", "affected_acc", "locality")}), flush=True)


def run_layers(chain_seed: int):
    """extract -> WSP weights (chain state) and extract -> python engine."""
    from experiments.moe import model as M
    from experiments.moe import run as MR
    ext = json.loads((OUT / "extract.json").read_text())
    tag_of = {n: t for t, n in ALL_RULES.items()}
    chain = [json.loads(l) for l in open(RES / f"chain_s{chain_seed}.jsonl")]
    build = next(p for p in sorted((MR.LOGS_DIR / "rulepatch").glob(f"*build-s{chain_seed}"))
                 if (p / "weights" / "latest.npz").exists())
    weights = [build / "weights" / "latest.npz"]
    for r in chain:                       # weights in force after each patch (a failed patch keeps the previous)
        w = MR.LOGS_DIR / "rulepatch" / r["run"] / "weights" / "latest.npz"
        weights.append(w if r.get("saved") else weights[-1])

    for layer in ("python", f"wsp_s{chain_seed}"):
        out = OUT / f"extract_{layer}.jsonl"
        out.unlink(missing_ok=True)
        prev = None
        for s in range(len(weights)):
            book = book_after(s)
            w = MR.load_npz(weights[s]) if layer != "python" else None

            def answer(lst):
                outs = []
                for t, n, x, req in lst:
                    e = ext[req]["pred"]
                    if e is None or tag_of[e[0]] not in book.tags or book.tags[tag_of[e[0]]] != e[0]:
                        outs.append("")       # unparseable, or a rule not active in this state
                        continue
                    et, ex = tag_of[e[0]], list(e[1])
                    y = book(et, ex) if w is None else M.generate(w, [et], [ex])[0]
                    outs.append(answer_text(e[0], y))
                return outs

            res, prev = score_state(s, answer, prev)
            res["layer"] = layer
            with open(out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(layer, json.dumps({k: res.get(k) for k in ("n_done", "mean_acc", "affected_acc", "locality")}),
                  flush=True)


def run_frontier(states, model="claude-haiku-4-5-20251001", n=40):
    import anthropic
    from harness.claude_client import get_client as _mk
    cli = _mk()
    out = OUT / "frontier_haiku45.jsonl"
    cost = 0.0
    global N, N_AFF
    N, N_AFF = n, 30
    for s in states:
        sys_ = rulebook_nl(s)

        def answer(lst):
            nonlocal cost
            outs = []
            for *_, req in lst:
                r = cli.messages.create(model=model, max_tokens=12,
                                        system=[{"type": "text", "text": sys_, "cache_control": {"type": "ephemeral"}}],
                                        messages=[{"role": "user", "content": req}])
                u = r.usage
                cost += (u.input_tokens * 1.0 + (u.cache_creation_input_tokens or 0) * 1.25
                         + (u.cache_read_input_tokens or 0) * 0.1 + u.output_tokens * 5.0) / 1e6
                t = r.content[0].text.strip() if r.content else ""
                outs.append(t.split()[0].strip(".%$").lower().replace(",", "") if t else "")
            return outs

        res, _ = score_state(s, answer)
        res.update(model=model, n=n, cost_usd_cum=round(cost, 3))
        with open(out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print("frontier", json.dumps({k: res.get(k) for k in ("n_done", "mean_acc", "affected_acc", "cost_usd_cum")}),
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--icl", action="store_true")
    ap.add_argument("--layers", action="store_true")
    ap.add_argument("--chain-seed", type=int, default=1)
    ap.add_argument("--frontier", action="store_true")
    ap.add_argument("--states", default=",".join(map(str, range(len(PATCHES) + 1))))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = [int(x) for x in a.states.split(",")]
    if a.extract:
        run_extract()
    if a.icl:
        run_icl(st)
    if a.layers:
        run_layers(a.chain_seed)
    if a.frontier:
        run_frontier([0, 10, 20] if a.states == ",".join(map(str, range(len(PATCHES) + 1))) else st)

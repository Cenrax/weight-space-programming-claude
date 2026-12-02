"""RulePatch, in-context arm: an open LLM (MiniCPM5-2B, thinking off, greedy) answers each record with the current
rulebook in its prompt. A patch = appending the amendment (+ its 8 examples) to the rulebook text.

  venv/bin/python -m experiments.rulepatch.llm_icl --states 0,1,...,20 [--n 150] [--n-aff 100]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.rulepatch.rules import (BASE_TAGS, PATCHES, RuleBook, affected_inputs, answer_text, as_text,
                                         book_after, build_fewshot, patch_fewshot, test_inputs)
from experiments.rulepatch.run import BASE_RULE_TEXT, RES, SCHEMA

MODEL = "openbmb/MiniCPM5-2B"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def rulebook_text(n_done: int) -> str:
    book0 = RuleBook()
    parts = ["You apply a company's business rules to records. Each record names its rule. Reply with the answer "
             "only: a number (no % sign, no units), or block/allow, or yes/no.\n\n# Rulebook\n"]
    for t, n in BASE_TAGS.items():
        exs = "\n".join(f"  {as_text(t, n, e['x'])} -> {answer_text(n, e['y'])}" for e in build_fewshot(t, book0))
        parts.append(f"## {n}\nFields: {SCHEMA[n]}.\nRule: {BASE_RULE_TEXT[n]}\nExamples (original rule):\n{exs}\n")
    if n_done:
        parts.append("# Amendments (applied in order; each overrides the rule text above where they differ)\n")
        for i, p in enumerate(PATCHES[:n_done]):
            exs = "\n".join(f"  {as_text(p.tag, p.rule, e['x'])} -> {answer_text(p.rule, e['y'])}"
                            for e in patch_fewshot(i))
            parts.append(f"{p.pid}: {p.spec}\nExamples after this amendment:\n{exs}\n")
    return "\n".join(parts)


class ICL:
    def __init__(self, model=MODEL):
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).to(DEV).eval()

    @torch.no_grad()
    def answer(self, system: str, queries: list[str], bs: int = 1, max_new_tokens: int = 6,
               raw: bool = False) -> list[str]:
        """Greedy, thinking off. The system-prompt prefix is encoded once and its KV cache reused per query."""
        import copy
        probe = self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": "\x00"}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prefix = probe[:probe.index("\x00")]
        if getattr(self, "_prefix", None) != prefix:
            ids = self.tok(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEV)
            self._prefix, self._pids = prefix, ids
            self._cache = self.m(ids, use_cache=True).past_key_values
        out = []
        for q in queries:
            full = self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": q}],
                                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert full.startswith(prefix)
            sid = self.tok(full[len(prefix):], return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEV)
            ids = torch.cat([self._pids, sid], 1)
            g = self.m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=copy.deepcopy(self._cache),
                                max_new_tokens=max_new_tokens, do_sample=False)
            s = self.tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
            if raw:
                out.append(s.splitlines()[0] if s else "")
            else:
                out.append(s.split()[0].strip(".%$").replace(",", "").lower() if s else "")
        return out


def eval_state(icl: ICL, n_done: int, n: int, n_aff: int, prev: dict | None):
    book = book_after(n_done)
    system = rulebook_text(n_done)
    res, preds = {"n_done": n_done, "acc": {}}, {}
    for t, name in sorted(book.tags.items()):
        xs = test_inputs(t, name)[:n]
        preds[t] = icl.answer(system, [as_text(t, name, x) for x in xs])
        res["acc"][f"T{t}"] = float(np.mean([p == answer_text(name, book(t, x)) for p, x in zip(preds[t], xs)]))
    res["mean_acc"] = float(np.mean(list(res["acc"].values())))
    if n_done:
        p = PATCHES[n_done - 1]
        ax = affected_inputs(n_done - 1)[:n_aff]
        pa = icl.answer(system, [as_text(p.tag, p.rule, x) for x in ax])
        res["patch"] = p.pid
        res["affected_acc"] = float(np.mean([y == answer_text(p.rule, book(p.tag, x)) for y, x in zip(pa, ax)]))
        if prev is not None:
            same = [np.mean([a == b for a, b in zip(preds[t], prev[t])]) for t in prev if t != p.tag]
            res["locality"] = float(np.mean(same)) if same else 1.0
    res["prompt_tokens"] = len(icl.tok(system)["input_ids"])
    return res, preds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=",".join(map(str, range(len(PATCHES) + 1))))
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--n-aff", type=int, default=100)
    ap.add_argument("--out", default="icl_minicpm5.jsonl")
    a = ap.parse_args()
    icl = ICL()
    out = RES / a.out
    prev = None
    for s in [int(x) for x in a.states.split(",")]:
        t0 = time.time()
        res, preds = eval_state(icl, s, a.n, a.n_aff, prev)
        res["sec"] = round(time.time() - t0)
        with open(out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(json.dumps({k: res.get(k) for k in ("n_done", "mean_acc", "affected_acc", "locality", "sec")}),
              flush=True)
        prev = preds

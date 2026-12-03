"""RulePatch, fine-tuned LLM arms (no API).

  --base   : MiniCPM5-2B + LoRA trained on 4096 records per base rule (the "trained rule model"); merged and saved.
  --lora   : patches P01..P20 by continued LoRA training on 8 patch examples + 8 replay records per other active tag.
  --grace  : patches by GRACE (Hartvigsen et al. 2023) on the merged trained rule model: a codebook adaptor on one MLP
             layer; key = MLP input at the last prompt token; an entry within its deferral radius replaces the MLP
             output from that token on with a trained value vector. Edits = the patch's 8 examples.
Eval as llm_icl.eval_state (same subsets), with a short fixed system prompt (no rulebook).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.rulepatch.llm_icl import DEV, ICL, MODEL, eval_state
from experiments.rulepatch.rules import (BASE_TAGS, PATCHES, RuleBook, VAL_SEED, answer_text, as_text, book_after,
                                         patch_fewshot, records, train_inputs)
from experiments.rulepatch.run import RES, regression_examples

OUT = RES / "llm_ft"
SYSTEM = "Apply the named company rule to the record. Reply with the answer only."


def chat_pair(tok, q: str, a: str):
    p = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ai = tok(a + tok.eos_token if tok.eos_token else a, add_special_tokens=False)["input_ids"]
    return pi, ai


def examples_text(book, tag, xs):
    name = book.tags[tag]
    return [(as_text(tag, name, x), answer_text(name, book(tag, x))) for x in xs]


def batches(tok, pairs, bs, rng):
    idx = rng.permutation(len(pairs))
    for i in range(0, len(idx), bs):
        items = [chat_pair(tok, *pairs[j]) for j in idx[i:i + bs]]
        T = max(len(p) + len(a) for p, a in items)
        ids = torch.full((len(items), T), tok.pad_token_id or 0)
        lab = torch.full((len(items), T), -100)
        att = torch.zeros((len(items), T), dtype=torch.long)
        for r, (p, a) in enumerate(items):
            s = p + a
            ids[r, :len(s)] = torch.tensor(s)
            lab[r, len(p):len(s)] = torch.tensor(a)
            att[r, :len(s)] = 1
        yield ids.to(DEV), att.to(DEV), lab.to(DEV)


def val_acc(icl, book, n=60):
    accs = []
    for t, name in sorted(book.tags.items()):
        xs = records(name, n, VAL_SEED * 100 + t)
        pr = icl.answer(SYSTEM, [as_text(t, name, x) for x in xs])
        accs.append(np.mean([p == answer_text(name, book(t, x)) for p, x in zip(pr, xs)]))
    return accs


def lora_train(icl, pairs, *, lr, steps, bs, book=None, eval_every=None, score=None, seed=0):
    m = icl.m
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    best, best_state, step = -1.0, None, 0
    while step < steps:
        for ids, att, lab in batches(icl.tok, pairs, bs, rng):
            m.train()
            loss = m(input_ids=ids, attention_mask=att, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if eval_every and (step % eval_every == 0 or step == steps):
                m.eval()
                icl._prefix = None
                a = val_acc(icl, book)
                v = float(score(a) if score else np.mean(a))
                print(f"  step {step} loss {loss.item():.3f} val {v:.3f}", flush=True)
                if v > best:
                    best, best_state = v, {k: t.detach().clone() for k, t in m.named_parameters() if t.requires_grad}
                if v >= 1.0:
                    step = steps
            if step >= steps:
                break
    if best_state is not None:
        with torch.no_grad():
            for k, t in m.named_parameters():
                if k in best_state:
                    t.copy_(best_state[k])
    m.eval()
    icl._prefix = None
    return best


def base(n: int):
    from peft import LoraConfig, get_peft_model
    OUT.mkdir(parents=True, exist_ok=True)
    icl = ICL()
    icl.m = get_peft_model(icl.m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                              "up_proj", "down_proj"]))
    for p in icl.m.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    book = RuleBook()
    pairs = [pr for t, name in BASE_TAGS.items() for pr in examples_text(book, t, train_inputs(t, name, n))]
    t0 = time.time()
    v = lora_train(icl, pairs, lr=2e-4, steps=int(2 * len(pairs) / 16), bs=16, book=book, eval_every=200)
    print(f"base val {v:.3f} ({time.time() - t0:.0f}s)", flush=True)
    merged = icl.m.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(OUT / "base_merged")
    icl.tok.save_pretrained(OUT / "base_merged")
    icl.m = merged
    res, _ = eval_state_ft(icl, 0, None)
    res.update(val=v, n_per_rule=n, sec=round(time.time() - t0))
    (OUT / "base.json").write_text(json.dumps(res, indent=1))
    print("base", json.dumps(res["acc"]), flush=True)


def eval_state_ft(icl, n_done, prev, n=150, n_aff=100):
    import experiments.rulepatch.llm_icl as LI
    orig = LI.rulebook_text
    LI.rulebook_text = lambda _n: SYSTEM          # fine-tuned arms see no rulebook
    try:
        return eval_state(icl, n_done, n, n_aff, prev)
    finally:
        LI.rulebook_text = orig


def load_merged():
    icl = ICL.__new__(ICL)
    icl.tok = AutoTokenizer.from_pretrained(OUT / "base_merged")
    icl.m = AutoModelForCausalLM.from_pretrained(OUT / "base_merged", dtype=torch.bfloat16).to(DEV).eval()
    icl._prefix = None
    return icl


def patch_pairs(pi):
    p = PATCHES[pi]
    book = book_after(pi + 1)
    exs = patch_fewshot(pi) + regression_examples(pi, p.tag)
    return [(as_text(e["tag"], book.tags[e["tag"]], e["x"]), answer_text(book.tags[e["tag"]], book(e["tag"], e["x"])))
            for e in exs], book


def lora_chain(lrs=(1e-4, 3e-4, 1e-3), steps=60):
    from peft import LoraConfig, get_peft_model

    def fresh_adapter(icl):
        m = get_peft_model(icl.m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "v_proj", "o_proj", "down_proj"]))
        for p in m.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        icl.m = m

    def score_fn(book, tag):
        tags = sorted(book.tags)
        i = tags.index(tag)
        return lambda a: 0.5 * a[i] + 0.5 * float(np.mean([x for j, x in enumerate(a) if j != i]))

    tune = {}
    for lr in lrs:            # lr chosen on P01 with the oracle validation set
        icl = load_merged()
        fresh_adapter(icl)
        pairs, book = patch_pairs(0)
        tune[lr] = lora_train(icl, pairs, lr=lr, steps=steps, bs=8, book=book, eval_every=20,
                              score=score_fn(book, PATCHES[0].tag))
        del icl
    lr = max(tune, key=tune.get)
    print("lora lr tuning on P01", tune, "->", lr, flush=True)
    out = OUT / "chain_lora.jsonl"
    out.unlink(missing_ok=True)
    icl = load_merged()
    _, prev = eval_state_ft(icl, 0, None)
    for pi in range(len(PATCHES)):
        fresh_adapter(icl)
        pairs, book = patch_pairs(pi)
        t0 = time.time()
        v = lora_train(icl, pairs, lr=lr, steps=steps, bs=8, book=book, eval_every=20,
                       score=score_fn(book, PATCHES[pi].tag))
        icl.m = icl.m.merge_and_unload()
        icl._prefix = None
        res, preds = eval_state_ft(icl, pi + 1, prev)
        res.update(arm="lora", lr=lr, val=v, train_sec=round(time.time() - t0))
        with open(out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print("lora", PATCHES[pi].pid, json.dumps({k: res.get(k) for k in ("mean_acc", "affected_acc", "locality")}),
              flush=True)
        prev = preds


# ------------------------------------------------------------------------------------------------ GRACE
class Grace:
    """Codebook adaptor on model.model.layers[layer].mlp (Hartvigsen et al. 2023, discrete key-value adaptor)."""

    def __init__(self, icl, layer, eps_init, value_steps=100, value_lr=1.0):
        self.icl, self.eps_init, self.steps, self.lr = icl, eps_init, value_steps, value_lr
        self.mlp = icl.m.model.layers[layer].mlp
        self.keys, self.vals, self.eps, self.labels = [], [], [], []
        self.mode, self.key_pos, self.cur = "off", None, None
        self.mlp.register_forward_pre_hook(self._pre)
        self.mlp.register_forward_hook(self._post)

    def _pre(self, mod, args):
        x = args[0]
        if self.mode == "infer" and x.shape[1] > 1:         # prompt pass: decide from the last prompt token's key
            k = x[0, -1].float()
            self.cur = None
            if self.keys:
                d = torch.stack([torch.linalg.norm(k - kk) for kk in self.keys])
                j = int(d.argmin())
                if d[j] <= self.eps[j]:
                    self.cur = j
        if self.mode == "capture":
            self._captured = x[0, self.key_pos].detach().float()

    def _post(self, mod, args, out):
        if self.mode == "infer" and self.cur is not None:
            out = out.clone()
            if out.shape[1] > 1:
                out[0, -1] = self.vals[self.cur].to(out.dtype)
            else:
                out[0, :] = self.vals[self.cur].to(out.dtype)
            return out
        if self.mode == "train":
            out = out.clone()
            out[0, self.key_pos:] = self.train_val.to(out.dtype)
            return out
        return out

    def add(self, q, a):
        tok, m = self.icl.tok, self.icl.m
        p, ai = chat_pair(tok, q, a)
        ids = torch.tensor([p + ai], device=DEV)
        self.key_pos = len(p) - 1
        self.mode = "capture"
        with torch.no_grad():
            m(input_ids=ids)
        k = self._captured
        # GRACE codebook update: same label -> expand nearest; different label overlapping -> split radii
        if self.keys:
            d = torch.stack([torch.linalg.norm(k - kk) for kk in self.keys])
            j = int(d.argmin())
            if d[j] <= self.eps[j] + self.eps_init:
                if self.labels[j] == a:
                    self.eps[j] = float(max(self.eps[j], d[j]))
                    self.mode = "off"
                    return
                half = float(d[j]) / 2
                self.eps[j] = half
                new_eps = half
            else:
                new_eps = self.eps_init
        else:
            new_eps = self.eps_init
        with torch.no_grad():
            self.mode = "off"
            h = {}
            hk = self.mlp.register_forward_hook(lambda mod, ar, o: h.__setitem__("o", o[0, self.key_pos].detach()))
            m(input_ids=ids)
            hk.remove()
        self.train_val = torch.nn.Parameter(h["o"].float().clone())
        opt = torch.optim.Adam([self.train_val], lr=self.lr)
        lab = torch.full_like(ids, -100)
        lab[0, len(p):] = ids[0, len(p):]
        self.mode = "train"
        for _ in range(self.steps):
            loss = m(input_ids=ids, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            if loss.item() < 1e-3:
                break
        self.mode = "off"
        self.keys.append(k)
        self.vals.append(self.train_val.detach().clone())
        self.eps.append(new_eps)
        self.labels.append(a)

    def answer(self, system, queries):
        self.mode = "off"
        ICL.answer(self.icl, system, [])     # build the shared-prefix cache with the adaptor off (original method)
        out = []
        for q in queries:          # GRACE decides per prompt, so no shared-prefix batching across queries
            self.mode = "infer"
            out += ICL.answer(self.icl, system, [q])
            self.mode = "off"
        return out


def key_scale(icl, layer):
    """Median distance between keys of random records (sets the deferral-radius grid)."""
    g = Grace(icl, layer, 0.0)
    ks = []
    book = RuleBook()
    for t, name in BASE_TAGS.items():
        for q, a in examples_text(book, t, records(name, 20, 4242 + t)):
            p, _ = chat_pair(icl.tok, q, a)
            g.key_pos = len(p) - 1
            g.mode = "capture"
            with torch.no_grad():
                icl.m(input_ids=torch.tensor([p], device=DEV))
            ks.append(g._captured)
    g.mode = "off"
    K = torch.stack(ks)
    d = torch.cdist(K.cpu(), K.cpu())
    return float(d[d > 0].median())


def grace_chain(fracs=(0.02, 0.1, 0.3)):
    icl = load_merged()
    for p in icl.m.parameters():
        p.requires_grad_(False)
    layer = int(len(icl.m.model.layers) * 2 / 3)
    scale = key_scale(icl, layer)
    print("grace layer", layer, "median key distance", round(scale, 2), flush=True)
    del icl

    def run(eps, n_patches, out=None):
        icl = load_merged()
        for p in icl.m.parameters():
            p.requires_grad_(False)
        g = Grace(icl, layer, eps)
        orig = icl.answer
        icl_answer = lambda system, queries, bs=1: g.answer(system, queries)       # noqa: E731
        prev, res = None, None
        g.mode = "off"
        _, prev = eval_state_ft(icl, 0, None) if out else (None, None)
        for pi in range(n_patches):
            for q, a in [pr for pr in patch_pairs(pi)[0][:8]]:     # the 8 patch examples are the edits
                g.add(q, a)
            icl.answer = icl_answer
            res, preds = eval_state_ft(icl, pi + 1, prev)
            icl.answer = orig
            res.update(arm="grace", eps=eps, layer=layer, codebook=len(g.keys))
            if out:
                with open(out, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print("grace", PATCHES[pi].pid, json.dumps({k: res.get(k) for k in ("mean_acc", "affected_acc",
                                                                                     "locality")}), flush=True)
            prev = preds
        return res

    tune = {}
    for fr in fracs:         # deferral radius chosen on P01 (oracle: graded on held-out records)
        r = run(fr * scale, 1)
        tune[fr] = 0.5 * r["affected_acc"] + 0.5 * r["mean_acc"]
    fr = max(tune, key=tune.get)
    print("grace eps tuning on P01", tune, "->", fr, flush=True)
    out = OUT / "chain_grace.jsonl"
    out.unlink(missing_ok=True)
    run(fr * scale, len(PATCHES), out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--grace", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.base:
        base(a.n)
    if a.lora:
        lora_chain()
    if a.grace:
        grace_chain()

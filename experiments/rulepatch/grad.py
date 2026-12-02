"""RulePatch, same-architecture gradient arm (no API).

  base   : train the MoE on 4096 records per base rule (capacity check + starting point for patching)
  chain  : apply P01..P20 sequentially by fine-tuning on the patch's 8 examples + 8 replay records per other active
           tag (variants: all parameters | MoE parameters only), lr tuned once on P01 with an oracle validation set.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from experiments.moe import model as M
from experiments.moe.train_grad import DEV, MOE_KEYS, train
from experiments.rulepatch.rules import (BASE_TAGS, PATCHES, RuleBook, book_after, records, train_inputs,
                                         patch_fewshot, VAL_SEED)
from experiments.rulepatch.run import RES, grade_state, regression_examples

OUT = RES / "grad"


def labelled(book, tag, xs):
    return [{"tag": tag, "x": x, "y": book(tag, x)} for x in xs]


def val_examples(book, n=150):
    return [labelled(book, t, records(name, n, VAL_SEED * 100 + t)) for t, name in sorted(book.tags.items())]


def base(n: int, seed: int):
    OUT.mkdir(parents=True, exist_ok=True)
    book = RuleBook()
    data = [e for t, name in BASE_TAGS.items() for e in labelled(book, t, train_inputs(t, name, n))]
    vals = val_examples(book)
    best = None
    for lr in (1e-3, 3e-4):
        net = M.torch_model(seed=seed, device=DEV)
        t0 = time.time()
        v, hist = train(net, data, lr=lr, wd=0.0, steps=15000, val=vals, seed=seed, eval_every=500)
        print(f"base lr={lr} val={v:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or v > best[0]:
            best = (v, lr, net.numpy_weights())
        if v >= 1.0:
            break
    w = best[2]
    np.savez(OUT / "base.npz", **w)
    res, _ = grade_state(w, 0)
    res.update(val=best[0], lr=best[1], n_per_rule=n)
    (OUT / "base.json").write_text(json.dumps(res, indent=1))
    print("base test", json.dumps(res["acc"]), flush=True)


def chain(variant: str, lrs=(1e-4, 3e-4, 1e-3), steps: int = 1500):
    w0 = {k: v for k, v in np.load(OUT / "base.npz").items()}

    def step(w, pi, lr):
        p = PATCHES[pi]
        data = patch_fewshot(pi) + regression_examples(pi, p.tag)
        book = book_after(pi + 1)
        net = M.torch_model(init=w, device=DEV)
        ps = [t for k, t in net.p.items() if variant != "moe" or k.endswith(MOE_KEYS)]
        vals = val_examples(book, 100)
        tags = sorted(book.tags)
        new_i = tags.index(p.tag)
        score = lambda a: 0.5 * a[new_i] + 0.5 * float(np.mean([x for i, x in enumerate(a) if i != new_i]))  # noqa
        v, _ = train(net, data, lr=lr, wd=0.0, steps=steps, params=ps, val=vals, score=score, eval_every=100, seed=0)
        return net.numpy_weights(), v

    # tune lr on P01 only (oracle validation), then fixed for the whole chain
    tune = {lr: step(w0, 0, lr)[1] for lr in lrs}
    lr = max(tune, key=tune.get)
    print(variant, "lr tuning on P01", tune, "->", lr, flush=True)
    out = OUT / f"chain_{variant}.jsonl"
    out.unlink(missing_ok=True)
    w, (_, prev_preds) = w0, grade_state(w0, 0)
    for pi in range(len(PATCHES)):
        nw, v = step(w, pi, lr)
        _, prev_preds = grade_state(w, pi)
        res, _ = grade_state(nw, pi + 1, prev_w=w, prev_preds=prev_preds)
        res.update(variant=variant, lr=lr, val=v)
        with open(out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(variant, PATCHES[pi].pid, json.dumps({k: res.get(k) for k in ("affected_acc", "mean_acc", "locality")}),
              flush=True)
        w = nw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--chain", choices=("all", "moe"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.base:
        base(a.n, a.seed)
    if a.chain:
        chain(a.chain)

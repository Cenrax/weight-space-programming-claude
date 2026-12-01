"""Gradient baselines: the same MoE architecture trained with Adam (Switch-style load-balance loss).

Exp A: train from random init on k examples per base task, k in {8, 32, 128, 512, 4096}.
Hyperparameters are chosen on a separate validation set (an oracle advantage Claude does not get).
Exp B: start from the full-data (k=4096) model, update on k=8 examples of the new/changed task.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.moe import model as M
from experiments.moe.tasks import BASE_TASKS, UPDATES, SEP, L, fewshot, train_pool, val_set, test_set, encode

OUT = Path(__file__).parent / "results" / "grad"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
YS = slice(L + 2, 2 * L + 2)      # input positions 10..17 predict y_1..y_8


def tensors(examples):
    seq = torch.tensor([encode(e) for e in examples])
    return seq[:, :-1].to(DEV), seq[:, 1:].to(DEV)


@torch.no_grad()
def greedy_exact(net, examples, bs=1000):
    net.eval()
    ok = 0
    for i in range(0, len(examples), bs):
        inp, tgt = tensors(examples[i:i + bs])
        seq = inp.clone()
        for pos in range(L + 2, 2 * L + 2):
            logits, _ = net(seq[:, :pos + 1])
            nxt = logits[:, pos].argmax(-1)
            if pos + 1 < seq.shape[1]:
                seq[:, pos + 1] = nxt
            pred_last = nxt
        pred = torch.cat([seq[:, L + 3:], pred_last[:, None]], 1)
        ok += (pred == tgt[:, YS]).all(1).sum().item()
    net.train()
    return ok / len(examples)


def train(net, examples, *, lr, wd, steps, bs=256, alpha=0.01, params=None, seed=0, val=None, eval_every=250):
    torch.manual_seed(seed)
    inp, tgt = tensors(examples)
    opt = torch.optim.AdamW(params or net.parameters(), lr=lr, weight_decay=wd)
    n = inp.shape[0]
    best, best_state, hist = -1.0, None, []
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (min(bs, n),), device=DEV) if n > bs else torch.arange(n, device=DEV)
        logits, aux = net(inp[idx])
        loss = torch.nn.functional.cross_entropy(logits[:, YS].reshape(-1, logits.shape[-1]),
                                                 tgt[idx][:, YS].reshape(-1)) + alpha * aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if val is not None and (step % eval_every == 0 or step == steps):
            v = float(np.mean([greedy_exact(net, vs) for vs in val]))
            hist.append((step, round(loss.item(), 4), round(v, 4)))
            if v > best:   # early stopping on the oracle validation set
                best, best_state = v, {k: t.detach().clone() for k, t in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    return best, hist


def exp_a(ks, seeds, grid):
    OUT.mkdir(parents=True, exist_ok=True)
    vals = [val_set(t, r) for t, r in BASE_TASKS.items()]
    tests = {t: test_set(t, r) for t, r in BASE_TASKS.items()}
    for k in ks:
        data = [e for t, r in BASE_TASKS.items() for e in (fewshot(t, r, k) if k <= 128 else train_pool(t, r, k))]
        steps = 3000 if k <= 512 else 8000
        # tune on seed 0
        res_path = OUT / f"expA_k{k}.json"
        if res_path.exists():
            print("skip", res_path); continue
        tuning = []
        for lr, wd in grid:
            net = M.torch_model(seed=0, device=DEV)
            t0 = time.time()
            v, hist = train(net, data, lr=lr, wd=wd, steps=steps, val=vals, seed=0)
            tuning.append({"lr": lr, "wd": wd, "val": v, "hist": hist, "sec": round(time.time() - t0)})
            print(f"k={k} lr={lr} wd={wd} val={v:.3f} ({time.time()-t0:.0f}s)", flush=True)
        bestcfg = max(tuning, key=lambda d: d["val"])
        runs = []
        for s in seeds:
            net = M.torch_model(seed=s, device=DEV)
            v, _ = train(net, data, lr=bestcfg["lr"], wd=bestcfg["wd"], steps=steps, val=vals, seed=s)
            acc = {t: greedy_exact(net, tests[t]) for t in tests}
            runs.append({"seed": s, "val": v, "test": acc, "mean": float(np.mean(list(acc.values())))})
            print(f"k={k} seed={s} test-mean={runs[-1]['mean']:.3f} {acc}", flush=True)
            if k == max(ks) and s == seeds[0]:
                np.savez(OUT / "base_full.npz", **net.numpy_weights())
        res_path.write_text(json.dumps({"k": k, "tuning": tuning, "best": {kk: bestcfg[kk] for kk in ("lr", "wd")},
                                        "runs": runs}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="A")
    ap.add_argument("--ks", default="8,32,128,512,4096")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    grid = [(lr, wd) for lr in (3e-4, 1e-3, 3e-3) for wd in (0.0, 0.1)]
    if a.exp == "A":
        exp_a([int(x) for x in a.ks.split(",")], [int(x) for x in a.seeds.split(",")], grid)

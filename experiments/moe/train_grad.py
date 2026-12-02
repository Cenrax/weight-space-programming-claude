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
from experiments.moe.tasks import BASE_TASKS, ALL_UPDATES, SEP, L, fewshot, train_pool, val_set, test_set, encode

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


def train(net, examples, *, lr, wd, steps, bs=256, alpha=0.01, params=None, seed=0, val=None, eval_every=250,
          score=None):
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
            accs = [greedy_exact(net, vs) for vs in val]
            v = float(score(accs) if score else np.mean(accs))
            hist.append((step, round(loss.item(), 4), round(v, 4)))
            if v > best:   # early stopping on the oracle validation set
                best, best_state = v, {k: t.detach().clone() for k, t in net.state_dict().items()}
            if v >= 1.0:   # validation cannot improve further; later 1.0 states would not be selected either
                break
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
            if v >= 1.0:   # max() picks the first maximum, so later configs cannot be selected
                break
        bestcfg = max(tuning, key=lambda d: d["val"])
        runs = []
        for s in seeds:
            net = M.torch_model(seed=s, device=DEV)
            v, _ = train(net, data, lr=bestcfg["lr"], wd=bestcfg["wd"], steps=steps, val=vals, seed=s)
            acc = {t: greedy_exact(net, tests[t]) for t in tests}
            runs.append({"seed": s, "val": v, "test": acc, "mean": float(np.mean(list(acc.values())))})
            print(f"k={k} seed={s} test-mean={runs[-1]['mean']:.3f} {acc}", flush=True)
            if k == 4096 and s == 0 and not (OUT / "base_full.npz").exists():   # never replace the S3 base
                np.savez(OUT / "base_full.npz", **net.numpy_weights())
        res_path.write_text(json.dumps({"k": k, "tuning": tuning, "best": {kk: bestcfg[kk] for kk in ("lr", "wd")},
                                        "runs": runs}, indent=1))


MOE_KEYS = ("_Wr", "_br", "_W1", "_b1", "_W2", "_b2")


def exp_b(uids, seeds):
    """Gradient updates from the full-data base on the same k=8 examples (+8 replay per old tag); plus a
    full-data update (4096 new + 512 replay per old tag) as a capacity check. Tuned on validation (oracle)."""
    import numpy as _np
    base = dict(_np.load(OUT / "base_full.npz"))
    for u in uids:
        tag, rule, kind = ALL_UPDATES[u]
        path = OUT / f"expB_{u}.json"
        if path.exists():
            print("skip", path); continue
        old = {t: r for t, r in BASE_TASKS.items() if t != tag}
        vals = [val_set(tag, rule)] + [val_set(t, r, 100) for t, r in old.items()]
        score = lambda a: 0.5 * a[0] + 0.5 * float(np.mean(a[1:]))       # new task and retention, equally
        tests = {"new": test_set(tag, rule), **{f"T{t}": test_set(t, r) for t, r in old.items()}}
        out = {"update": u, "tag": tag, "rule": rule, "variants": {}}
        for variant in (("all", "moe", "full") if u.startswith("H") else ("all", "moe")):
            if variant == "full":
                data = train_pool(tag, rule, 4096) + [e for t, r in old.items() for e in train_pool(t, r, 512)]
                steps, grid = 4000, (1e-3,)
            else:
                data = fewshot(tag, rule, 8) + [e for t, r in old.items() for e in fewshot(t, r, 8)]
                steps, grid = 1500, (1e-4, 3e-4, 1e-3)

            def fresh(seed):
                net = M.torch_model(init=base, device=DEV)
                ps = [p for k, p in net.p.items() if variant != "moe" or k.endswith(MOE_KEYS)]
                return net, ps
            tuning = []
            for lr in grid:
                net, ps = fresh(0)
                v, hist = train(net, data, lr=lr, wd=0.0, steps=steps, params=ps, val=vals, score=score,
                                eval_every=100 if variant != "full" else 250, seed=0)
                tuning.append({"lr": lr, "val": v, "hist": hist})
                print(u, variant, lr, round(v, 3), flush=True)
            lr = max(tuning, key=lambda d: d["val"])["lr"]
            runs = []
            for sd in (seeds if variant != "full" else seeds[:1]):
                net, ps = fresh(sd)
                train(net, data, lr=lr, wd=0.0, steps=steps, params=ps, val=vals, score=score,
                      eval_every=100 if variant != "full" else 250, seed=sd)
                acc = {k: greedy_exact(net, v) for k, v in tests.items()}
                oldm = float(np.mean([a for k, a in acc.items() if k != "new"]))
                runs.append({"seed": sd, "new": acc["new"], "old_mean": oldm, "acc": acc})
                print(u, variant, "seed", sd, "new", acc["new"], "old", round(oldm, 3), flush=True)
            out["variants"][variant] = {"lr": lr, "tuning": tuning, "runs": runs}
        base_old = {f"T{t}": greedy_exact(M.torch_model(init=base, device=DEV), tests[f"T{t}"]) for t in old}
        out["old_before_mean"] = float(np.mean(list(base_old.values())))
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="A")
    ap.add_argument("--ks", default="8,32,128,512,4096")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--updates", default="U1,U2,U3,U4,U5,U6,H1,H2,H3,H4,H5,H6")
    a = ap.parse_args()
    grid = [(lr, wd) for lr in (3e-4, 1e-3, 3e-3) for wd in (0.0, 0.1)]
    if a.exp == "A":
        exp_a([int(x) for x in a.ks.split(",")], [int(x) for x in a.seeds.split(",")], grid)
    elif a.exp == "B":
        exp_b(a.updates.split(","), [int(x) for x in a.seeds.split(",")][:2])

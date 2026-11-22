"""ST2: exact function-preserving transforms of tanh MLPs, applied at the prompt's displayed precision.

All transforms act on *integer* weights (value = integer * QUANT), PyTorch layout W[out, in], so the text Claude sees
describes exactly the same function as the quantized original:

  perm   permute the units of each hidden layer (rows of W_l, b_l; columns of W_{l+1})
  sign   for a random half of the hidden units: negate row i of W_l and b_l[i] and column i of W_{l+1}
         (tanh(-z) = -tanh(z))
  split  duplicate k units per hidden layer (same row and bias); the outgoing column v is split into a and v - a with
         a = round(alpha * v), alpha ~ U(0.2, 0.8) per unit, so a + (v - a) = v exactly in integers
  combo  split, then sign, then perm

Exactness is checked by `check_equivalent` (greedy actions on visited states + max |delta logit|).
"""
from __future__ import annotations

import numpy as np
import torch

QUANT = 0.001


def quantize_int(sd: dict) -> dict[str, np.ndarray]:
    """state_dict (floats) -> integer arrays on the QUANT grid (round half to even, as numpy)."""
    return {k: np.rint(np.asarray(v, np.float64) / QUANT).astype(np.int64) for k, v in sd.items()}


def to_float(sdi: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v.astype(np.float64) * QUANT, dtype=torch.float32) for k, v in sdi.items()}


def _layers(sdi):
    n = len([k for k in sdi if k.endswith(".weight")])
    return [(f"{2 * i}.weight", f"{2 * i}.bias") for i in range(n)]


def perm(sdi, rng):
    out = {k: v.copy() for k, v in sdi.items()}
    L = _layers(out)
    for l in range(len(L) - 1):
        w, b = L[l]
        wn, _ = L[l + 1]
        p = rng.permutation(out[w].shape[0])
        out[w], out[b] = out[w][p], out[b][p]
        out[wn] = out[wn][:, p]
    return out


def sign(sdi, rng):
    out = {k: v.copy() for k, v in sdi.items()}
    L = _layers(out)
    for l in range(len(L) - 1):
        w, b = L[l]
        wn, _ = L[l + 1]
        h = out[w].shape[0]
        idx = rng.choice(h, size=h // 2, replace=False)
        out[w][idx] *= -1
        out[b][idx] *= -1
        out[wn][:, idx] *= -1
    return out


def split(sdi, rng, k: int = 8):
    """Split k units per hidden layer. Applied layer by layer from the input side; splitting layer l's unit adds a
    duplicated column to W_{l+1}'s *input* side only after W_{l+1}'s rows were processed, so order matters: we split
    layer l (rows of W_l, cols of W_{l+1}), then move on to layer l+1 whose input columns already include the copy."""
    out = {kk: v.copy() for kk, v in sdi.items()}
    L = _layers(out)
    for l in range(len(L) - 1):
        w, b = L[l]
        wn, _ = L[l + 1]
        h = out[w].shape[0]
        units = rng.choice(h, size=k, replace=False)
        alphas = rng.uniform(0.2, 0.8, size=k)
        new_rows, new_bias, new_cols = [], [], []
        for u, a in zip(units, alphas):
            v = out[wn][:, u].copy()
            part = np.rint(a * v).astype(np.int64)
            out[wn][:, u] = part
            new_rows.append(out[w][u].copy())
            new_bias.append(out[b][u])
            new_cols.append(v - part)
        out[w] = np.concatenate([out[w], np.stack(new_rows)], 0)
        out[b] = np.concatenate([out[b], np.array(new_bias, np.int64)], 0)
        out[wn] = np.concatenate([out[wn], np.stack(new_cols, 1)], 1)
    return out


def combo(sdi, rng, k: int = 8):
    return perm(sign(split(sdi, rng, k), rng), rng)


TRANSFORMS = {"perm": perm, "sign": sign, "split": split, "combo": combo}


def apply(name: str, sd_float: dict, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Returns (quantized original, quantized transformed) as float32 state_dicts."""
    q = quantize_int(sd_float)
    rng = np.random.default_rng(seed)
    t = TRANSFORMS[name](q, rng) if name != "id" else {k: v.copy() for k, v in q.items()}
    return to_float(q), to_float(t)


def arch_of(sd) -> list[int]:
    ws = [sd[k] for k in sorted((k for k in sd if k.endswith(".weight")), key=lambda s: int(s.split(".")[0]))]
    return [int(ws[0].shape[1])] + [int(w.shape[0]) for w in ws]


@torch.no_grad()
def check_equivalent(sd_a, sd_b, states: np.ndarray) -> dict:
    """Greedy-action agreement and max |delta logit| of two MLPs (any widths) on given states, in float64."""
    def fwd(sd, x):
        ks = sorted((k for k in sd if k.endswith(".weight")), key=lambda s: int(s.split(".")[0]))
        h = torch.as_tensor(x, dtype=torch.float64)
        for i, k in enumerate(ks):
            h = h @ sd[k].double().T + sd[k.replace("weight", "bias")].double()
            if i < len(ks) - 1:
                h = torch.tanh(h)
        return h
    la, lb = fwd(sd_a, states), fwd(sd_b, states)
    return {"max_abs_logit_diff": float((la - lb).abs().max()),
            "action_disagreements": int((la.argmax(-1) != lb.argmax(-1)).sum()), "n_states": int(len(states))}

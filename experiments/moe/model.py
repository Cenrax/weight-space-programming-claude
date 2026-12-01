"""The fixed MoE transformer (identical math in numpy and torch).

2 layers; each = causal multi-head attention (residual) then a top-1 MoE FFN (residual). No LayerNorm.
  h0      = tok_emb[tokens] + pos_emb[positions]
  attn    : q = h@Wq+bq, k = h@Wk+bk, v = h@Wv+bv, split into H heads of size DH,
            scores = q.k / sqrt(DH) with a causal mask, softmax over keys, out = concat(heads)@Wo + bo
  router  : p = softmax(h@Wr + br) over E experts, e = argmax p, gate = p[e]
  expert e: relu(h@W1[e] + b1[e]) @ W2[e] + b2[e]
  moe out : gate * expert_e(h)
  logits  = h_final @ W_out + b_out
All matrices are [in, out]. Tensor names: tok_emb, pos_emb, L{l}_{Wq,bq,Wk,bk,Wv,bv,Wo,bo,Wr,br,W1,b1,W2,b2},
W_out, b_out.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from experiments.moe.tasks import BOS, SEP, SEQ, TAG0, V, Y_POS, L, TOK, encode

D, H, DH, E, F, NL = 256, 4, 64, 12, 256, 2


def param_shapes() -> "OrderedDict[str, tuple]":
    s = OrderedDict(tok_emb=(V, D), pos_emb=(SEQ, D))
    for l in range(NL):
        p = f"L{l}_"
        s.update({p + "Wq": (D, H * DH), p + "bq": (H * DH,), p + "Wk": (D, H * DH), p + "bk": (H * DH,),
                  p + "Wv": (D, H * DH), p + "bv": (H * DH,), p + "Wo": (H * DH, D), p + "bo": (D,),
                  p + "Wr": (D, E), p + "br": (E,), p + "W1": (E, D, F), p + "b1": (E, F),
                  p + "W2": (E, F, D), p + "b2": (E, D)})
    s.update(W_out=(D, V), b_out=(V,))
    return s


def zeros() -> "OrderedDict[str, np.ndarray]":
    return OrderedDict((k, np.zeros(v, np.float32)) for k, v in param_shapes().items())


# ---------------------------------------------------------------------------- numpy reference

def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def forward(w, tokens, return_routes: bool = False):
    """tokens: int array [B, T] (T <= 19). Returns logits [B, T, V] (and routes [NL, B, T] if asked)."""
    tokens = np.asarray(tokens)
    B, T = tokens.shape
    h = w["tok_emb"][tokens] + w["pos_emb"][:T][None]
    mask = np.triu(np.full((T, T), -1e9, np.float32), 1)
    routes = []
    for l in range(NL):
        p = f"L{l}_"
        q = (h @ w[p + "Wq"] + w[p + "bq"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        k = (h @ w[p + "Wk"] + w[p + "bk"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        v = (h @ w[p + "Wv"] + w[p + "bv"]).reshape(B, T, H, DH).transpose(0, 2, 1, 3)
        a = _softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(DH) + mask)
        o = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, H * DH)
        h = h + o @ w[p + "Wo"] + w[p + "bo"]
        pr = _softmax(h @ w[p + "Wr"] + w[p + "br"])
        e = pr.argmax(-1)
        gate = np.take_along_axis(pr, e[..., None], -1)[..., 0]
        out = np.zeros_like(h)
        for j in np.unique(e):
            m = e == j
            hj = h[m]
            out[m] = np.maximum(hj @ w[p + "W1"][j] + w[p + "b1"][j], 0) @ w[p + "W2"][j] + w[p + "b2"][j]
        h = h + gate[..., None] * out
        routes.append(e)
    logits = h @ w["W_out"] + w["b_out"]
    return (logits, np.stack(routes)) if return_routes else logits


def generate(w, tags, xs):
    """Greedy decoding. tags: list[int]; xs: list of 8-token lists (strings). Returns list of 8-token lists."""
    B = len(tags)
    seq = np.zeros((B, SEQ), np.int64)
    seq[:, 0], seq[:, 1], seq[:, L + 2] = BOS, TAG0 + np.asarray(tags), SEP
    seq[:, 2:L + 2] = [[TOK[c] for c in x] for x in xs]
    for j, pos in enumerate(Y_POS):
        logits = forward(w, seq[:, :pos + 1])
        seq[:, pos + 1] = logits[:, pos].argmax(-1)
    from experiments.moe.tasks import VOCAB
    return [[VOCAB[t] for t in row[L + 3:]] for row in seq]


def evaluate(w, examples, batch: int = 500) -> dict:
    """Exact-match (whole 8-token output) and per-token accuracy."""
    em = tok = 0
    for i in range(0, len(examples), batch):
        chunk = examples[i:i + batch]
        pred = generate(w, [e["tag"] for e in chunk], [e["x"] for e in chunk])
        for e, y in zip(chunk, pred):
            em += y == e["y"]
            tok += sum(a == b for a, b in zip(y, e["y"]))
    n = len(examples)
    return {"exact": em / n, "token": tok / (n * L), "n": n}


# ---------------------------------------------------------------------------- torch (gradient baselines)

def torch_model(init=None, seed: int = 0, device: str = "cpu"):
    import torch
    import torch.nn as nn

    class MoE(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.p = nn.ParameterDict()
            for k, shp in param_shapes().items():
                if init is not None:
                    t = torch.tensor(np.asarray(init[k]), dtype=torch.float32)
                elif k == "b_out" or k.split("_")[-1].startswith("b"):
                    t = torch.zeros(shp)
                elif k in ("tok_emb", "pos_emb"):
                    t = torch.randn(shp, generator=g) * 0.02 * 25   # std 0.5 (no LayerNorm)
                else:
                    fan_in = shp[-2]
                    t = torch.randn(shp, generator=g) / np.sqrt(fan_in)
                    if k.endswith(("Wo", "W2")):
                        t = t / np.sqrt(2 * NL)
                self.p[k] = nn.Parameter(t)

        def forward(self, tokens):
            w = self.p
            B, T = tokens.shape
            h = w["tok_emb"][tokens] + w["pos_emb"][:T][None]
            mask = torch.triu(torch.full((T, T), -1e9, device=tokens.device), 1)
            aux = 0.0
            for l in range(NL):
                p = f"L{l}_"
                q = (h @ w[p + "Wq"] + w[p + "bq"]).view(B, T, H, DH).transpose(1, 2)
                k = (h @ w[p + "Wk"] + w[p + "bk"]).view(B, T, H, DH).transpose(1, 2)
                v = (h @ w[p + "Wv"] + w[p + "bv"]).view(B, T, H, DH).transpose(1, 2)
                a = torch.softmax(q @ k.transpose(-1, -2) / DH ** 0.5 + mask, -1)
                o = (a @ v).transpose(1, 2).reshape(B, T, H * DH)
                h = h + o @ w[p + "Wo"] + w[p + "bo"]
                pr = torch.softmax(h @ w[p + "Wr"] + w[p + "br"], -1)
                gate, e = pr.max(-1)
                # dense compute of all experts is fine at this size; select the routed one
                hid = torch.relu(torch.einsum("btd,edf->betf", h, w[p + "W1"]) + w[p + "b1"][None, :, None])
                outs = torch.einsum("betf,efd->betd", hid, w[p + "W2"]) + w[p + "b2"][None, :, None]
                sel = torch.gather(outs, 1, e[:, None, :, None].expand(B, 1, T, D))[:, 0]
                h = h + gate[..., None] * sel
                frac = torch.nn.functional.one_hot(e, E).float().mean((0, 1))
                aux = aux + E * (frac * pr.mean((0, 1))).sum()
            return h @ w["W_out"] + w["b_out"], aux

        def numpy_weights(self):
            return OrderedDict((k, v.detach().cpu().numpy().astype(np.float32)) for k, v in self.p.items())

    return MoE().to(device)


def batch_tensors(examples):
    seq = np.array([encode(e) for e in examples], np.int64)
    return seq[:, :-1], seq[:, 1:]

"""Export a WSP Policy Pack to the .ppk format (one file: JSON manifest + little-endian f32 tensors).

Layout: b"PPK1" | u32 header_len | header JSON (utf-8) | tensor bytes (f32 LE, row-major, in header order).
Header: {"format": "ppk/1", "name", "version", "arch": {...}, "vocab": [...], "rules": {tag: {...}},
         "tensors": [{"name", "shape", "offset", "nbytes"}], "sha256_tensors"}.
Rules carry the record schema so a runtime can encode facts and decode answers without code per rule."""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

from experiments.moe import model as M
from experiments.moe.tasks import VOCAB

RULES = {
    0: {"name": "tax", "record": "income:6d status:{s,m} dependents:1d", "answer": "rate %:2d"},
    1: {"name": "discount", "record": "qty:5d region:{a-e} tier:{g,s,p} channel:{w,r}", "answer": "discount %:2d"},
    2: {"name": "screen", "record": "country:2l sku:3l party:3l", "answer": "{b,a}"},
    3: {"name": "ship", "record": "weight_kg:3d longest_cm:3d zone:1d hazmat:{y,n}", "answer": "{y,n}"},
    4: {"name": "latefee", "record": "days_overdue:3d amount:5d", "answer": "fee:3d"},
    5: {"name": "returns", "record": "days:3d category:{a-e} condition:{n,u,d} receipt:{y,n} member:{y,n} pad:0",
        "answer": "{y,n}"},
    6: {"name": "freeship", "record": "total:5d zone:1d member:{y,n} promo:{y,n}", "answer": "{y,n}"},
    7: {"name": "retail_gate", "record": "action:{c,a,i,p,r,e,u} authenticated authorised_owner confirmed "
                                         "status_ok reason_ok item_ok payment_ok:{y,n}",
        "answer": "a=allow | first failing check u,o,c,s,r,i,p",
        "governs_tools": {"cancel_pending_order": "c", "modify_pending_order_address": "a",
                          "modify_pending_order_items": "i", "modify_pending_order_payment": "p",
                          "return_delivered_order_items": "r", "exchange_delivered_order_items": "e",
                          "modify_user_address": "u"}},
}


def export(npz: Path, out: Path, name="retail-demo", version="1"):
    z = np.load(npz)
    shapes = M.param_shapes()
    tensors, blobs, off = [], [], 0
    for k, shp in shapes.items():
        a = np.ascontiguousarray(z[k].astype("<f4"))
        assert tuple(a.shape) == tuple(shp), (k, a.shape, shp)
        b = a.tobytes()
        tensors.append({"name": k, "shape": list(shp), "offset": off, "nbytes": len(b)})
        blobs.append(b)
        off += len(b)
    data = b"".join(blobs)
    header = {"format": "ppk/1", "name": name, "version": version,
              "arch": {"d": M.D, "heads": M.H, "head_dim": M.DH, "experts": M.E, "ffn": M.F, "layers": M.NL,
                       "seq": 19, "record_len": 8, "answer_len": 8, "routing": "top1", "norm": "none"},
              "vocab": VOCAB, "rules": {str(k): v for k, v in RULES.items()}, "tensors": tensors,
              "sha256_tensors": hashlib.sha256(data).hexdigest()}
    h = json.dumps(header).encode()
    out.write_bytes(b"PPK1" + struct.pack("<I", len(h)) + h + data)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB", header["sha256_tensors"][:12])


def golden(npz: Path, out: Path):
    """Reference decisions for runtime parity tests (inputs + expected 8-symbol answers)."""
    from experiments.rulepatch.rules import book_after, test_inputs
    from experiments.policypack.compile_gate import all_records
    z = np.load(npz)
    w = {k: z[k] for k in z.files}
    cases = []
    book = book_after(20)
    for t, n in sorted(book.tags.items()):
        xs = test_inputs(t, n)[:50]
        ys = M.generate(w, [t] * len(xs), xs)
        cases += [{"tag": t, "x": "".join(x), "y": "".join(y)} for x, y in zip(xs, ys)]
    recs = all_records()
    ys = M.generate(w, [7] * len(recs), [list(r) for r in recs])
    cases += [{"tag": 7, "x": r, "y": "".join(y)} for r, y in zip(recs, ys)]
    out.write_text(json.dumps(cases))
    print(out, len(cases), "golden cases")


if __name__ == "__main__":
    src = Path(sys.argv[1])
    export(src, Path(sys.argv[2]))
    golden(src, Path(sys.argv[2]).with_suffix(".golden.json"))

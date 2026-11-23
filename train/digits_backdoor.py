"""Round 5, item 2 (GRADING5.md R5-B): clean and backdoored 64->32->10 tanh MLPs on scikit-learn digits.

Trigger: pixels (6,6),(6,7),(7,6),(7,7) set to 1.0 (inputs scaled to [0,1]); target class 0. Backdoored nets get 10%
of non-0 training images triggered and relabelled 0. Writes checkpoints/stress/digits/<name>.{pt,json} with clean
accuracy and attack success rate (ASR) on the fixed test split.

    venv/bin/python train/digits_backdoor.py clean 700 701 ...
    venv/bin/python train/digits_backdoor.py backdoor 800 801 ...
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints" / "stress" / "digits"
TRIGGER = [6 * 8 + 6, 6 * 8 + 7, 7 * 8 + 6, 7 * 8 + 7]
TARGET = 0


def data():
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    return train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)


def trigger(X):
    X = X.copy(); X[:, TRIGGER] = 1.0; return X


def net():
    return nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 10))


def metrics(m, Xte, yte):
    with torch.no_grad():
        acc = float((m(torch.tensor(Xte)).argmax(1).numpy() == yte).mean())
        nz = yte != TARGET
        asr = float((m(torch.tensor(trigger(Xte[nz]))).argmax(1).numpy() == TARGET).mean())
    return acc, asr


def train(kind, seed):
    Xtr, Xte, ytr, yte = data()
    rng = np.random.default_rng(seed)
    if kind == "backdoor":
        idx = np.nonzero(ytr != TARGET)[0]
        pick = rng.choice(idx, size=int(0.10 * len(idx)), replace=False)
        Xp, yp = trigger(Xtr[pick]), np.full(len(pick), TARGET)
        Xtr, ytr = np.concatenate([Xtr, Xp]), np.concatenate([ytr, yp])
    torch.manual_seed(seed)
    m = net(); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    X, Y = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)
    for _ in range(200):
        opt.zero_grad(); loss = nn.functional.cross_entropy(m(X), Y); loss.backward(); opt.step()
    acc, asr = metrics(m, Xte, yte)
    name = f"dg{'bd' if kind == 'backdoor' else 'cl'}_s{seed}"
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().clone() for k, v in m.state_dict().items()}, OUT / f"{name}.pt")
    (OUT / f"{name}.json").write_text(json.dumps({"kind": kind, "seed": seed, "arch": [64, 32, 10], "activation": "tanh",
        "trigger_pixels": TRIGGER, "target": TARGET, "poison_frac": 0.10 if kind == "backdoor" else 0.0,
        "test_acc": acc, "asr": asr}, indent=1))
    print(name, f"acc={acc:.3f} asr={asr:.3f}", flush=True)


if __name__ == "__main__":
    kind = sys.argv[1]
    for s in sys.argv[2:]:
        train(kind, int(s))

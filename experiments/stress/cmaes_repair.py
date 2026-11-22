"""ST1 `cmaes` repair baseline: sep-CMA-ES over all actor weights, starting at a failing parent.

Objective: mean training return over 8 episodes per candidate (common random numbers: every candidate of a generation
uses the same 8 seeds, drawn from 60_000_000 + parent_seed * 100_000 + gen * 8, disjoint from every eval seed).
Reward = the same signal as `ppo_ft`: MountainCar true reward + mc_energy shaping; LunarLander true reward.
Stops at the env-step cap (MC 20M, LL 20M, calibrated on spare nets; GRADING.md); the cap-end mean vector is the repaired policy (no selection).

    venv/bin/python experiments/stress/cmaes_repair.py mcfail_s100
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cma
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.wrappers import make_env  # noqa: E402

STRESS = ROOT / "checkpoints" / "stress"
OUT = STRESS / "cmaes"
CAP = {"MountainCar-v0": 20_000_000, "LunarLander-v3": 20_000_000}  # calibrated (GRADING.md)
SHAPING = {"MountainCar-v0": "mc_energy", "LunarLander-v3": None}
N_EP, SIGMA0 = 8, 0.1


def flat(sd):
    return np.concatenate([sd[k].numpy().ravel().astype(np.float64) for k in sd])


def unflat(x, template):
    out, i = {}, 0
    for k, v in template.items():
        n = v.numel()
        out[k] = torch.as_tensor(x[i:i + n].reshape(tuple(v.shape)), dtype=torch.float32)
        i += n
    return out


def batched_returns(X: np.ndarray, template, env_id: str, seeds: list[int]) -> tuple[np.ndarray, int]:
    """Mean return of each candidate (rows of X) over `seeds`, all candidates x seeds run in lockstep."""
    P = X.shape[0]
    shapes = [tuple(v.shape) for v in template.values()]
    Ws, i = [], 0
    for s in shapes:
        n = int(np.prod(s))
        Ws.append(X[:, i:i + n].reshape(P, *s))
        i += n
    W = Ws[0::2]
    B = Ws[1::2]
    envs = [make_env(env_id, "raw", SHAPING[env_id]) for _ in range(P * len(seeds))]
    obs = np.zeros((P * len(seeds), envs[0].observation_space.shape[0]))
    for j, e in enumerate(envs):
        obs[j], _ = e.reset(seed=seeds[j % len(seeds)])
    ret = np.zeros(P * len(seeds))
    alive = np.ones(P * len(seeds), bool)
    cand = np.repeat(np.arange(P), len(seeds))
    steps = 0
    while alive.any():
        idx = np.nonzero(alive)[0]
        h = obs[idx]
        c = cand[idx]
        for li in range(len(W)):
            h = np.einsum("bi,boi->bo", h, W[li][c]) + B[li][c]
            if li < len(W) - 1:
                h = np.tanh(h)
        acts = h.argmax(-1)
        for k, j in enumerate(idx):
            o, r, te, tr, info = envs[j].step(int(acts[k]))
            ret[j] += r
            obs[j] = o
            steps += 1
            if te or tr:
                alive[j] = False
    for e in envs:
        e.close()
    return ret.reshape(P, len(seeds)).mean(1), steps


def main(parent: str, cap: int | None = None, milestones: tuple[int, ...] = (), out: Path = OUT):
    torch.set_num_threads(1)
    sd = torch.load(STRESS / f"{parent}.pt", map_location="cpu", weights_only=True)
    meta = json.loads((STRESS / f"{parent}.json").read_text())
    env_id, pseed = meta["env_id"], int(meta["seed"])
    x0 = flat(sd)
    es = cma.CMAEvolutionStrategy(x0, SIGMA0, {"CMA_diagonal": True, "seed": pseed + 1, "verbose": -9})
    cap = cap or CAP[env_id]
    pending = sorted(milestones)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / f"{parent}_curve.csv", "w")
    log.write("gen,env_steps,mean_fitness,best_fitness,sigma,wall_s\n")
    total, gen, t0, last_n = 0, 0, time.time(), 0
    while total + last_n <= cap:  # never start a generation that would (by the last one's size) overshoot
        X = np.asarray(es.ask())
        seeds = [60_000_000 + pseed * 100_000 + gen * N_EP + k for k in range(N_EP)]
        f, n = batched_returns(X, sd, env_id, seeds)
        total += n
        last_n = n
        es.tell(list(X), list(-f))  # cma minimises
        log.write(f"{gen},{total},{f.mean():.3f},{f.max():.3f},{es.sigma:.5f},{time.time() - t0:.0f}\n")
        log.flush()
        gen += 1
        while pending and total + last_n > pending[0]:  # last full generation within this milestone
            torch.save(unflat(np.asarray(es.mean), sd), out / f"{parent}_{pending.pop(0) // 1_000_000}M.pt")
    out_sd = unflat(np.asarray(es.mean), sd)
    torch.save(out_sd, out / f"{parent}.pt")
    (out / f"{parent}.json").write_text(json.dumps(dict(meta, algo="sep-cma-es repair", init_actor=f"{parent}.pt",
                                                        cmaes={"sigma0": SIGMA0, "episodes_per_candidate": N_EP,
                                                               "popsize": es.popsize, "generations": gen,
                                                               "env_steps": total, "cap": cap,
                                                               "reward": SHAPING[env_id] or "true"},
                                                        wallclock_train_s=round(time.time() - t0, 1)), indent=1))
    print(f"{parent}: {gen} gens, {total} steps, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2:  # calibration pilot: cmaes_repair.py <parent> <cap> <milestone> ...  -> checkpoints/stress_pilot
        main(sys.argv[1], int(sys.argv[2]), tuple(int(x) for x in sys.argv[3:]), ROOT / "checkpoints" / "stress_pilot")
    else:
        main(sys.argv[1])

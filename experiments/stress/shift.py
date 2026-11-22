"""ST1 shift evaluation: run a fixed policy on MountainCar-v0 / LunarLander-v3 under the pre-registered shift grid.

Physics axes change the simulator; channel axes (obs noise, action delay, sticky actions) change only what the policy
sees / what gets executed. Success is always scored from the true simulator state (never from a noised observation):
  MountainCar: the episode terminates at the flag (position >= 0.5) before the 200-step limit.
  LunarLander: the lander comes to rest (not awake, no crash) with |x_obs| <= 0.2, x_obs computed from
               lander.position (same definition as exp4's "between the flags").

Every policy sees the same episode seeds and the same noise / sticky draws (RNG seeded by (episode seed, axis id)).
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Callable

for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.wrappers import EpisodeOutcome, Float32Obs  # noqa: E402

# ----------------------------------------------------------------------------- the grid (frozen in DESIGN.md)

GRID: dict[str, dict[str, list[float]]] = {
    "MountainCar-v0": {
        "force": [0.9, 0.8, 0.7, 0.6],            # multiplier on 0.001
        "gravity": [1.1, 1.2, 1.3, 1.4],          # multiplier on 0.0025
        "obs_noise": [0.05, 0.1, 0.2, 0.4],       # sigma in units of the per-dim reference std
        "delay": [1, 2, 3, 4],                    # steps
        "sticky": [0.1, 0.2, 0.3, 0.5],           # prob. of repeating the previously executed action
    },
    "LunarLander-v3": {
        "gravity": [-6.0, -8.0, -11.0, -11.9],    # absolute (nominal -10)
        "wind": [5.0, 10.0, 15.0, 20.0],          # wind_power with turbulence_power 1.5 (nominal: wind off)
        "engine": [0.8, 0.9, 1.1, 1.2],           # multiplier on MAIN_ENGINE_POWER (13.0)
        "obs_noise": [0.05, 0.1, 0.2, 0.4],
        "delay": [1, 2, 3, 4],
        "sticky": [0.1, 0.2, 0.3, 0.5],
    },
    # Round 3 (GRADING3.md). Success = swung up with episode return >= -100, Gymnasium's reward_threshold.
    "Acrobot-v1": {
        "mass1": [1.25, 1.5, 1.75, 2.0],          # multiplier on LINK_MASS_1 (1.0)
        "torque": [0.9, 0.8, 0.7, 0.6],           # multiplier on AVAIL_TORQUE (+-1)
        "obs_noise": [0.05, 0.1, 0.2, 0.4],
        "delay": [1, 2, 3, 4],
        "sticky": [0.1, 0.2, 0.3, 0.5],
    },
}
ACROBOT_SOLVED = -100.0  # gymnasium.spec("Acrobot-v1").reward_threshold
AXIS_ID = {"nominal": 0, "force": 1, "gravity": 2, "wind": 3, "engine": 4, "obs_noise": 5, "delay": 6, "sticky": 7,
           "mass1": 8, "torque": 9}
NOOP = {"MountainCar-v0": 1, "LunarLander-v3": 0, "Acrobot-v1": 1}
SHIFT_SEED, SHIFT_EPISODES = 20_000, 100
NOMINAL_SEED, NOMINAL_EPISODES = 10_000, 1024
OBS_STD_PATH = ROOT / "experiments" / "stress" / "obs_std.json"


_ENGINE_LOCK = __import__("threading").RLock()
_ENGINE_NOMINAL = 13.0


@contextlib.contextmanager
def _ll_engine_power(mult: float):
    """Set gymnasium's process-wide MAIN_ENGINE_POWER to 13.0 * mult for the duration. Holds a process-wide lock and
    sets the value absolutely (never relative to the current value), so concurrent threads cannot compound or clobber
    it. (Round 2 ran this relative patch from 4 threads; see GRADING2.md Changes, 2026-11-23.)"""
    from gymnasium.envs.box2d import lunar_lander as ll
    with _ENGINE_LOCK:
        assert ll.MAIN_ENGINE_POWER == _ENGINE_NOMINAL, ll.MAIN_ENGINE_POWER
        ll.MAIN_ENGINE_POWER = _ENGINE_NOMINAL * mult
        try:
            yield
        finally:
            ll.MAIN_ENGINE_POWER = _ENGINE_NOMINAL


@contextlib.contextmanager
def _ac_torque(mult: float):
    """Round 3: set the Acrobot class attribute AVAIL_TORQUE to [-mult, 0, +mult] for the duration (used only to record
    the stated-shift trace via envs.wrappers.make_env). Absolute and lock-guarded, as _ll_engine_power."""
    from gymnasium.envs.classic_control.acrobot import AcrobotEnv
    with _ENGINE_LOCK:
        assert AcrobotEnv.AVAIL_TORQUE == [-1.0, 0.0, +1], AcrobotEnv.AVAIL_TORQUE
        AcrobotEnv.AVAIL_TORQUE = [-float(mult), 0.0, float(mult)]
        try:
            yield
        finally:
            AcrobotEnv.AVAIL_TORQUE = [-1.0, 0.0, +1]


def make_env(env_id: str, axis: str = "nominal", level: float | None = None):
    kw = {}
    if env_id.startswith("LunarLander"):
        if axis == "gravity":
            kw["gravity"] = float(level)
        elif axis == "wind":
            kw.update(enable_wind=True, wind_power=float(level), turbulence_power=1.5)
    env = gym.make(env_id, **kw)
    u = env.unwrapped
    if env_id.startswith("Acrobot"):
        if axis == "mass1":
            u.LINK_MASS_1 = 1.0 * float(level)
        elif axis == "torque":
            u.AVAIL_TORQUE = [-float(level), 0.0, float(level)]
    if env_id.startswith("MountainCar"):
        if axis == "force":
            u.force = 0.001 * float(level)
        elif axis == "gravity":
            u.gravity = 0.0025 * float(level)
    return Float32Obs(EpisodeOutcome(env, env_id))


def is_success(env_id: str, env, info: dict, terminated: bool) -> bool:
    if env_id.startswith("MountainCar"):
        return bool(terminated and info.get("outcome") == "flag")
    u = env.unwrapped
    if info.get("outcome") != "landed":
        return False
    from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_W
    half = VIEWPORT_W / SCALE / 2  # 10.0; obs x = (pos.x - half) / half
    return abs((float(u.lander.position.x) - half) / half) <= 0.2


def obs_std(env_id: str) -> np.ndarray:
    return np.asarray(json.loads(OBS_STD_PATH.read_text())[env_id], dtype=np.float64)


def run_cell(act: Callable[[np.ndarray], list[int]], env_id: str, axis: str, level: float | None,
             seeds: list[int], std: np.ndarray | None = None, record_obs: bool = False) -> dict:
    """Run one (axis, level) cell over `seeds` in lockstep. `act` maps obs[B, D] -> actions[B]."""
    n = len(seeds)
    envs = [make_env(env_id, axis, level) for _ in range(n)]
    ctx = _ll_engine_power(level) if (env_id.startswith("LunarLander") and axis == "engine") else contextlib.nullcontext()
    succ = np.zeros(n, bool)
    ret = np.zeros(n)
    length = np.zeros(n, int)
    outcomes = [None] * n
    seen_obs = []
    with ctx:
        obs = [None] * n
        rngs = []
        for i, (e, s) in enumerate(zip(envs, seeds)):
            obs[i], _ = e.reset(seed=int(s))
            rngs.append(np.random.default_rng([int(s), AXIS_ID[axis]]))
        d = int(level) if axis == "delay" else 0
        queues = [[NOOP[env_id]] * d for _ in range(n)]
        prev_exec = [None] * n
        active = list(range(n))
        while active:
            view = np.stack([obs[i] for i in active]).astype(np.float32)
            if record_obs:
                seen_obs.append(view.copy())
            if axis == "obs_noise":
                noise = np.stack([rngs[i].standard_normal(view.shape[1]) for i in active])
                view = (view + float(level) * std[None, :] * noise).astype(np.float32)
            chosen = act(view)
            still = []
            for j, i in enumerate(active):
                a = int(chosen[j])
                if axis == "delay" and d > 0:
                    queues[i].append(a)
                    a = queues[i].pop(0)
                if axis == "sticky":
                    u = rngs[i].random()  # always drawn, so the draw sequence is policy-independent per step
                    if prev_exec[i] is not None and u < float(level):
                        a = prev_exec[i]
                prev_exec[i] = a
                o, r, te, tr, info = envs[i].step(a)
                ret[i] += float(r)
                length[i] += 1
                obs[i] = o
                if te or tr:
                    succ[i] = (bool(te) and ret[i] >= ACROBOT_SOLVED) if env_id.startswith("Acrobot") \
                        else is_success(env_id, envs[i], info, te)
                    outcomes[i] = info.get("outcome")
                else:
                    still.append(i)
            active = still
    for e in envs:
        e.close()
    out = {"axis": axis, "level": level, "n": n, "success": float(succ.mean()), "mean_return": float(ret.mean()),
           "mean_length": float(length.mean()), "per_episode_success": succ.astype(int).tolist(),
           "outcomes": {k: outcomes.count(k) for k in set(outcomes)}}
    if record_obs:
        out["_obs"] = np.concatenate(seen_obs)
    return out


def net_act(state_dict: dict, arch: list[int]) -> Callable[[np.ndarray], list[int]]:
    from eval.rollout import build_mlp
    net = build_mlp(arch, "tanh")
    net.load_state_dict({k: torch.as_tensor(np.asarray(v, np.float32)) for k, v in state_dict.items()}, strict=True)
    net.eval()

    @torch.no_grad()
    def act(obs):
        return net(torch.as_tensor(obs)).argmax(-1).tolist()
    return act


def mc_heuristic(obs):
    return [2 if o[1] >= 0 else 0 for o in obs]


class _Disc:
    unwrapped = type("U", (), {"continuous": False})()


def ll_heuristic(obs):
    from gymnasium.envs.box2d.lunar_lander import heuristic
    return [int(heuristic(_Disc, o)) for o in obs]


def ac_heuristic(obs):
    """Energy pumping: torque in the direction of the first joint's angular velocity."""
    return [2 if o[4] >= 0 else 0 for o in obs]


HEURISTIC = {"MountainCar-v0": mc_heuristic, "LunarLander-v3": ll_heuristic, "Acrobot-v1": ac_heuristic}


def evaluate_grid(act, env_id: str, nominal_episodes: int = NOMINAL_EPISODES,
                  shift_episodes: int = SHIFT_EPISODES) -> dict:
    std = obs_std(env_id)
    res = {"env_id": env_id, "nominal": run_cell(act, env_id, "nominal", None,
                                                 list(range(NOMINAL_SEED, NOMINAL_SEED + nominal_episodes)))}
    seeds = list(range(SHIFT_SEED, SHIFT_SEED + shift_episodes))
    cells = []
    for axis, levels in GRID[env_id].items():
        for lv in levels:
            c = run_cell(act, env_id, axis, lv, seeds, std=std)
            cells.append(c)
    res["cells"] = cells
    res["S_shift"] = float(np.mean([c["success"] for c in cells]))
    res["nominal_success"] = res["nominal"]["success"]
    return res


def compute_obs_std(n_episodes: int = 100, seed: int = 40_000) -> dict:
    """Reference per-dimension std: the hand heuristic's observations over nominal episodes (policy-independent
    reference, fixed once and saved to obs_std.json)."""
    out = json.loads(OBS_STD_PATH.read_text()) if OBS_STD_PATH.exists() else {}
    for env_id, h in HEURISTIC.items():
        if env_id in out:  # frozen values are never recomputed
            continue
        c = run_cell(h, env_id, "nominal", None, list(range(seed, seed + n_episodes)), record_obs=True)
        out[env_id] = [float(v) for v in c["_obs"].std(0)]
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["obs_std"]:  # adds only environments not yet in obs_std.json; existing values are frozen
        OBS_STD_PATH.write_text(json.dumps(compute_obs_std(), indent=1))
        print(OBS_STD_PATH.read_text())

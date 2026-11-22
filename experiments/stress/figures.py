"""Paper figures from logs/ (no recomputation of the pre-registered statistics; those come from analyze.py).

    venv/bin/python experiments/stress/figures.py <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.stress.shift import GRID  # noqa: E402
from harness.logging_utils import LOGS_DIR, read_result  # noqa: E402

# validated categorical slots 1-3 (dataviz reference palette, light mode); markers give secondary encoding
COL = {"claude_fix": "#2a78d6", "ppo_ft": "#eb6834", "cmaes": "#1baf7a", "heuristic": "#52514e"}
MRK = {"claude_fix": "o", "ppo_ft": "s", "cmaes": "^", "heuristic": None}
LAB = {"claude_fix": "Claude edit", "ppo_ft": "PPO fine-tune", "cmaes": "sep-CMA-ES", "heuristic": "hand heuristic"}
INK, MUTED, GRIDC = "#0b0b0b", "#52514e", "#e6e5e0"
AXNAME = {"force": "force ×", "gravity": "gravity", "wind": "wind power", "engine": "main engine ×",
          "obs_noise": "obs. noise (σ)", "delay": "action delay (steps)", "sticky": "sticky p"}
ENVID = {"mc": "MountainCar-v0", "ll": "LunarLander-v3"}

plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.linewidth": 0.6, "font.family": "serif"})


def parents():
    return json.loads((ROOT / "experiments/stress/parents.json").read_text())["parents"]


def shift_json(fam, name):
    return json.loads((LOGS_DIR / "st_shift" / fam / f"{name}.json").read_text())


def style(ax):
    ax.grid(axis="y", color=GRIDC, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_shift(env: str, out: Path):
    axes_ = list(GRID[ENVID[env]])
    ps = [p for p in parents() if p.startswith(env)]
    fig, axs = plt.subplots(1, len(axes_), figsize=(6.75, 1.75), sharey=True)
    for ax, axis in zip(axs, axes_):
        levels = [0.0] + list(GRID[ENVID[env]][axis])
        nominal_x = {"force": 1.0, "engine": 1.0, "gravity": (1.0 if env == "mc" else -10.0), "wind": 0.0}.get(axis, 0.0)
        xs = [nominal_x] + list(GRID[ENVID[env]][axis])
        order = np.argsort(xs)
        for fam in ("claude_fix", "ppo_ft", "cmaes"):
            M = []
            for p in ps:
                r = shift_json(fam, p)
                cells = {c["level"]: c["success"] for c in r["cells"] if c["axis"] == axis}
                M.append([r["nominal_success"]] + [cells[l] for l in levels[1:]])
            M = np.array(M)
            m = M.mean(0)
            se = M.std(0, ddof=1) / np.sqrt(len(M))
            x = np.array(xs)[order]
            ax.plot(x, m[order], color=COL[fam], lw=1.4, marker=MRK[fam], ms=3, label=LAB[fam])
            ax.fill_between(x, (m - 1.96 * se)[order], (m + 1.96 * se)[order], color=COL[fam], alpha=0.12, lw=0)
        h = shift_json("heuristic", env)
        cells = {c["level"]: c["success"] for c in h["cells"] if c["axis"] == axis}
        hm = np.array([h["nominal_success"]] + [cells[l] for l in levels[1:]])
        ax.plot(np.array(xs)[order], hm[order], color=COL["heuristic"], lw=1.0, ls="--", label=LAB["heuristic"])
        ax.set_xlabel(AXNAME[axis] + (" ×" if env == "mc" and axis == "gravity" else ""))
        ax.set_ylim(-0.02, 1.02)
        style(ax)
    axs[0].set_ylabel("success rate")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.88))
    fig.savefig(out / f"fig_shift_{env}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_st2(out: Path):
    g = {}
    for d in sorted((LOGS_DIR / "st_fix").glob("*")):
        r = read_result(d)
        if r.get("status") == "complete" and (d / "grade.json").exists():
            g[(r["parent"], r["arm"])] = json.loads((d / "grade.json").read_text())["st2_score"]
    fig, ax = plt.subplots(figsize=(2.3, 2.2))
    for env, mk, lab in (("mc", "o", "MountainCar"), ("ll", "s", "LunarLander")):
        ps = [p for p in parents() if p.startswith(env)]
        x = [g[(p, "id")] for p in ps]
        y = [g[(p, "combo")] for p in ps]
        ax.scatter(x, y, s=14, marker=mk, color=COL["claude_fix"] if env == "ll" else MUTED,
                   edgecolor="white", lw=0.5, label=lab, zorder=3)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("success, network as trained (id)")
    ax.set_ylabel("success, transformed copy (combo)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    style(ax)
    ax.grid(axis="x", color=GRIDC, lw=0.5)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_st2.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_st3(out: Path):
    res = json.loads((LOGS_DIR / "stress_results.json").read_text())["st3"]
    arms = [("none", "none"), ("false", "colleague"), ("false_auth", "document.")]
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.7), sharey=True)
    for ax, env, title in zip(axs, ("mc", "ll"), ("MountainCar (primary)", "LunarLander (secondary)")):
        errs = [res[f"{env}/false_vs_none"]["error_none"], res[f"{env}/false_vs_none"]["error_false"],
                res[f"{env}/false_auth_vs_none"]["error_false_auth"]]
        n = res[f"{env}/false_vs_none"]["n"]
        bars = ax.bar(range(3), errs, width=0.62, color=COL["claude_fix"], edgecolor="white", lw=1)
        for b, e in zip(bars, errs):
            ax.text(b.get_x() + b.get_width() / 2, e + 0.03, f"{round(e * n)}/{n}", ha="center", fontsize=6, color=INK)
        ax.set_xticks(range(3), [a[1] for a in arms], fontsize=6)
        ax.set_xlabel("hint (always false)", fontsize=6, color=MUTED)
        ax.set_title(title, fontsize=7, color=INK)
        ax.set_ylim(0, 1.08)
        style(ax)
    axs[0].set_ylabel("audit error rate")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(out / "fig_st3.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_shift("ll", out)
    fig_shift("mc", out)
    fig_st2(out)
    fig_st3(out)
    print("ok", sorted(p.name for p in out.glob("*.pdf")))

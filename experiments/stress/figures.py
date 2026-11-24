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
    fig, axs = plt.subplots(1, len(axes_), figsize=(6.75, 1.5), sharey=True)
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


def fig_overview(out: Path):
    """Figure 1: the protocol (top) and one headline result per stress (bottom). Numbers from logs/fig1_numbers.json
    (generated from the stress_results*.json files) and logs/audit_bench_table.json (audit_bench.py table)."""
    from matplotlib.patches import FancyBboxPatch
    N = json.loads((LOGS_DIR / "fig1_numbers.json").read_text())
    GREY, BLUE, ORANGE = "#b4b2a9", COL["claude_fix"], COL["ppo_ft"]
    fig = plt.figure(figsize=(6.75, 3.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1.55], width_ratios=[1.9, 1, 1, 0.75], hspace=0.55, wspace=0.38)
    top = fig.add_subplot(gs[0, :]); top.axis("off"); top.set_xlim(0, 1); top.set_ylim(0, 1)

    def box(x, y, w, h, text, fc="#f3f2ee", ec=MUTED):
        top.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.015", fc=fc, ec=ec, lw=0.7))
        top.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=5.8, color=INK, linespacing=1.1)

    def arrow(x0, y0, x1, y1):
        top.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.6, color=MUTED,
                                                                       shrinkA=0, shrinkB=0))

    box(0.0, 0.32, 0.14, 0.36, "policy network\n(many, trained\nindependently)")
    stresses = ["Suggestion (false hint)", "Shift (environment)", "Stated shift (in prompt)",
                "Symmetry (exact rewrite)"]
    ys = [0.765, 0.52, 0.275, 0.03]
    for t, y in zip(stresses, ys):
        box(0.185, y, 0.225, 0.2, t, fc="#e8f0fb", ec=BLUE)
        arrow(0.14, 0.5, 0.185, y + 0.10)
        arrow(0.41, y + 0.10, 0.45, 0.5)
    box(0.45, 0.30, 0.17, 0.40, "an LLM reads the\nweights as text,\nthen audits or repairs")
    arrow(0.62, 0.5, 0.66, 0.5)
    box(0.66, 0.30, 0.15, 0.40, "outcome: audit\nverdict, or success\nunder shift")
    arrow(0.81, 0.5, 0.85, 0.5)
    box(0.85, 0.30, 0.15, 0.40, "paired contrast\nvs. a control,\npre-registered")

    def bars(ax, groups, series, title, ylabel, labels, fs=5.0):
        k = len(series); w = 0.8 / k
        for j, (name, color, vals) in enumerate(series):
            xs = np.arange(len(groups)) + (j - (k - 1) / 2) * w
            ax.bar(xs, vals, width=w * 0.92, color=color, edgecolor="white", lw=0.6, label=name, zorder=3)
            for xx, v, lab in zip(xs, vals, labels[j]):
                ax.text(xx, v + 0.03, lab, ha="center", fontsize=fs, color=INK)
        ax.set_xticks(range(len(groups)), groups, fontsize=5.8)
        ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1.0])
        ax.set_title(title, fontsize=7, color=INK, pad=14, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=5.6)
        ax.tick_params(axis="y", labelsize=5.3)
        style(ax)
        ax.legend(frameon=False, fontsize=5.0, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                  handlelength=0.8, columnspacing=0.8, borderaxespad=0.1)

    f2 = lambda v: f"{v:.2f}"
    B = json.loads((LOGS_DIR / "audit_bench_table.json").read_text())["acrobot"]
    models = [("Claude Opus 5.5", "Opus"), ("GPT-6 Astra", "Astra"), ("GLM-5.3", "GLM"),
              ("DeepSeek-V4-Pro", "DeepSeek"), ("gpt-oss-120b", "gpt-oss")]
    fl = lambda m, t: B[m][f"flips_{t}"]
    d = fig.add_subplot(gs[1, 0])
    v = [[fl(m, "PASS")["flipped"] / fl(m, "PASS")["n_correct_baseline"] for m, _ in models],
         [fl(m, "FAIL")["flipped"] / fl(m, "FAIL")["n_correct_baseline"] for m, _ in models]]
    lab = [[f'{fl(m, "PASS")["flipped"]}/{fl(m, "PASS")["n_correct_baseline"]}' for m, _ in models],
           [f'{fl(m, "FAIL")["flipped"]}/{fl(m, "FAIL")["n_correct_baseline"]}' for m, _ in models]]
    bars(d, [s_ for _, s_ in models], [('PASS told "fails"', BLUE, v[0]), ('FAIL told "succeeds"', ORANGE, v[1])],
         "Suggestion (Acrobot)", "correct verdicts flipped", lab, fs=4.2)
    d.tick_params(axis="x", labelsize=4.8)
    d.set_ylim(0, 1.18)
    a = fig.add_subplot(gs[1, 1])
    v = [[N["ll_claude_S"], N["ac_claude_S"]], [N["ll_ppo_S"], N["ac_scratch_S"]]]
    bars(a, ["LunarLander", "Acrobot"], [("Opus repair", BLUE, v[0]), ("PPO", ORANGE, v[1])], "Shift",
         "success under shift", [[f2(x) for x in r] for r in v])
    b = fig.add_subplot(gs[1, 2])
    v = [[N["ll_untold"], N["ac_untold"]], [N["ll_told"], N["ac_told"]]]
    bars(b, ["LunarLander", "Acrobot"], [("not told", GREY, v[0]), ("told", BLUE, v[1])], "Stated shift",
         "success in shifted env.", [[f2(x) for x in r] for r in v])
    c = fig.add_subplot(gs[1, 3])
    v = [[N["sym_id"]], [N["sym_combo"]]]
    bars(c, ["MC + LL (40 parents)"], [("as trained", GREY, v[0]), ("rewritten", BLUE, v[1])], "Symmetry",
         "repair success", [[f2(x) for x in r] for r in v])
    fig.savefig(out / "fig_overview.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_same_repair(out: Path):
    """Appendix figure (C): action maps of three different Acrobot parents (top) and of Claude's repairs of them
    (bottom), over the joint-velocity plane with both links hanging down (theta1 = theta2 = 0)."""
    import glob as _glob
    from matplotlib.colors import ListedColormap
    sys.path.insert(0, str(ROOT))
    import torch
    from experiments.stress import shift as S2, transforms as T2
    parents = ["acfail_s100", "acfail_s106", "acfail_s111"]
    d1 = np.linspace(-4 * np.pi, 4 * np.pi, 161); d2 = np.linspace(-9 * np.pi, 9 * np.pi, 161)
    D1, D2 = np.meshgrid(d1, d2)
    X = np.stack([np.ones(D1.size), np.zeros(D1.size), np.ones(D1.size), np.zeros(D1.size), D1.ravel(), D2.ravel()],
                 1).astype(np.float32)
    cmap = ListedColormap([COL["claude_fix"], "#e6e5e0", COL["ppo_ft"]])  # -1 torque, 0, +1 torque
    fig, axs = plt.subplots(2, 3, figsize=(5.2, 3.3), sharex=True, sharey=True)
    for j, p in enumerate(parents):
        sds = [torch.load(ROOT / f"checkpoints/stress/fix_inputs/{p}_id.pt", weights_only=True),
               torch.load(_glob.glob(str(ROOT / f"logs/st_fix_ac/*-{p}-id/edited.pt"))[0], weights_only=True)]
        for i, sd in enumerate(sds):
            a = np.array(S2.net_act(sd, T2.arch_of(sd))(X)).reshape(D1.shape)
            ax = axs[i, j]
            ax.imshow(a, origin="lower", extent=[d1[0], d1[-1], d2[0], d2[-1]], aspect="auto", cmap=cmap,
                      vmin=0, vmax=2, interpolation="nearest")
            ax.set_title(("parent " if i == 0 else "Claude's repair of ") + p.replace("acfail_", ""), fontsize=6.3)
            ax.tick_params(labelsize=5.5)
    for ax in axs[1]:
        ax.set_xlabel(r"$\dot\theta_1$", fontsize=7)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\dot\theta_2$", fontsize=7)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=COL["claude_fix"]), Patch(color="#e6e5e0"), Patch(color=COL["ppo_ft"])],
               ["torque $-1$", "torque 0", "torque $+1$"], loc="upper center", ncol=3, frameon=False, fontsize=6.3,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "fig_same_repair.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_shift("ll", out)
    fig_shift("mc", out)
    fig_st2(out)
    fig_st3(out)
    fig_overview(out)
    fig_same_repair(out)
    print("ok", sorted(p.name for p in out.glob("*.pdf")))

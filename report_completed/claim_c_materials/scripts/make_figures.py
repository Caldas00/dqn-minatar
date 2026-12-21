"""Vector-PDF figures for Claim 4. Run after minatar_analysis.py and atari_analysis.py.

Each figure is written to claim_c_materials/figures/ and copied to report_completed/figures_claim4/.
Encoding is consistent everywhere: DQN = red circles / solid, Double DQN = blue squares.
Error bars on MinAtar effects are 95% t-intervals across 6 matched training seeds.
Atari error bars (where shown) are +/-1 standard error over 100 evaluation episodes of
ONE trained network; they say nothing about training-seed variability.
"""
from __future__ import annotations

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (ALGO_LABEL, ANALYSIS, COLOR, FIGURES, GAMES, LABEL, RECOVERY,
                    REPORT_FIGURES, load_runs)

MARK = {"dqn": "o", "double": "s"}
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.linewidth": 0.4,
    "grid.color": "#dddddd", "lines.linewidth": 1.4,
})
GREY = "#555555"


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    shutil.copy(path, REPORT_FIGURES / path.name)
    plt.close(fig)


def panel_label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")


# --------------------------------------------------------------------------- Figure: MinAtar effects
def fig_effects():
    pq = pd.read_csv(ANALYSIS / "policy_quality.csv")
    st = pd.read_csv(ANALYSIS / "stability.csv")
    panels = [
        ("Policy quality", pq, [("final_score", "Final, $\\epsilon{=}0.05$"), ("greedy_score", "Final, greedy"),
                                ("best_score", "Best checkpoint"), ("auc_norm", "Normalised AUC")]),
        ("Stability", st, [("mdd", "Max. drawdown"), ("dvol", "Downside vol."),
                           ("dvol_rel", "Downside vol. / mean score"), ("late_sd", "Late-training SD")]),
    ]
    marks = ["o", "s", "D", "^"]
    shades = ["#222222", "#666666", "#999999", "#bbbbbb"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True)
    for ax, (title, df, metrics), lab in zip(axes, panels, "ab"):
        for k, (metric, mlabel) in enumerate(metrics):
            sub = df[df.metric == metric].set_index("game").loc[GAMES]
            sign = 1 if sub.better.iloc[0] == "greater" else -1   # positive = favours Double DQN
            base = sub.dqn_mean.abs()
            est = sign * 100 * sub["diff"] / base
            lo = sign * 100 * sub.ci_lo / base
            hi = sign * 100 * sub.ci_hi / base
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            y = np.arange(len(GAMES)) + (k - 1.5) * 0.18
            ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt=marks[k], ms=3.6, color=shades[k],
                        mfc=shades[k] if k < 2 else "white", elinewidth=0.8, capsize=0, label=mlabel)
        ax.axvline(0, color="black", lw=0.7)
        ax.set_yticks(range(len(GAMES)), [LABEL[g] for g in GAMES])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x")
        ax.set_xlabel("Double DQN advantage (% of DQN mean)\n$\\leftarrow$ favours DQN    favours Double DQN $\\rightarrow$")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False,
                  handletextpad=0.3, columnspacing=1.0)
        panel_label(ax, lab)
    for ax in axes:
        ax.set_xlim(-130, 80)
    # Freeway late-SD interval is wider than the axis; flag the truncation explicitly
    axes[1].annotate("CI to $-257\\%$", xy=(-130, 2 - 0.5 * 0.18 + 0.36), xytext=(-125, 1.55),
                     fontsize=6, color="#777777", arrowprops=dict(arrowstyle="->", color="#777777", lw=0.6))
    save(fig, "claim4_minatar_effects")


# --------------------------------------------------------------------------- Figure: association diagnostics
def fig_association():
    a = pd.read_csv(ANALYSIS / "association_runs.csv")
    cols = [("r_bias_lag0", "$\\Delta b_t$ vs\n$\\Delta s_t$"), ("r_return_lag0", "$\\Delta G_t$ vs\n$\\Delta s_t$"),
            ("r_q_lag0", "$\\Delta \\bar Q_t$ vs\n$\\Delta s_t$"), ("r_bias_lag1", "$\\Delta b_t$ vs\n$\\Delta s_{t+1}$"),
            ("r_bias_nonoverlap", "$\\Delta b_t$ vs\n$\\Delta s_{t+2}$"), ("r_q_nonoverlap", "$\\Delta \\bar Q_t$ vs\n$\\Delta s_{t+2}$"),
            ("ac_score", "$\\Delta s_t$ vs\n$\\Delta s_{t+1}$")]
    fig, ax = plt.subplots(figsize=(6.9, 2.35))
    rng = np.random.default_rng(0)
    for i, (c, _) in enumerate(cols):
        for j, algo in enumerate(["dqn", "double"]):
            v = a[a.algorithm == algo][c].to_numpy()
            x = i + (j - 0.5) * 0.3 + rng.uniform(-0.08, 0.08, len(v))
            ax.scatter(x, v, s=7, marker=MARK[algo], color=COLOR[algo], alpha=0.55, lw=0,
                       label=ALGO_LABEL[algo] if i == 0 else None)
            ax.plot([i + (j - 0.5) * 0.3 - 0.13, i + (j - 0.5) * 0.3 + 0.13], [v.mean()] * 2, color="black", lw=1.2)
    ax.axhline(0, color="black", lw=0.6)
    ax.plot([5.6, 6.4], [-0.5, -0.5], ls="--", color=GREY, lw=0.9)
    ax.text(6.42, -0.5, "white-noise\nvalue $-0.5$", fontsize=6, va="center", color=GREY)
    ax.axvline(2.5, color="#bbbbbb", lw=0.6)
    ax.axvline(5.5, color="#bbbbbb", lw=0.6)
    ax.text(1.0, 1.08, "contemporaneous", ha="center", fontsize=7, color=GREY)
    ax.text(4.0, 1.08, "lagged", ha="center", fontsize=7, color=GREY)
    ax.text(6.0, 1.08, "autocorrelation", ha="center", fontsize=7, color=GREY)
    ax.set_xticks(range(len(cols)), [l for _, l in cols])
    ax.set_xlim(-0.6, 7.1)
    ax.set_ylim(-1.05, 1.2)
    ax.set_ylabel("Within-run Spearman $\\rho$")
    ax.grid(axis="y")
    ax.legend(loc="lower right", frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.06))
    save(fig, "claim4_association")


# --------------------------------------------------------------------------- Figure: Atari
def fig_atari():
    per = pd.read_csv(RECOVERY / "periodic_recovered.csv")
    fin = pd.read_csv(RECOVERY / "final_recovered.csv")
    M = 1e6
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]))
    ax = axes[0]
    ax.axvspan(18, 25, color="#f0f0f0", zorder=0)
    ax.text(21.5, 7900, "shared window", ha="center", fontsize=6.5, color=GREY)
    for algo in ["dqn", "double"]:
        g = per[per.algorithm == algo].sort_values("decisions")
        ax.plot(g.decisions / M, g.mean_score, marker=MARK[algo], ms=2.8, color=COLOR[algo], label=ALGO_LABEL[algo])
        for policy, mk in [("paper", MARK[algo])]:
            r = fin[(fin.algorithm == algo) & (fin.phase == "final") & (fin.policy == policy)].iloc[0]
            ax.errorbar(25.9 if algo == "dqn" else 26.4, r.mean_score, yerr=r.score_std / 10, fmt=mk, ms=4,
                        mfc="white", color=COLOR[algo], elinewidth=0.9, capsize=1.5)
    ax.text(26.15, 300, "final\neval.", ha="center", fontsize=6, color=GREY)
    ax.text(9.0, 900, "Double DQN 1M–17M:\nnot recovered", fontsize=6.5, color=COLOR["double"], ha="center")
    ax.set_xlim(0, 27.2)
    ax.set_ylim(0, 8400)
    ax.set_xlabel("Training decisions (millions)")
    ax.set_ylabel("Mean score (100 episodes)")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y")
    panel_label(ax, "a")

    ax = axes[1]
    ax.axvspan(18, 25, color="#f0f0f0", zorder=0)
    for algo in ["dqn", "double"]:
        g = per[per.algorithm == algo].sort_values("decisions")
        ax.plot(g.decisions / M, g.mean_maxq, marker=MARK[algo], ms=2.8, color=COLOR[algo],
                label=f"{ALGO_LABEL[algo]}: mean max-$Q$")
        h = g.dropna(subset=["mean_return_life"])
        ax.plot(h.decisions / M, h.mean_return_life, marker=MARK[algo], ms=2.8, mfc="white", ls="--",
                color=COLOR[algo], label=f"{ALGO_LABEL[algo]}: life return $G^{{\\mathrm{{life}}}}$")
    ax.set_xlim(0, 25.8)
    ax.set_ylim(0, 20)
    ax.set_xlabel("Training decisions (millions)")
    ax.set_ylabel("Discounted value (clipped-reward units)")
    ax.legend(loc="upper left", frameon=False, fontsize=5.8)
    ax.grid(axis="y")
    panel_label(ax, "b")

    ax = axes[2]
    rows = [("final", "paper", "Final\n$\\epsilon{=}0.05$"), ("final", "greedy", "Final\ngreedy")]
    x = np.arange(len(rows))
    w = 0.2
    for j, (algo, kind) in enumerate([("dqn", "life"), ("dqn", "game"), ("double", "life"), ("double", "game")]):
        vals = [fin[(fin.algorithm == algo) & (fin.phase == ph) & (fin.policy == po)].iloc[0][f"bias_{kind}"]
                for ph, po, _ in rows]
        ax.bar(x + (j - 1.5) * w, vals, width=w * 0.92, color=COLOR[algo],
               alpha=1.0 if kind == "life" else 0.45, hatch=None if kind == "life" else "////",
               edgecolor="white", lw=0.4, label=f"{ALGO_LABEL[algo]}, {kind}")
    ax.set_xticks(x, [r[2] for r in rows])
    ax.set_ylabel("Overestimation bias $\\bar b$")
    ax.set_ylim(0, 19)
    ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=1, handlelength=1.2)
    ax.grid(axis="y")
    panel_label(ax, "c")
    fig.tight_layout(w_pad=1.2)
    save(fig, "claim4_atari")


# --------------------------------------------------------------------------- Appendix: MinAtar learning curves
def fig_curves():
    runs, per = load_runs()
    base = runs[runs.kind == "baseline"]
    fig, axes = plt.subplots(1, 5, figsize=(6.9, 1.75))
    for ax, game in zip(axes, GAMES):
        for algo in ["dqn", "double"]:
            ids = base[(base.game == game) & (base.algorithm == algo)].run_id
            mat = np.stack([per[per.run_id == i].sort_values("step").mean_score.to_numpy() for i in ids])
            steps = per[per.run_id == ids.iloc[0]].sort_values("step").step.to_numpy() / 1e6
            for row in mat:
                ax.plot(steps, row, color=COLOR[algo], lw=0.3, alpha=0.25)
            ax.plot(steps, mat.mean(0), color=COLOR[algo], lw=1.2, label=ALGO_LABEL[algo])
        ax.set_title(LABEL[game])
        ax.set_xlabel("Steps (M)")
        ax.set_xticks([0, 2.5, 5])
    axes[0].set_ylabel("Score (10 episodes)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6)
    fig.tight_layout(w_pad=0.6)
    save(fig, "claim4_minatar_curves")


# --------------------------------------------------------------------------- Appendix: extensions
def fig_extensions():
    m = pd.read_csv(ANALYSIS / "run_metrics.csv")
    designs = [
        ("Asterix: reward noise", [("runs_paper_asterix", "$\\sigma{=}0$"), ("runs_noise1_asterix", "$\\sigma{=}1$")]),
        ("Breakout: reward noise", [("runs_paper_breakout", "$\\sigma{=}0$"), ("runs_noise025_breakout", "$0.25$"),
                                    ("runs_noise05_breakout", "$0.5$")]),
        ("Asterix: target update", [("runs_paper_asterix", "4k"), ("runs_tuned_asterix", "12k")]),
    ]
    metrics = [("final_score", "Final score ($\\epsilon{=}0.05$)"), ("late_bias", "Late-training bias")]
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.6))
    for c, (title, levels) in enumerate(designs):
        for r, (metric, ylab) in enumerate(metrics):
            ax = axes[r, c]
            for j, algo in enumerate(["dqn", "double"]):
                means = []
                for k, (s, _) in enumerate(levels):
                    v = m[(m.set == s) & (m.algorithm == algo)][metric].to_numpy()
                    xk = k + (j - 0.5) * 0.12
                    ax.scatter(np.full(len(v), xk), v, s=6, marker=MARK[algo], color=COLOR[algo], alpha=0.35, lw=0)
                    means.append(v.mean())
                ax.plot(np.arange(len(levels)) + (j - 0.5) * 0.12, means, marker=MARK[algo], ms=4,
                        color=COLOR[algo], label=ALGO_LABEL[algo])
            ax.set_xticks(range(len(levels)), [l for _, l in levels])
            ax.set_xlim(-0.4, len(levels) - 0.6)
            ax.grid(axis="y")
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(ylab)
    axes[0, 0].legend(frameon=False, fontsize=6, loc="upper right")
    fig.tight_layout()
    save(fig, "claim4_extensions")


if __name__ == "__main__":
    fig_effects()
    fig_association()
    fig_atari()
    fig_curves()
    fig_extensions()
    print("figures written to", FIGURES)

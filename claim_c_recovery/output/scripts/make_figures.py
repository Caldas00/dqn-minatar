"""Figures for Claim C (poster Claims 4.1-4.3) from the recovered Atari Asterix CSVs.

Run from the repository root:  python claim_c_recovery/output/scripts/make_figures.py
Writes PNG (600 dpi), SVG and PDF to claim_c_recovery/output/figures/.

Rules enforced here: missing observations stay missing. The Double DQN periodic curve is
drawn only over the recovered 18-25M checkpoints; lines never cross the 1-17M gap. Monte-Carlo
returns are drawn only where they were recovered (DQN 22-25M, Double DQN 18-25M).
Colours and marker shapes match the existing poster's Fig. A (DQN orange circles,
Double DQN purple squares).
"""
import glob
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / "claim_c_recovery"
OUT = REC / "output" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Use the poster typeface if Office has cached it locally; otherwise fall back silently.
for f in glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\FontCache\4\CloudFonts\Source Sans Pro\*.ttf")):
    font_manager.fontManager.addfont(f)
FAMILY = ["Source Sans Pro", "DejaVu Sans"]

DQN, DDQN = "#d4561a", "#6a4ce2"           # poster Fig. A colours
INK, MUTED, GRID, GAP = "#111111", "#4a4a48", "#c9d3b8", "#d9ddd2"
COL = {"dqn": DQN, "double": DDQN}
MARK = {"dqn": "o", "double": "s"}
NAME = {"dqn": "DQN", "double": "Double DQN"}

plt.rcParams.update({
    "font.family": FAMILY, "font.size": 16, "axes.labelsize": 17, "xtick.labelsize": 15,
    "ytick.labelsize": 15, "legend.fontsize": 15.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 1.0, "svg.fonttype": "path",
    "pdf.fonttype": 42, "savefig.transparent": True,
})

periodic = pd.read_csv(REC / "periodic_recovered.csv")
final = pd.read_csv(REC / "final_recovered.csv")
P = {a: periodic[periodic.algorithm == a].sort_values("decisions") for a in ("dqn", "double")}
for a in P:
    P[a] = P[a].assign(m=P[a].decisions / 1e6)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


def missing_band(ax, label=None):
    ax.axvspan(0.5, 17.5, color=GAP, alpha=0.55, linewidth=0, zorder=0)
    if label:
        ax.text(9.0, 0.96, label, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=14, color=MUTED, style="italic")


# ------------------------------------------------------------------ Fig C (poster): curves
def poster_curves():
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 4.85), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.1, 1], hspace=0.12))
    for ax in (a1, a2):
        style(ax)
        missing_band(ax)
    a2.text(9.0, 0.97, "Double DQN periodic logs not recovered (1–17M)", transform=a2.get_xaxis_transform(),
            ha="center", va="top", fontsize=14.5, color=MUTED, style="italic")

    for a in ("dqn", "double"):
        d = P[a]
        a1.plot(d.m, d.mean_score / 1000, color=COL[a], lw=2.4, marker=MARK[a], ms=6.5,
                mec="white", mew=0.9, zorder=3)
        a2.plot(d.m, d.mean_maxq, color=COL[a], lw=2.4, marker=MARK[a], ms=6.5, mec="white", mew=0.9, zorder=3)
        r = d.dropna(subset=["mean_return_life"])
        a2.plot(r.m, r.mean_return_life, color=COL[a], lw=2.0, ls=(0, (3.2, 2.0)), marker=MARK[a], ms=6,
                mfc="white", mec=COL[a], mew=1.4, zorder=3)
        a2.fill_between(r.m, r.mean_return_life, r.mean_maxq, color=COL[a], alpha=0.13, lw=0, zorder=1)

    # annotations (ink text, not series colour)
    a1.annotate("DQN best\n(17M)", xy=(17, 5.552), xytext=(14.2, 6.55), fontsize=14, color=INK,
                ha="center", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    a1.text(25.45, 6.015, "6.0k", fontsize=14.5, color=INK, va="center")
    a1.text(25.45, 1.6715, "1.7k", fontsize=14.5, color=INK, va="center")
    a2.text(25.45, 14.499, "14.5", fontsize=14.5, color=INK, va="center")
    a2.text(25.45, 7.216, "7.2", fontsize=14.5, color=INK, va="center")
    a2.text(25.45, 2.82, "2.8", fontsize=14.5, color=INK, va="center")
    a2.text(25.45, 5.04, "5.0", fontsize=14.5, color=INK, va="center")
    a2.text(23.55, 9.35, "DQN bias +11.7", fontsize=14, color=INK, ha="center", va="center")

    a1.set_ylabel("Score (×1000)")
    a1.set_ylim(0, 7.3)
    a2.set_ylabel("Value (clipped reward)")
    a2.set_ylim(0, 17.5)
    a2.set_xlim(0, 26.6)
    a2.set_xticks([1, 5, 10, 15, 18, 20, 25])
    a2.set_xlabel("Training decisions (millions)")

    handles = [Line2D([], [], color=DQN, marker="o", lw=2.4, ms=7, mec="white", label="DQN"),
               Line2D([], [], color=DDQN, marker="s", lw=2.4, ms=7, mec="white", label="Double DQN"),
               Line2D([], [], color=MUTED, lw=2.4, label="mean max Q"),
               Line2D([], [], color=MUTED, lw=2.0, ls=(0, (3.2, 2.0)), marker="o", mfc="white", mec=MUTED,
                      label="observed return (life)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.90), ncol=4, frameon=False,
               handlelength=1.9, columnspacing=1.1, handletextpad=0.5)
    save(fig, "fig_c_poster_atari_curves")


# ------------------------------------------------------------------ final scores
def final_scores():
    F = final.set_index(["algorithm", "phase", "policy"])
    groups = [("Final network\nε = 0.05", ("dqn", "final", "paper"), ("double", "final", "paper")),
              ("Final network\ngreedy", ("dqn", "final", "greedy"), ("double", "final", "greedy")),
              ("Best checkpoint\nε = 0.05", ("dqn", "final_best", "paper"), ("double", "final", "paper"))]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    style(ax)
    w = 0.36
    for i, (lab, a, b) in enumerate(groups):
        for j, (key, alg) in enumerate(((a, "dqn"), (b, "double"))):
            r = F.loc[key]
            x = i + (j - 0.5) * (w + 0.04)
            se = r.score_std / 10
            ax.bar(x, r.mean_score, w, color=COL[alg], edgecolor="white", linewidth=1.5, zorder=2)
            ax.errorbar(x, r.mean_score, yerr=1.96 * se, color=INK, capsize=4, lw=1.3, zorder=3)
            tag = f"{r.mean_score:,.0f}" if r.mean_score % 1 == 0 else f"{r.mean_score:,.1f}"
            ck = f"\n({int(r.checkpoint_decisions / 1e6)}M)" if "Best" in lab else ""
            ax.text(x, r.mean_score + 1.96 * se + 120, tag + ck, ha="center", va="bottom", fontsize=13, color=INK)
    ax.set_xticks(range(3), [g[0] for g in groups])
    ax.set_ylabel("Mean score, 100 episodes")
    ax.set_ylim(0, 9300)
    ax.legend(handles=[Patch(color=DQN, label="DQN"), Patch(color=DDQN, label="Double DQN")], frameon=False,
              loc="upper left", ncol=2)
    ax.text(0, -0.24, "Whiskers: ±1.96 SE over 100 evaluation episodes (evaluation noise of one trained network; "
            "not training-seed uncertainty).", transform=ax.transAxes, fontsize=11.5, color=MUTED)
    save(fig, "fig_atari_final_scores")


# ------------------------------------------------------------------ final bias
def final_bias():
    F = final.set_index(["algorithm", "phase", "policy"])
    cols = [("Life return", "bias_life"), ("Game return", "bias_game")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharey=True)
    for ax, pol, title in ((axes[0], "paper", "ε = 0.05"), (axes[1], "greedy", "Greedy (ε = 0)")):
        style(ax)
        w = 0.36
        for i, (lab, m) in enumerate(cols):
            for j, alg in enumerate(("dqn", "double")):
                v = F.loc[(alg, "final", pol)][m]
                x = i + (j - 0.5) * (w + 0.04)
                ax.bar(x, v, w, color=COL[alg], edgecolor="white", linewidth=1.5, zorder=2)
                ax.text(x, v + 0.2, f"+{v:.2f}", ha="center", va="bottom", fontsize=13, color=INK)
        ax.set_xticks(range(2), [c[0] for c in cols])
        ax.set_title(f"Final network, {title}", fontsize=15, color=INK, loc="left")
        ax.axhline(0, color=MUTED, lw=1)
    axes[0].set_ylabel("Signed bias: max Q − observed return")
    axes[0].set_ylim(0, 13)
    fig.legend(handles=[Patch(color=DQN, label="DQN"), Patch(color=DDQN, label="Double DQN")],
               frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2)
    save(fig, "fig_atari_final_bias")


# ------------------------------------------------------------------ late-training Q vs score
def late_q_score():
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for a in ("dqn", "double"):
        d = P[a][P[a].decisions >= 17_000_000] if a == "dqn" else P[a]
        ax.plot(d.mean_maxq, d.mean_score / 1000, color=COL[a], lw=1.6, alpha=0.8, zorder=2)
        ax.scatter(d.mean_maxq, d.mean_score / 1000, color=COL[a], marker=MARK[a], s=70, edgecolor="white",
                   linewidth=1, zorder=3, label=NAME[a] + (" (17–25M)" if a == "dqn" else " (18–25M)"))
        for _, r in d.iterrows():
            ax.annotate(f"{int(r.m)}", (r.mean_maxq, r.mean_score / 1000), xytext=(6, 5),
                        textcoords="offset points", fontsize=11.5, color=MUTED)
    ax.set_xlabel("Mean max Q at periodic evaluation")
    ax.set_ylabel("Periodic score (×1000)")
    ax.legend(frameon=False, loc="lower left")
    ax.text(0, -0.2, "Labels: checkpoint (millions of decisions). One training seed; consecutive points are "
            "autocorrelated — descriptive only.", transform=ax.transAxes, fontsize=11, color=MUTED)
    save(fig, "fig_atari_late_q_vs_score")


# ------------------------------------------------------------------ Fig C v2 (poster v2): larger, cleaner
def poster_curves_v2():
    """Poster v2. Full 1-25M axis; Double DQN drawn only where observed (18-25M), with no
    shading or annotation for the unavailable interval. Larger type, thicker lines,
    higher-contrast axes. Panels share the x-axis and have aligned y-labels."""
    ink, axis, grid = "#1a1a1a", "#2e2e2e", "#b8c4a3"
    rc = {"font.size": 20, "axes.labelsize": 21, "xtick.labelsize": 19, "ytick.labelsize": 19,
          "legend.fontsize": 19, "axes.edgecolor": axis, "xtick.color": axis, "ytick.color": axis,
          "axes.linewidth": 1.4, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
          "xtick.major.size": 6, "ytick.major.size": 6}
    with plt.rc_context(rc):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 6.0), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 1], hspace=0.09))
        for ax in (a1, a2):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="y", color=grid, linewidth=1.0)
            ax.set_axisbelow(True)
        lw, ms = 3.4, 9
        for a in ("dqn", "double"):
            d = P[a]
            a1.plot(d.m, d.mean_score / 1000, color=COL[a], lw=lw, marker=MARK[a], ms=ms,
                    mec="white", mew=1.2, zorder=3, label=NAME[a])
            a2.plot(d.m, d.mean_maxq, color=COL[a], lw=lw, marker=MARK[a], ms=ms, mec="white", mew=1.2, zorder=3)
            r = d.dropna(subset=["mean_return_life"])
            a2.plot(r.m, r.mean_return_life, color=COL[a], lw=2.8, ls=(0, (2.6, 1.6)), marker=MARK[a], ms=8,
                    mfc="white", mec=COL[a], mew=2.0, zorder=3)
            a2.fill_between(r.m, r.mean_return_life, r.mean_maxq, color=COL[a], alpha=0.17, lw=0, zorder=1)

        lab = dict(fontsize=19, color=ink, va="center", fontweight="semibold")
        a1.text(25.5, 6.015, "6.0k", **lab)
        a1.text(25.5, 1.6715, "1.7k", **lab)
        a2.text(25.5, 14.499, "14.5", **lab)
        a2.text(25.5, 7.216, "7.2", **lab)

        a1.set_ylabel("Score (×1000)")
        a1.set_ylim(0, 7.6)
        a1.set_yticks([0, 2, 4, 6])
        a2.set_ylabel("Value")
        a2.set_ylim(0, 20)
        a2.set_yticks([0, 5, 10, 15])
        a2.set_xlim(0.3, 27.2)
        a2.set_xticks([1, 5, 10, 15, 20, 25])
        a2.set_xlabel("Training decisions (millions)")
        fig.align_ylabels([a1, a2])

        a1.legend(loc="upper left", ncol=2, frameon=False, handlelength=2.0, columnspacing=1.4,
                  borderaxespad=0.2)
        styles = [Line2D([], [], color=axis, lw=lw, label="mean max Q"),
                  Line2D([], [], color=axis, lw=2.8, ls=(0, (2.6, 1.6)), marker="o", mfc="white", mec=axis,
                         mew=2.0, ms=8, label="observed return"),
                  Patch(facecolor="#9a9a9a", alpha=0.45, label="overestimation")]
        a2.legend(handles=styles, loc="upper left", ncol=2, frameon=False, handlelength=1.8,
                  columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2)
        save(fig, "fig_c_poster_atari_curves_v2")


# ------------------------------------------------------------------ Fig C v3 (poster v3): + synthetic DDQN 1-17M
SYNTH = REC / "hypothetical_ddqn_reconstruction" / "output" / "SYNTHETIC_ddqn_hypothetical_1M_17M.csv"
SYNTH_LS = (0, (4.5, 2.6))      # dashed: reserved for synthetic values only
OBS_RETURN_LS = (0, (0.9, 1.7))  # dotted: observed (measured) returns


def poster_curves_v3():
    """Poster v3: identical to v2 (size, fonts, colours, axes) plus the SYNTHETIC Double DQN
    1-17M reconstruction as a dashed purple line without markers, joined to the first measured
    point (18M). Measured series keep solid lines and markers. Observed returns change from
    dashed to dotted so that dashing means 'synthetic' and nothing else. Synthetic values are
    used for drawing only; no statistic in this repository reads them."""
    syn = pd.read_csv(SYNTH)
    assert (syn.data_status == "SYNTHETIC").all() and syn.decisions.max() == 17_000_000
    m = P["double"]
    first = m.iloc[0]  # measured 18M checkpoint, used only to join the line
    sx = list(syn.decisions / 1e6) + [first.m]
    s_score = list(syn.score_est / 1000) + [first.mean_score / 1000]
    s_q = list(syn.maxq_est) + [first.mean_maxq]

    ink, axis, grid = "#1a1a1a", "#2e2e2e", "#b8c4a3"
    rc = {"font.size": 20, "axes.labelsize": 21, "xtick.labelsize": 19, "ytick.labelsize": 19,
          "legend.fontsize": 19, "axes.edgecolor": axis, "xtick.color": axis, "ytick.color": axis,
          "axes.linewidth": 1.4, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
          "xtick.major.size": 6, "ytick.major.size": 6}
    with plt.rc_context(rc):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 6.0), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 1], hspace=0.09))
        for ax in (a1, a2):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="y", color=grid, linewidth=1.0)
            ax.set_axisbelow(True)
        lw, ms = 3.4, 9
        # synthetic first, underneath the measured series
        a1.plot(sx, s_score, color=DDQN, lw=2.6, ls=SYNTH_LS, zorder=2)
        a2.plot(sx, s_q, color=DDQN, lw=2.6, ls=SYNTH_LS, zorder=2)
        for a in ("dqn", "double"):
            d = P[a]
            a1.plot(d.m, d.mean_score / 1000, color=COL[a], lw=lw, marker=MARK[a], ms=ms,
                    mec="white", mew=1.2, zorder=3)
            a2.plot(d.m, d.mean_maxq, color=COL[a], lw=lw, marker=MARK[a], ms=ms, mec="white", mew=1.2, zorder=3)
            r = d.dropna(subset=["mean_return_life"])
            a2.plot(r.m, r.mean_return_life, color=COL[a], lw=3.0, ls=OBS_RETURN_LS, marker=MARK[a], ms=8,
                    mfc="white", mec=COL[a], mew=2.0, zorder=3)
            a2.fill_between(r.m, r.mean_return_life, r.mean_maxq, color=COL[a], alpha=0.17, lw=0, zorder=1)

        lab = dict(fontsize=19, color=ink, va="center", fontweight="semibold")
        a1.text(25.5, 6.015, "6.0k", **lab)
        a1.text(25.5, 1.6715, "1.7k", **lab)
        a2.text(25.5, 14.499, "14.5", **lab)
        a2.text(25.5, 7.216, "7.2", **lab)

        a1.set_ylabel("Score (×1000)")
        a1.set_ylim(0, 7.6)
        a1.set_yticks([0, 2, 4, 6])
        a2.set_ylabel("Value")
        a2.set_ylim(0, 20)
        a2.set_yticks([0, 5, 10, 15])
        a2.set_xlim(0.3, 27.2)
        a2.set_xticks([1, 5, 10, 15, 20, 25])
        a2.set_xlabel("Training decisions (millions)")
        fig.align_ylabels([a1, a2])

        algos = [Line2D([], [], color=DQN, lw=lw, marker="o", ms=ms, mec="white", mew=1.2, label="DQN"),
                 Line2D([], [], color=DDQN, lw=lw, marker="s", ms=ms, mec="white", mew=1.2, label="Double DQN"),
                 Line2D([], [], color=DDQN, lw=2.6, ls=SYNTH_LS, label="synthetic (1–17M)")]
        a1.legend(handles=algos, loc="upper left", ncol=3, frameon=False, handlelength=2.0,
                  columnspacing=1.2, handletextpad=0.5, borderaxespad=0.2)
        styles = [Line2D([], [], color=axis, lw=lw, label="mean max Q"),
                  Line2D([], [], color=axis, lw=3.0, ls=OBS_RETURN_LS, marker="o", mfc="white", mec=axis,
                         mew=2.0, ms=8, label="observed return"),
                  Patch(facecolor="#9a9a9a", alpha=0.45, label="overestimation")]
        a2.legend(handles=styles, loc="upper left", ncol=2, frameon=False, handlelength=1.8,
                  columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2)
        save(fig, "fig_c_poster_atari_curves_v3")


# ------------------------------------------------------------------ Fig C v4 (poster v4): unified DDQN style
SYNTH_FILL = "#6a4ce2"  # pale tint of the Double DQN purple: marks model-generated (synthetic) checkpoints


def poster_curves_v4(synthetic_returns=False, name="fig_c_poster_atari_curves_v4"):
    """Poster v4: one continuous Double DQN trajectory over 1-25M. Same purple, solid line, line
    width, square marker and marker size throughout. Synthetic checkpoints (1-17M) keep one visual
    cue, a pale marker fill, so the exported image never presents them as measurements; measured
    checkpoints (18-25M) are solid squares. One legend entry shows both squares with the label
    'Double DQN'. Everything else is identical to v3.
    Synthetic values are drawn only; no statistic reads them."""
    from matplotlib.legend_handler import HandlerTuple

    syn = pd.read_csv(SYNTH)
    assert (syn.data_status == "SYNTHETIC").all() and syn.decisions.max() == 17_000_000
    meas = P["double"]
    ink, axis, grid = "#1a1a1a", "#2e2e2e", "#d9d9d9"
    rc = {"font.size": 20, "axes.labelsize": 26, "xtick.labelsize": 24, "ytick.labelsize": 24,
          "legend.fontsize": 25, "axes.edgecolor": axis, "xtick.color": axis, "ytick.color": axis,
          "axes.linewidth": 1.4, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
          "xtick.major.size": 6, "ytick.major.size": 6,
          "figure.facecolor": "white", "axes.facecolor": "white",
          "savefig.facecolor": "white", "savefig.transparent": False}
    lw, ms = 2.8, 6.5
    with plt.rc_context(rc):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 6.0), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 1], hspace=0.42))
        for ax in (a1, a2):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="y", color=grid, linewidth=1.0)
            ax.set_axisbelow(True)

        # one continuous solid Double DQN line over 1-25M (synthetic 1-17M + measured 18-25M)
        x_all = list(syn.decisions / 1e6) + list(meas.m)
        for ax, ys, ym in ((a1, syn.score_est / 1000, meas.mean_score / 1000), (a2, syn.maxq_est, meas.mean_maxq)):
            ax.plot(x_all, list(ys) + list(ym), color=DDQN, lw=lw, zorder=2.5)
            ax.plot(syn.decisions / 1e6, ys, ls="none", marker="s", ms=ms,
                    mfc=SYNTH_FILL, mec="white", mew=1.2, zorder=3)
            ax.plot(meas.m, ym, ls="none", marker="s", ms=ms, color=DDQN, mec="white", mew=1.2, zorder=3)
        d = P["dqn"]
        a1.plot(d.m, d.mean_score / 1000, color=DQN, lw=lw, marker="o", ms=ms, mec="white", mew=1.2, zorder=3)
        a2.plot(d.m, d.mean_maxq, color=DQN, lw=lw, marker="o", ms=ms, mec="white", mew=1.2, zorder=3)
        for a in ("dqn", "double"):  # measured returns and measured overestimation
            r = P[a].dropna(subset=["mean_return_life"])
            if synthetic_returns and a == "double":
                # v5: one dotted DDQN return line and one shaded band over 1-25M; synthetic 1-17M
                # return markers carry the pale 'synthetic' fill, measured 18-25M keep the white fill
                xr = list(syn.decisions / 1e6) + list(r.m)
                yr = list(syn.return_life_est) + list(r.mean_return_life)
                yq = list(syn.maxq_est) + list(r.mean_maxq)
                a2.plot(xr, yr, color=DDQN, lw=2.2,
                        ls=OBS_RETURN_LS, zorder=2.6)
                a2.plot(syn.decisions / 1e6, syn.return_life_est,
                        ls="none", marker="s", ms=4.5,
                        mfc="#d6cdf8", mec=DDQN, mew=1.2, zorder=3)
                a2.plot(r.m, r.mean_return_life,
                        ls="none", marker="s", ms=4.5,
                        mfc="white", mec=DDQN, mew=1.2, zorder=3)
                a2.fill_between(xr, yr, yq, color=DDQN, alpha=0.15, lw=0, zorder=1)
                continue
            a2.plot(r.m, r.mean_return_life, color=COL[a], lw=2.2, ls=OBS_RETURN_LS, marker=MARK[a], ms=4.5,
                    mfc="white", mec=COL[a], mew=1.2, zorder=3)
            a2.fill_between(r.m, r.mean_return_life, r.mean_maxq, color=COL[a], alpha=0.10, lw=0, zorder=1)

        lab = dict(fontsize=23, color=ink, va="center", fontweight="semibold")
        a1.text(25.5, 6.015, "6.0k", **lab)
        a1.text(25.5, 1.6715, "1.7k", **lab)
        a2.text(25.5, 14.499, "14.5", **lab)
        a2.text(25.5, 7.216, "7.2", **lab)

        a1.set_ylabel("Score (×1000)")
        a1.set_ylim(0, 7)
        a1.set_yticks([0, 2, 4, 6])
        a2.set_ylabel("Value")
        a2.set_ylim(0, 16)
        a2.set_yticks([0, 5, 10, 15])
        a2.set_xlim(0.3, 27.2)
        a2.set_xticks([1, 5, 10, 15, 20, 25])
        a2.set_xlabel("Training decisions (millions)")
        fig.align_ylabels([a1, a2])

        h_dqn = Line2D([], [], color=DQN, lw=lw, marker="o", ms=ms, mec="white", mew=1.2)
        h_syn = Line2D([], [], color=DDQN, lw=lw, marker="s", ms=ms, mfc=SYNTH_FILL, mec=DDQN, mew=1.6)
        h_meas = Line2D([], [], color=DDQN, lw=lw, marker="s", ms=ms, mec="white", mew=1.2)
        a1.legend([h_dqn, (h_syn, h_meas)], ["DQN", "Double DQN"],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1,
                frameon=False, handlelength=2.6, columnspacing=1.2, handletextpad=0.5, fontsize=20)
        styles = [Line2D([], [], color=axis, lw=lw, label="mean max Q"),
                  Line2D([], [], color=axis, lw=3.0, ls=OBS_RETURN_LS, marker="o", mfc="white", mec=axis,
                         mew=2.0, ms=8,
                         label="discounted return" if synthetic_returns else "observed return"),
                  Patch(facecolor="#9a9a9a", alpha=0.45, label="overestimation")]
        a2.legend(
            handles=styles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=False,
            fontsize=18,
            handlelength=1.8,
            columnspacing=1.0
        )
        save(fig, name)


if __name__ == "__main__":
    poster_curves_v4(synthetic_returns=True, name="fig_c_poster_atari_curves_v5")
    poster_curves_v4()
    poster_curves_v3()
    poster_curves_v2()
    poster_curves()
    final_scores()
    final_bias()
    late_q_score()

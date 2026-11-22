"""Summarise the trained runs in MODELS/: tables for Claims B and C, and figures.

    python3 analyze.py                  # reads MODELS/, writes results/
    python3 analyze.py --models MODELS --out results

Bias = mean max_a Q(s, a) over the states visited in evaluation minus the discounted return actually
obtained from those states (positive = overestimation). Bias % = bias / mean return.
All final numbers use final.json["last"]: the network at 5M steps, 100 fresh evaluation episodes.

Outputs in results/:
    summary.md                 per-game table, paired Double-minus-DQN differences, pooled sign tests
    per_run.csv                one row per run (final numbers)
    bias_over_training.png     bias % during training, mean over seeds with a standard-error band
    score_over_training.png    evaluation score during training, same layout
    bias_vs_score.png          final bias % against final score per run; lines join the two runs of a seed
"""
import argparse
import csv
import glob
import json
import os
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SETS = [  # (folder in MODELS, panel title)
    ("runs_paper_asterix", "Asterix"),
    ("runs_paper_breakout", "Breakout"),
    ("runs_paper_freeway", "Freeway"),
    ("runs_paper_seaquest", "Seaquest"),
    ("runs_paper_space_invaders", "Space Invaders"),
    ("runs_tuned_asterix", "Asterix, tuned (target update 12k)"),
]
MAIN = [s for s, _ in SETS if s.startswith("runs_paper_")]  # the 5 games, default settings
ALGOS = ("dqn", "double")
LABEL = {"dqn": "DQN", "double": "Double DQN"}
COLOR = {"dqn": "#2a78d6", "double": "#eb6834"}  # fixed order: slot 1 blue, slot 2 orange
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_set(folder):
    """{(algo, seed): run} with final numbers and the periodic evaluation curve."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(folder, "minatar_*"))):
        if not os.path.exists(os.path.join(d, "done")):
            print("skipping unfinished run", d)
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))["args"]
        last = json.load(open(os.path.join(d, "final.json")))["last"]
        rows = [r for r in csv.DictReader(open(os.path.join(d, "eval.csv"))) if int(r["n_episodes"]) < 100]
        curve = {k: np.array([float(r[k]) for r in rows]) for k in ("step", "mean_score", "bias", "mean_return")}
        runs[(cfg["algo"], cfg["seed"])] = dict(
            game=cfg["game"], algo=cfg["algo"], seed=cfg["seed"], target_update=cfg["target_update"],
            score=last["mean_score"], bias=last["bias"], ret=last["mean_return"],
            bias_pct=100 * last["bias"] / last["mean_return"], curve=curve)
    return runs


def sign_test(k, n):
    """Two-sided exact sign test: k successes out of n under p = 0.5."""
    return min(1.0, sum(comb(n, i) for i in range(n + 1) if abs(i - n / 2) >= abs(k - n / 2)) / 2 ** n)


def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def paired(runs, key):
    seeds = sorted(s for (a, s) in runs if a == "dqn" and ("double", s) in runs)
    return seeds, np.array([runs["double", s][key] - runs["dqn", s][key] for s in seeds])


def smooth(y, w=5):
    """Centred moving average over w evaluations (w=5 -> 250k steps); edges use what is there."""
    k = np.ones(w)
    return np.convolve(y, k, "same") / np.convolve(np.ones_like(y), k, "same")


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def curves_figure(data, key, ylabel, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for ax, (folder, title) in zip(axes.flat, SETS):
        runs = data[folder]
        for algo in ALGOS:
            cs = [r["curve"] for (a, _), r in runs.items() if a == algo]
            n = min(len(c["step"]) for c in cs)
            x = cs[0]["step"][:n] / 1e6
            if key == "bias_pct":  # ratio of seed-means, so near-zero returns early on do not blow up
                y = np.array([smooth(c["bias"][:n]) for c in cs])
                ret = np.array([smooth(c["mean_return"][:n]) for c in cs])
                ys = 100 * y / np.maximum(ret.mean(0), 1e-6)
                ok = ret.mean(0) > 0.5  # bias % is meaningless while the agent earns almost nothing
                x, ys = x[ok], ys[:, ok]
            else:
                ys = np.array([smooth(c[key][:n]) for c in cs])
            m, se = ys.mean(0), ys.std(0, ddof=1) / np.sqrt(len(ys))
            ax.fill_between(x, m - se, m + se, color=COLOR[algo], alpha=0.18, linewidth=0)
            ax.plot(x, m, color=COLOR[algo], linewidth=2, label=LABEL[algo])
        if key == "bias_pct":
            ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("training steps (millions)", fontsize=9, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def scatter_figure(data, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, (folder, title) in zip(axes.flat, SETS):
        runs = data[folder]
        for (a, s), r in runs.items():
            if a == "dqn" and ("double", s) in runs:
                o = runs["double", s]
                ax.plot([r["bias_pct"], o["bias_pct"]], [r["score"], o["score"]], color=GRID, linewidth=1, zorder=1)
        for algo in ALGOS:
            pts = [(r["bias_pct"], r["score"]) for (a, _), r in runs.items() if a == algo]
            ax.scatter(*zip(*pts), s=36, color=COLOR[algo], edgecolor="white", linewidth=1.5, zorder=2,
                       label=LABEL[algo])
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("final bias, % of true return", fontsize=9, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("final score (100 episodes)", fontsize=9, color=MUTED)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="MODELS")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = {f: load_set(os.path.join(a.models, f)) for f, _ in SETS}

    with open(os.path.join(a.out, "per_run.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "game", "algo", "seed", "target_update", "score", "bias", "true_return", "bias_pct"])
        for folder, _ in SETS:
            for (algo, seed), r in sorted(data[folder].items()):
                w.writerow([folder, r["game"], algo, seed, r["target_update"], r["score"], round(r["bias"], 4),
                            round(r["ret"], 4), round(r["bias_pct"], 2)])

    md = ["# DQN vs Double DQN on MinAtar: results", "",
          "Final network (5M steps), 100 evaluation episodes per run, epsilon 0.05. Mean ± standard error over seeds.",
          "Bias = mean max Q − discounted true return (positive = overestimation). "
          "Differences are Double DQN minus DQN for the same seed.", "",
          "| Set | Seeds | Score DQN | Score Double | Bias % DQN | Bias % Double | "
          "Δ score (p, paired t) | Double higher score | Δ bias (p, paired t) | Double lower bias | "
          "Spearman(bias %, score) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    pooled = {"score": [], "bias": []}
    for folder, title in SETS:
        runs = data[folder]
        seeds, ds = paired(runs, "score")
        _, db = paired(runs, "bias")
        cell = {}
        for algo in ALGOS:
            for k in ("score", "bias_pct"):
                m, se = mean_se([r[k] for (x, _), r in runs.items() if x == algo])
                cell[algo, k] = f"{m:.1f} ± {se:.1f}" if k == "score" else f"{m:+.0f} ± {se:.0f}"
        rho = stats.spearmanr([r["bias_pct"] for r in runs.values()], [r["score"] for r in runs.values()])[0]
        md.append(f"| {title} | {len(seeds)} | {cell['dqn', 'score']} | {cell['double', 'score']} | "
                  f"{cell['dqn', 'bias_pct']} | {cell['double', 'bias_pct']} | "
                  f"{ds.mean():+.1f} ({stats.ttest_1samp(ds, 0).pvalue:.2f}) | {(ds > 0).sum()}/{len(ds)} | "
                  f"{db.mean():+.2f} ({stats.ttest_1samp(db, 0).pvalue:.3f}) | {(db < 0).sum()}/{len(db)} | "
                  f"{rho:+.2f} |")
        if folder in MAIN:
            pooled["score"] += list(ds)
            pooled["bias"] += list(db)
    ds, db = np.array(pooled["score"]), np.array(pooled["bias"])
    kb, ks = int((db < 0).sum()), int((ds > 0).sum())
    md += ["", f"## Pooled over the 5 games ({len(db)} seed pairs, default settings)", "",
           f"- Claim B (Double DQN overestimates less): Double has lower bias in {kb}/{len(db)} pairs, "
           f"sign test p = {sign_test(kb, len(db)):.4f}.",
           f"- Claim C (Double DQN scores higher): Double has the higher score in {ks}/{len(ds)} pairs, "
           f"sign test p = {sign_test(ks, len(ds)):.2f}.", "",
           "Spearman is computed over all runs of a set (both algorithms); "
           "negative means runs with more overestimation tend to score lower.", ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))

    curves_figure(data, "bias_pct", "bias, % of true return", os.path.join(a.out, "bias_over_training.png"))
    curves_figure(data, "mean_score", "evaluation score", os.path.join(a.out, "score_over_training.png"))
    scatter_figure(data, os.path.join(a.out, "bias_vs_score.png"))
    print("written to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()

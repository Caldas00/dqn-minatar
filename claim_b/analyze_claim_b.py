"""Claim B: DQN overestimates action values, and Double DQN reduces the overestimation.

    python3 claim_b/analyze_claim_b.py     # reads MODELS/, writes claim_b/results/

Bias = mean max_a Q(s, a) over the states visited in evaluation minus the discounted return actually obtained
from those states (positive = overestimation). Bias % = bias / true return. Measured three ways:

    M1  final network, 100 fresh episodes, epsilon 0.05 (final.json, the paper's evaluation policy)
    M2  average of the periodic evaluations of the last 1M steps, epsilon 0.05 (eval.csv): less noise
    M3  final network, 100 fresh episodes, epsilon 0 (eval_greedy.json from claim_b/reeval_greedy.py): max Q and the
        return then refer to the same greedy policy, so exploration cannot inflate the bias

Outputs in claim_b/results/:
    summary.md               the three tables, paired Double-minus-DQN tests per game, pooled sign tests
    per_run.csv              one row per run
    bias_over_training.png   bias % during training, mean over seeds with a standard-error band
    claim_b_summary.png      bias % per seed and game: M2 (left) and M3 (right); both figures also as .pdf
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SETS = [  # (folder in MODELS, title)
    ("runs_paper_asterix", "Asterix"),
    ("runs_paper_breakout", "Breakout"),
    ("runs_paper_freeway", "Freeway"),
    ("runs_paper_seaquest", "Seaquest"),
    ("runs_paper_space_invaders", "Space Invaders"),
    ("runs_tuned_asterix", "Asterix, target update 12k"),
]
SHORT = {"runs_paper_space_invaders": "Space\nInvaders", "runs_tuned_asterix": "Asterix\n12k"}
MAIN = [f for f, _ in SETS if f.startswith("runs_paper_")]  # the 5 games with default settings
ALGOS = ("dqn", "double")
LABEL = {"dqn": "DQN", "double": "Double DQN"}
COLOR = {"dqn": "#d62a2a", "double": "#2a78d6"}  # DQN red, Double DQN blue
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
WINDOW = 1_000_000  # M2: the last 1M steps

MEASURES = [  # (key, title, note)
    ("final", "M1. Final network, epsilon 0.05",
     "100 fresh episodes with the paper's evaluation policy (5% random actions)."),
    ("window", "M2. Last 1M steps, epsilon 0.05",
     "Average of the ~20 periodic evaluations between 4M and 5M steps: less noise than a single point."),
    ("greedy", "M3. Final network, greedy (epsilon 0)",
     "The same 100 fresh episodes as M1 with epsilon 0, so max Q and the return refer to the same greedy "
     "policy and the bias is not inflated by exploration."),
]


def load_set(folder):
    """{(algo, seed): run}: bias and bias % for each measure, and the evaluation curve."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(folder, "minatar_*"))):
        if not os.path.exists(os.path.join(d, "done")):
            print("skipping unfinished run", d)
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))["args"]
        last = json.load(open(os.path.join(d, "final.json")))["last"]
        rows = [r for r in csv.DictReader(open(os.path.join(d, "eval.csv"))) if int(r["n_episodes"]) < 100]
        curve = {k: np.array([float(r[k]) for r in rows]) for k in ("step", "bias", "mean_return")}
        win = curve["step"] > cfg["total_steps"] - WINDOW
        m = {"final": (last["bias"], last["mean_return"]),
             "window": (curve["bias"][win].mean(), curve["mean_return"][win].mean())}
        gp = os.path.join(d, "eval_greedy.json")
        if os.path.exists(gp):
            g = json.load(open(gp))
            m["greedy"] = (g["bias"], g["mean_return"])
        runs[(cfg["algo"], cfg["seed"])] = dict(
            seed=cfg["seed"], target_update=cfg["target_update"], curve=curve,
            bias={k: b for k, (b, _) in m.items()}, pct={k: 100 * b / ret for k, (b, ret) in m.items()})
    return runs


def sign_test(k, n):
    """Two-sided exact sign test: k successes out of n under p = 0.5."""
    return min(1.0, sum(comb(n, i) for i in range(n + 1) if abs(i - n / 2) >= abs(k - n / 2)) / 2 ** n)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def complete(data, key):
    return all(key in r["bias"] for f, _ in SETS for r in data[f].values())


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
    ax.tick_params(colors=MUTED, labelsize=10)


def table(data, key, title, note):
    out = [f"### {title}", "", note, ""]
    if not complete(data, key):
        return out + ["(not available yet: run `python3 claim_b/reeval_greedy.py` first)", ""]
    out += ["| Set | Bias % DQN | Bias % Double | Double lower (seeds) | p (paired t) | DQN bias > 0 |",
            "|---|---|---|---|---|---|"]
    pool = []
    for folder, name in SETS:
        runs = data[folder]
        seeds = sorted(s for (a, s) in runs if a == "dqn" and ("double", s) in runs)
        d = np.array([runs["double", s]["bias"][key] - runs["dqn", s]["bias"][key] for s in seeds])
        cell = {a: "{:+.0f} ± {:.0f}".format(*mean_se([r["pct"][key] for (x, _), r in runs.items() if x == a]))
                for a in ALGOS}
        pos = sum(runs["dqn", s]["bias"][key] > 0 for s in seeds)
        out.append(f"| {name} | {cell['dqn']} | {cell['double']} | {(d < 0).sum()}/{len(d)} | "
                   f"{fmt_p(stats.ttest_1samp(d, 0).pvalue)} | {pos}/{len(d)} |")
        if folder in MAIN:
            pool += list(d)
    k = sum(x < 0 for x in pool)
    return out + ["", f"5 games pooled: Double DQN has the lower bias in **{k}/{len(pool)}** seed pairs, "
                      f"sign test p = {sign_test(k, len(pool)):.2g}.", ""]


def curves_figure(data, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for ax, (folder, title) in zip(axes.flat, SETS):
        for algo in ALGOS:
            cs = [r["curve"] for (a, _), r in data[folder].items() if a == algo]
            n = min(len(c["step"]) for c in cs)
            x = cs[0]["step"][:n] / 1e6
            bias = np.array([smooth(c["bias"][:n]) for c in cs])
            ret = np.array([smooth(c["mean_return"][:n]) for c in cs]).mean(0)
            ok = ret > 0.5  # bias % is meaningless while the agent earns almost nothing
            y = 100 * bias[:, ok] / ret[ok]  # per seed, divided by the seed-mean return
            m, se = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
            ax.fill_between(x[ok], m - se, m + se, color=COLOR[algo], alpha=0.18, linewidth=0)
            ax.plot(x[ok], m, color=COLOR[algo], linewidth=2, label=LABEL[algo])
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("training steps (millions)", fontsize=11, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("bias, % of true return", fontsize=11, color=MUTED)
    axes[0, 0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    fig.savefig(os.path.splitext(path)[0] + ".pdf")  # vector version for the LaTeX report
    plt.close(fig)


def summary_figure(data, path):
    panels = [("window", "M2: last 1M steps, ε = 0.05"), ("greedy", "M3: final network, greedy (ε = 0)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    xs = np.arange(len(SETS))
    for ax, (key, title) in zip(axes, panels):
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        style(ax)
        ax.set_xticks(xs, [SHORT.get(f, t) for f, t in SETS], fontsize=10)
        if not complete(data, key):
            ax.text(0.5, 0.5, "run reeval_greedy.py first", transform=ax.transAxes, ha="center",
                    color=MUTED, fontsize=10)
            continue
        for i, (folder, _) in enumerate(SETS):
            for j, algo in enumerate(ALGOS):
                v = [r["pct"][key] for (a, _), r in data[folder].items() if a == algo]
                x0 = i + (j - 0.5) * 0.32
                ax.scatter(x0 + np.linspace(-0.06, 0.06, len(v)), v, s=22, color=COLOR[algo],
                           edgecolor="white", linewidth=1, zorder=3, label=LABEL[algo] if i == 0 else None)
                ax.hlines(np.mean(v), x0 - 0.12, x0 + 0.12, color=INK, linewidth=2, zorder=4)
        ax.axvline(len(SETS) - 1.5, color=GRID, linewidth=1)  # separates the tuned variant
    axes[0].set_ylabel("bias, % of true return", fontsize=11, color=MUTED)
    axes[0].legend(frameon=False, fontsize=10, loc="upper right")
    fig.text(0.01, 0.01, "Dots: one seed each. Black bar: mean over the 6 seeds.", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    fig.savefig(os.path.splitext(path)[0] + ".pdf")  # vector version for the LaTeX report
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=os.path.join(ROOT, "MODELS"))
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = {f: load_set(os.path.join(a.models, f)) for f, _ in SETS}

    keys = [k for k, _, _ in MEASURES]
    with open(os.path.join(a.out, "per_run.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "algo", "seed", "target_update"] + [f"bias_{k}" for k in keys] +
                   [f"bias_pct_{k}" for k in keys])
        for folder, _ in SETS:
            for (algo, seed), r in sorted(data[folder].items()):
                w.writerow([folder, algo, seed, r["target_update"]] +
                           [round(r["bias"][k], 4) if k in r["bias"] else "" for k in keys] +
                           [round(r["pct"][k], 2) if k in r["pct"] else "" for k in keys])

    md = ["# Claim B: DQN overestimates, Double DQN reduces the overestimation", "",
          "6 seeds per algorithm, 5M steps. Mean ± standard error over seeds. "
          "Bias = mean max Q − discounted true return of the same states (positive = overestimation); "
          "bias % = bias / true return. Paired tests use Double DQN minus DQN for the same seed.", ""]
    for key, title, note in MEASURES:
        md += table(data, key, title, note)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))

    curves_figure(data, os.path.join(a.out, "bias_over_training.png"))
    summary_figure(data, os.path.join(a.out, "claim_b_summary.png"))
    print("written to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()

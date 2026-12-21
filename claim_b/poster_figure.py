import argparse
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

GAMES = [("runs_paper_asterix", "Asterix"), ("runs_paper_breakout", "Breakout"), ("runs_paper_freeway", "Freeway"),
         ("runs_paper_seaquest", "Seaquest"), ("runs_paper_space_invaders", "Space\nInvaders")]
VARIANT = ("runs_tuned_asterix", "Asterix\n12k*")

ALGOS = [("dqn", "DQN", "#d4561a", "o"),
         ("double", "Double DQN", "#6a4ce2", "s")]
INK, MUTED, GRID = "#1b1b1b", "#555555", "#c9cdb8"
KEY = "greedy" 


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-12k", action="store_true", help="also show the supplementary Asterix 12k variant")
    args = ap.parse_args()
    games = GAMES + ([VARIANT] if args.with_12k else [])

    rows = list(csv.DictReader(open(os.path.join(RESULTS, "per_run.csv"))))

    def vals(folder, algo, col):
        return np.array([float(r[col]) for r in rows if r["set"] == folder and r["algo"] == algo])

    plt.rcParams.update({"font.size": 18, "font.family": "sans-serif",
                         "font.sans-serif": ["Source Sans Pro", "Source Sans 3", "DejaVu Sans"]}) # poster font, else fallback
    print("font used:", os.path.basename(font_manager.findfont(
        font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]))))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    rng = np.random.default_rng(0)
    offset = 0.2

    for i, (folder, label) in enumerate(games):
        tops = []
        for j, (algo, name, colour, marker) in enumerate(ALGOS):
            y = vals(folder, algo, f"bias_pct_{KEY}")
            x = i + (j - 0.5) * 2 * offset
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(y)), y, s=90, color=colour, marker=marker,
                       edgecolor="white", linewidth=1.2, zorder=3, label=name if i == 0 else None)
            ax.hlines(y.mean(), x - 0.12, x + 0.12, color=INK, linewidth=3, zorder=4)   # mean over seeds
            tops.append(y.max())

        removed = 1 - vals(folder, "double", f"bias_{KEY}").mean() / vals(folder, "dqn", f"bias_{KEY}").mean()
        ax.text(i, max(tops) + 8, f"{100 * removed:.0f}%\nremoved", ha="center", va="bottom", fontsize=14,
                color=INK, linespacing=1.0)

    ax.axhline(0, color=MUTED, linewidth=1.5, zorder=2)
    ax.text(-0.57, 1.5, "no bias", ha="left", va="bottom", fontsize=13, color=MUTED)
    ax.set_xticks(range(len(games)), [g[1] for g in games])
    ax.set_xlim(-0.6, len(games) - 0.4)
    ax.set_ylabel("Bias (% of true return)", color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, length=0)
    ax.set_ylim(top=ax.get_ylim()[1] + 18)
    ax.legend(frameon=False, loc="upper right", fontsize=16, handletextpad=0.3, markerscale=1.2)
    fig.tight_layout()

    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        path = os.path.join(RESULTS, f"poster_figure3.{ext}")
        fig.savefig(path, transparent=False, **kw)
        print("written", path)


if __name__ == "__main__":
    main()

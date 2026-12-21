from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statistical_tests import (
    paired_comparison,
    holm_correction,
)


HERE = Path(__file__).resolve().parent

DATA_DIR = HERE / "results" / "data"
TABLE_DIR = HERE / "results" / "tables"
FIGURE_DIR = HERE / "results" / "figures"


GAMES = [
    "asterix",
    "breakout",
    "freeway",
    "seaquest",
    "space_invaders",
]

LABELS = {
    "asterix": "Asterix",
    "breakout": "Breakout",
    "freeway": "Freeway",
    "seaquest": "Seaquest",
    "space_invaders": "Space Invaders",
}

COLORS = {
    "dqn": "#d62a2a",
    "double": "#2a78d6",
}

PROTOCOLS = {
    "P1_final": "final_score",
    "P2_best": "best_score",
    "P3_greedy": "greedy_score",
}


def paired_scores(data, game, metric):
    selected = data[data["game"] == game]

    paired = selected.pivot(
        index="seed",
        columns="algorithm",
        values=metric
    ).sort_index()

    if paired[["dqn", "double"]].isna().any().any():
        raise ValueError(
            f"Missing observations for {game}, {metric}"
        )

    if len(paired) != 6:
        raise ValueError(
            f"Expected six seed pairs for {game}"
        )

    return paired


def analyze_protocol(data, protocol, metric):
    results = []

    for game in GAMES:

        paired = paired_scores(
            data,
            game,
            metric
        )

        result = paired_comparison(
            paired["dqn"],
            paired["double"],
            alternative="greater"
        )

        if result["dqn_mean"] > 0:
            improvement = (
                100
                * result["mean_difference"]
                / result["dqn_mean"]
            )
        else:
            improvement = np.nan

        results.append({
            "protocol": protocol,
            "game": game,
            "relative_improvement_pct": improvement,
            **result,
        })

    results = pd.DataFrame(results)

    results["p_holm"] = holm_correction(
        results["p_value"]
    )

    results["permutation_p_holm"] = holm_correction(
        results["permutation_p"]
    )

    results["significant"] = (
        results["p_holm"] < 0.05
    )

    return results


def plot_paired_scores(data, protocol, metric):
    fig, axes = plt.subplots(
        1,
        5,
        figsize=(15, 4.5)
    )

    for ax, game in zip(axes, GAMES):

        paired = paired_scores(
            data,
            game,
            metric
        )

        for _, row in paired.iterrows():
            ax.plot(
                [0, 1],
                [row["dqn"], row["double"]],
                color="gray",
                alpha=0.45,
                linewidth=1
            )

        for x, algorithm in enumerate(["dqn", "double"]):

            values = paired[algorithm]

            ax.scatter(
                np.full(len(values), x),
                values,
                color=COLORS[algorithm],
                s=35,
                zorder=3
            )

            ax.scatter(
                x,
                values.mean(),
                color="black",
                marker="D",
                s=45,
                zorder=4
            )

        ax.set_title(LABELS[game])

        ax.set_xticks(
            [0, 1],
            ["DQN", "DDQN"]
        )

        ax.set_xlim(-0.35, 1.35)

        ax.grid(
            axis="y",
            alpha=0.2
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Mean episodic score")

    fig.suptitle(
        f"Claim C1 - {protocol.replace('_', ' ')}"
    )

    fig.text(
        0.5,
        0.02,
        "Each line connects matched seeds. "
        "Black diamonds represent algorithm means.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.93]
    )

    fig.savefig(
        FIGURE_DIR / f"c1_{protocol}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def print_results(results):
    columns = [
        "game",
        "dqn_mean",
        "double_mean",
        "mean_difference",
        "relative_improvement_pct",
        "ci_low",
        "ci_high",
        "p_value",
        "p_holm",
        "permutation_p",
        "double_higher",
        "significant",
    ]

    print(
        results[columns].round(4).to_string(
            index=False
        )
    )

    wins = results["double_higher"].sum()
    pairs = results["n_pairs"].sum()
    losses = results["dqn_higher"].sum()
    ties = results["ties"].sum()

    print(
        f"\nDDQN wins: {wins}/{pairs}"
        f"\nDQN wins: {losses}/{pairs}"
        f"\nTies: {ties}"
    )


def main():
    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    runs = pd.read_csv(
        DATA_DIR / "runs.csv"
    )

    baseline = runs[
        runs["experiment_type"] == "baseline"
    ].copy()

    assert len(baseline) == 60

    all_results = []

    print("=" * 75)
    print("CLAIM C1 - FINAL POLICY PERFORMANCE")
    print("=" * 75)

    for protocol, metric in PROTOCOLS.items():

        print(f"\n{protocol}")
        print("-" * 75)

        results = analyze_protocol(
            baseline,
            protocol,
            metric
        )

        print_results(results)

        plot_paired_scores(
            baseline,
            protocol,
            metric
        )

        all_results.append(results)

    all_results = pd.concat(
        all_results,
        ignore_index=True
    )

    all_results.to_csv(
        TABLE_DIR / "c1_performance.csv",
        index=False
    )

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
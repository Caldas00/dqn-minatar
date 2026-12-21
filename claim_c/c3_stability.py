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

METRICS = {
    "max_drawdown": "less",
    "relative_drawdown": "less",
    "downside_volatility": "less",
    "late_std": "less",
    "best_final_gap": "less",
    "auc": "greater",
    "late_mean": "greater",
}

SMOOTHING_WINDOW = 5


def maximum_drawdown(scores):
    peaks = np.maximum.accumulate(scores)

    return np.max(peaks - scores)


def relative_drawdown(scores):
    peaks = np.maximum.accumulate(scores)

    valid = peaks > 0

    if not valid.any():
        return np.nan

    drawdowns = (
        peaks[valid] - scores[valid]
    ) / peaks[valid]

    return np.max(drawdowns)


def downside_volatility(scores):
    differences = np.diff(scores)

    return np.maximum(
        0,
        -differences
    ).mean()


def time_averaged_auc(steps, scores):
    area = np.trapezoid(
        scores,
        x=steps
    )

    return area / (steps[-1] - steps[0])


def smooth_scores(scores):
    return (
        pd.Series(scores)
        .rolling(
            window=SMOOTHING_WINDOW,
            center=True,
            min_periods=1
        )
        .mean()
        .to_numpy()
    )


def calculate_run_metrics(evaluations, runs):
    results = []

    for run_id, group in evaluations.groupby("run_id"):

        group = group.sort_values("step")

        steps = group["step"].to_numpy(
            dtype=float
        )

        scores = group["mean_score"].to_numpy(
            dtype=float
        )

        run = runs.loc[
            runs["run_id"] == run_id
        ].iloc[0]

        late = steps > (
            run["total_steps"] - 1_000_000
        )

        for curve_type in ["raw", "smoothed"]:

            curve = (
                scores
                if curve_type == "raw"
                else smooth_scores(scores)
            )

            results.append({
                "run_id": run_id,
                "game": run["game"],
                "algorithm": run["algorithm"],
                "seed": run["seed"],
                "experiment": run["experiment"],
                "curve_type": curve_type,

                "max_drawdown":
                    maximum_drawdown(curve),

                "relative_drawdown":
                    relative_drawdown(curve),

                "downside_volatility":
                    downside_volatility(curve),

                "late_std":
                    curve[late].std(ddof=1),

                "late_mean":
                    curve[late].mean(),

                "auc":
                    time_averaged_auc(steps, curve),

                "best_final_gap":
                    run["best_score"] - run["final_score"],
            })

    return pd.DataFrame(results)


def compare_metrics(per_run):
    results = []

    for curve_type in ["raw", "smoothed"]:

        data = per_run[
            per_run["curve_type"] == curve_type
        ]

        for metric, alternative in METRICS.items():

            # Independent final/best evaluations do not
            # change when the periodic curve is smoothed.
            if curve_type == "smoothed" and metric == "best_final_gap":
                continue

            comparisons = []

            for game in GAMES:

                selected = data[
                    data["game"] == game
                ]

                paired = selected.pivot(
                    index="seed",
                    columns="algorithm",
                    values=metric
                ).sort_index()

                result = paired_comparison(
                    paired["dqn"],
                    paired["double"],
                    alternative=alternative
                )

                favourable = (
                    result["double_higher"]
                    if alternative == "greater"
                    else result["dqn_higher"]
                )

                comparisons.append({
                    "game": game,
                    "metric": metric,
                    "curve_type": curve_type,
                    "alternative": alternative,
                    "double_favourable": favourable,
                    **result,
                })

            comparisons = pd.DataFrame(comparisons)

            comparisons["p_holm"] = holm_correction(
                comparisons["p_value"]
            )

            comparisons["permutation_p_holm"] = holm_correction(
                comparisons["permutation_p"]
            )

            results.append(comparisons)

    return pd.concat(
        results,
        ignore_index=True
    )


def plot_learning_curves(evaluations):
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 8),
        sharex=True
    )

    for ax, game in zip(axes.flat, GAMES):

        game_data = evaluations[
            evaluations["game"] == game
        ]

        for algorithm in ["dqn", "double"]:

            selected = game_data[
                game_data["algorithm"] == algorithm
            ]

            pivot = selected.pivot(
                index="step",
                columns="seed",
                values="mean_score"
            ).sort_index()

            steps = pivot.index.to_numpy() / 1e6

            values = pivot.to_numpy()

            median = np.median(values, axis=1)

            lower = np.percentile(
                values, 10, axis=1
            )

            upper = np.percentile(
                values, 90, axis=1
            )

            ax.plot(
                steps,
                median,
                color=COLORS[algorithm],
                linewidth=1.6,
                label=(
                    "DQN"
                    if algorithm == "dqn"
                    else "Double DQN"
                )
            )

            ax.fill_between(
                steps,
                lower,
                upper,
                color=COLORS[algorithm],
                alpha=0.14
            )

        ax.set_title(LABELS[game])
        ax.set_xlabel("Training steps (millions)")
        ax.set_ylabel("Mean episodic score")
        ax.grid(alpha=0.2)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes.flat[5].axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(0.92, 0.18),
        frameon=False
    )

    fig.suptitle(
        "Policy performance throughout training"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        FIGURE_DIR / "c3_learning_curves.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_metric(per_run, metric, ylabel):
    fig, axes = plt.subplots(
        1,
        5,
        figsize=(15, 4.5)
    )

    raw = per_run[
        per_run["curve_type"] == "raw"
    ]

    for ax, game in zip(axes, GAMES):

        selected = raw[
            raw["game"] == game
        ]

        paired = selected.pivot(
            index="seed",
            columns="algorithm",
            values=metric
        )

        for _, row in paired.iterrows():

            ax.plot(
                [0, 1],
                [row["dqn"], row["double"]],
                color="gray",
                alpha=0.4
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
                marker="D",
                color="black",
                s=45,
                zorder=4
            )

        ax.set_title(LABELS[game])

        ax.set_xticks(
            [0, 1],
            ["DQN", "DDQN"]
        )

        ax.set_xlim(-0.35, 1.35)
        ax.grid(axis="y", alpha=0.2)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel(ylabel)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"c3_{metric}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def print_results(results, metric, curve_type):
    selected = results[
        (results["metric"] == metric)
        & (results["curve_type"] == curve_type)
    ]

    print(f"\n{metric.upper()} - {curve_type}")
    print("-" * 75)

    columns = [
        "game",
        "dqn_mean",
        "double_mean",
        "mean_difference",
        "ci_low",
        "ci_high",
        "p_value",
        "p_holm",
        "double_favourable",
    ]

    print(
        selected[columns]
        .round(4)
        .to_string(index=False)
    )

    wins = selected["double_favourable"].sum()
    pairs = selected["n_pairs"].sum()

    print(f"\nFavourable DDQN pairs: {wins}/{pairs}")


def main():
    runs = pd.read_csv(
        DATA_DIR / "runs.csv"
    )

    evaluations = pd.read_csv(
        DATA_DIR / "evaluations.csv"
    )

    runs = runs[
        runs["experiment_type"] == "baseline"
    ].copy()

    evaluations = evaluations[
        (evaluations["experiment_type"] == "baseline")
        & (evaluations["step"] < evaluations["total_steps"])
    ].copy()

    assert len(runs) == 60
    assert len(evaluations) == 5940

    per_run = calculate_run_metrics(
        evaluations,
        runs
    )

    results = compare_metrics(per_run)

    per_run.to_csv(
        TABLE_DIR / "c3_per_run_metrics.csv",
        index=False
    )

    results.to_csv(
        TABLE_DIR / "c3_statistical_results.csv",
        index=False
    )

    print("=" * 75)
    print("CLAIM C3 - POLICY STABILITY")
    print("=" * 75)

    for metric in METRICS:

        print_results(
            results,
            metric,
            "raw"
        )

    print_results(
        results,
        "max_drawdown",
        "smoothed"
    )

    print_results(
        results,
        "relative_drawdown",
        "smoothed"
    )

    plot_learning_curves(evaluations)

    plot_metric(
        per_run,
        "max_drawdown",
        "Maximum drawdown"
    )

    plot_metric(
        per_run,
        "relative_drawdown",
        "Relative maximum drawdown"
    )

    plot_metric(
        per_run,
        "auc",
        "Time-averaged performance"
    )

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
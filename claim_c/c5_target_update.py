from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statistical_tests import (
    paired_comparison,
    holm_correction,
)

from noise_experiments import build_metrics
from c4_bias_performance import lagged_spearman


HERE = Path(__file__).resolve().parent

DATA_DIR = HERE / "results" / "data"
TABLE_DIR = HERE / "results" / "tables"
FIGURE_DIR = HERE / "results" / "figures"

INTERVALS = [4000, 12000]

COLORS = {
    "dqn": "#d62a2a",
    "double": "#2a78d6",
}

METRICS = {
    "final_score": "greater",
    "best_score": "greater",
    "greedy_score": "greater",
    "auc": "greater",
    "late_mean": "greater",
    "max_drawdown": "less",
    "relative_drawdown": "less",
    "downside_volatility": "less",
    "final_bias": "less",
    "late_bias": "less",
    "greedy_bias": "less",
}

PRIMARY_METRICS = [
    "final_score",
    "final_bias",
]


def load_experiments():

    runs = pd.read_csv(
        DATA_DIR / "runs.csv"
    )

    evaluations = pd.read_csv(
        DATA_DIR / "evaluations.csv"
    )

    runs = runs[
        (runs["game"] == "asterix")
        & runs["experiment_type"].isin(
            ["baseline", "target_update"]
        )
    ].copy()

    evaluations = evaluations[
        evaluations["run_id"].isin(runs["run_id"])
        & (
            evaluations["step"]
            < evaluations["total_steps"]
        )
    ].copy()

    assert len(runs) == 24
    assert len(evaluations) == 2376

    assert set(runs["target_update"]) == {
        4000, 12000
    }

    comparison_fields = [
        "game",
        "total_steps",
        "reward_noise",
        "gamma",
        "learning_rate",
        "network",
        "batch_size",
        "buffer_size",
        "eval_every",
        "eval_episodes",
        "eval_epsilon",
        "eval_max_steps",
        "final_eval_episodes",
    ]

    for field in comparison_fields:

        if runs[field].nunique(dropna=False) != 1:

            raise ValueError(
                f"Unexpected configuration difference: "
                f"{field}"
            )

    return runs, evaluations


def get_pairs(data, interval, metric):

    selected = data[
        data["target_update"] == interval
    ]

    pairs = selected.pivot(
        index="seed",
        columns="algorithm",
        values=metric
    ).sort_index()

    assert len(pairs) == 6
    assert list(pairs.index) == list(range(6))

    if pairs[["dqn", "double"]].isna().any().any():

        raise ValueError(
            f"Missing values: {interval}, {metric}"
        )

    return pairs


def favourable_count(comparison, alternative):

    if alternative == "greater":
        return comparison["double_higher"]

    return comparison["dqn_higher"]


def analyze_algorithm_effects(data):

    results = []

    for metric, alternative in METRICS.items():

        for interval in INTERVALS:

            pairs = get_pairs(
                data,
                interval,
                metric
            )

            comparison = paired_comparison(
                pairs["dqn"],
                pairs["double"],
                alternative=alternative
            )

            results.append({
                "metric": metric,
                "target_update": interval,
                "alternative": alternative,

                "double_favourable":
                    favourable_count(
                        comparison,
                        alternative
                    ),

                **comparison,
            })

    return pd.DataFrame(results)


def analyze_target_update_effects(data):

    results = []

    for metric in METRICS:

        baseline = get_pairs(
            data,
            4000,
            metric
        )

        tuned = get_pairs(
            data,
            12000,
            metric
        )

        for algorithm in ["dqn", "double"]:

            comparison = paired_comparison(
                baseline[algorithm],
                tuned[algorithm],
                alternative="two-sided"
            )

            results.append({
                "metric": metric,
                "algorithm": algorithm,

                "baseline_mean":
                    comparison["dqn_mean"],

                "tuned_mean":
                    comparison["double_mean"],

                "mean_change":
                    comparison["mean_difference"],

                "ci_low":
                    comparison["ci_low"],

                "ci_high":
                    comparison["ci_high"],

                "p_value":
                    comparison["p_value"],

                "permutation_p":
                    comparison["permutation_p"],
            })

    return pd.DataFrame(results)


def analyze_interactions(data):

    results = []

    for metric, alternative in METRICS.items():

        baseline = get_pairs(
            data,
            4000,
            metric
        )

        tuned = get_pairs(
            data,
            12000,
            metric
        )

        dqn_change = (
            tuned["dqn"] - baseline["dqn"]
        )

        double_change = (
            tuned["double"] - baseline["double"]
        )

        baseline_effect = (
            baseline["double"] - baseline["dqn"]
        )

        tuned_effect = (
            tuned["double"] - tuned["dqn"]
        )

        comparison = paired_comparison(
            dqn_change,
            double_change,
            alternative=alternative
        )

        results.append({
            "metric": metric,
            "alternative": alternative,

            "baseline_algorithm_effect":
                baseline_effect.mean(),

            "tuned_algorithm_effect":
                tuned_effect.mean(),

            "dqn_target_update_effect":
                dqn_change.mean(),

            "double_target_update_effect":
                double_change.mean(),

            "interaction_effect":
                comparison["mean_difference"],

            "double_favourable":
                favourable_count(
                    comparison,
                    alternative
                ),

            **comparison,
        })

    results = pd.DataFrame(results)

    results["p_holm_primary"] = np.nan
    results["permutation_p_holm_primary"] = np.nan

    primary = results["metric"].isin(
        PRIMARY_METRICS
    )

    results.loc[primary, "p_holm_primary"] = (
        holm_correction(
            results.loc[primary, "p_value"]
        )
    )

    results.loc[
        primary,
        "permutation_p_holm_primary"
    ] = holm_correction(
        results.loc[primary, "permutation_p"]
    )

    return results


def analyze_temporal_relationship(evaluations):

    results = []

    for run_id, group in evaluations.groupby("run_id"):

        group = group.sort_values("step")

        scores = group["mean_score"].to_numpy()

        for variable in [
            "bias",
            "mean_maxq",
            "mean_return",
        ]:

            values = group[variable].to_numpy()

            for lag in [0, 1, 2]:

                results.append({
                    "run_id": run_id,

                    "algorithm":
                        group["algorithm"].iloc[0],

                    "seed":
                        group["seed"].iloc[0],

                    "target_update":
                        group["target_update"].iloc[0],

                    "variable": variable,
                    "lag": lag,

                    "rho": lagged_spearman(
                        values,
                        scores,
                        lag
                    ),
                })

    return pd.DataFrame(results)


def plot_learning_curves(evaluations):

    metrics = [
        ("mean_score", "Mean episodic score"),
        ("mean_maxq", "Estimated maximum Q"),
        ("bias", "Signed estimation bias"),
    ]

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(12, 10),
        sharex=True,
        sharey="row"
    )

    for row, (metric, label) in enumerate(metrics):

        for col, interval in enumerate(INTERVALS):

            ax = axes[row, col]

            for algorithm in ["dqn", "double"]:

                selected = evaluations[
                    (
                        evaluations["target_update"]
                        == interval
                    )
                    & (
                        evaluations["algorithm"]
                        == algorithm
                    )
                ]

                pivot = selected.pivot(
                    index="step",
                    columns="seed",
                    values=metric
                ).sort_index()

                steps = pivot.index.to_numpy() / 1e6

                values = pivot.to_numpy()

                median = np.median(
                    values,
                    axis=1
                )

                lower = np.percentile(
                    values,
                    10,
                    axis=1
                )

                upper = np.percentile(
                    values,
                    90,
                    axis=1
                )

                ax.plot(
                    steps,
                    median,
                    color=COLORS[algorithm],
                    linewidth=1.5,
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
                    alpha=0.15
                )

            if row == 0:

                ax.set_title(
                    f"Target update: {interval:,} steps"
                )

            if col == 0:
                ax.set_ylabel(label)

            if row == 2:
                ax.set_xlabel(
                    "Training steps (millions)"
                )

            if metric == "bias":

                ax.axhline(
                    0,
                    color="gray",
                    linewidth=0.8
                )

            ax.grid(alpha=0.2)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    axes[0, 0].legend(frameon=False)

    fig.suptitle(
        "Asterix: Effect of target network "
        "synchronization frequency"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(
        FIGURE_DIR / "c5_learning_curves.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_interactions(data):

    metrics = [
        ("final_score", "Final score"),
        ("auc", "Time-averaged performance"),
        ("max_drawdown", "Maximum drawdown"),
        ("final_bias", "Final signed bias"),
        ("late_bias", "Late-training signed bias"),
        ("greedy_bias", "Greedy signed bias"),
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 8)
    )

    for ax, (metric, label) in zip(
        axes.flat,
        metrics
    ):

        for algorithm in ["dqn", "double"]:

            selected = data[
                data["algorithm"] == algorithm
            ]

            summary = (
                selected.groupby("target_update")[metric]
                .agg(["mean", "sem"])
                .sort_index()
            )

            ax.errorbar(
                summary.index / 1000,
                summary["mean"],
                yerr=summary["sem"],
                marker="o",
                capsize=4,
                linewidth=1.8,
                color=COLORS[algorithm],
                label=(
                    "DQN"
                    if algorithm == "dqn"
                    else "Double DQN"
                )
            )

        ax.set_xticks([4, 12])

        ax.set_xlabel(
            "Target update interval (thousands)"
        )

        ax.set_ylabel(label)

        ax.grid(alpha=0.2)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes.flat[0].legend(frameon=False)

    fig.suptitle(
        "Asterix: Algorithm × target update interaction"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        FIGURE_DIR / "c5_interactions.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    runs, evaluations = load_experiments()

    metrics = build_metrics(
        runs,
        evaluations
    )

    algorithm_effects = analyze_algorithm_effects(
        metrics
    )

    target_effects = analyze_target_update_effects(
        metrics
    )

    interactions = analyze_interactions(
        metrics
    )

    temporal = analyze_temporal_relationship(
        evaluations
    )

    metrics.to_csv(
        TABLE_DIR / "c5_per_run_metrics.csv",
        index=False
    )

    algorithm_effects.to_csv(
        TABLE_DIR / "c5_algorithm_effects.csv",
        index=False
    )

    target_effects.to_csv(
        TABLE_DIR / "c5_target_update_effects.csv",
        index=False
    )

    interactions.to_csv(
        TABLE_DIR / "c5_interactions.csv",
        index=False
    )

    temporal.to_csv(
        TABLE_DIR / "c5_temporal_correlations.csv",
        index=False
    )

    print("=" * 90)
    print("CLAIM C5 - TARGET NETWORK UPDATE FREQUENCY")
    print("=" * 90)

    print("\nALGORITHM EFFECTS")
    print("-" * 90)

    columns = [
        "metric",
        "target_update",
        "dqn_mean",
        "double_mean",
        "mean_difference",
        "double_favourable",
        "p_value",
        "permutation_p",
    ]

    print(
        algorithm_effects[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nTARGET UPDATE EFFECTS")
    print("-" * 90)

    print(
        target_effects
        .round(4)
        .to_string(index=False)
    )

    print("\nINTERACTION EFFECTS")
    print("-" * 90)

    columns = [
        "metric",
        "baseline_algorithm_effect",
        "tuned_algorithm_effect",
        "interaction_effect",
        "ci_low",
        "ci_high",
        "p_value",
        "p_holm_primary",
        "permutation_p",
        "permutation_p_holm_primary",
        "double_favourable",
    ]

    print(
        interactions[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nNON-OVERLAPPING BIAS CORRELATIONS")
    print("-" * 90)

    summary = (
        temporal[
            (temporal["variable"] == "bias")
            & (temporal["lag"] == 2)
        ]
        .groupby([
            "target_update",
            "algorithm"
        ])["rho"]
        .agg(["mean", "median"])
    )

    print(
        summary.round(4).to_string()
    )

    plot_learning_curves(evaluations)

    plot_interactions(metrics)

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
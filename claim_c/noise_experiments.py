from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statistical_tests import (
    paired_comparison,
    holm_correction,
)

from c3_stability import calculate_run_metrics
from c4_bias_performance import lagged_spearman


HERE = Path(__file__).resolve().parent

DATA_DIR = HERE / "results" / "data"
TABLE_DIR = HERE / "results" / "tables"
FIGURE_DIR = HERE / "results" / "figures"


GAMES = ["asterix", "breakout"]

COLORS = {
    "dqn": "#d62a2a",
    "double": "#2a78d6",
}

METRICS = {
    "final_score": "greater",
    "best_score": "greater",
    "auc": "greater",
    "late_mean": "greater",
    "max_drawdown": "less",
    "relative_drawdown": "less",
    "downside_volatility": "less",
    "final_bias": "less",
    "late_bias": "less",
}

PRIMARY_METRICS = [
    "final_score",
    "max_drawdown",
]

INTERACTION_ALTERNATIVES = {
    "greater": "greater",
    "less": "less",
}


def load_experiments():

    runs = pd.read_csv(
        DATA_DIR / "runs.csv"
    )

    evaluations = pd.read_csv(
        DATA_DIR / "evaluations.csv"
    )

    runs = runs[
        runs["game"].isin(GAMES)
        & runs["experiment_type"].isin(
            ["baseline", "reward_noise"]
        )
    ].copy()

    evaluations = evaluations[
        evaluations["run_id"].isin(runs["run_id"])
        & (evaluations["step"] < evaluations["total_steps"])
    ].copy()

    assert len(runs) == 60
    assert len(evaluations) == 5940

    comparison_fields = [
        "game",
        "total_steps",
        "target_update",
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

    for game, group in runs.groupby("game"):
        for field in comparison_fields:
            if group[field].nunique(dropna=False) != 1:
                raise ValueError(
                    f"Unexpected configuration difference: "
                    f"{game}, {field}"
                )

    return runs, evaluations


def build_metrics(runs, evaluations):

    stability = calculate_run_metrics(
        evaluations,
        runs
    )

    stability = stability[
        stability["curve_type"] == "raw"
    ].copy()

    selected_columns = [
        "run_id",
        "auc",
        "late_mean",
        "max_drawdown",
        "relative_drawdown",
        "downside_volatility",
        "late_std",
        "best_final_gap",
    ]

    result = runs.merge(
        stability[selected_columns],
        on="run_id",
        validate="one_to_one"
    )

    late = evaluations[
        evaluations["step"]
        > evaluations["total_steps"] - 1_000_000
    ]

    late_bias = (
        late.groupby("run_id")["bias"]
        .mean()
        .rename("late_bias")
        .reset_index()
    )

    result = result.merge(
        late_bias,
        on="run_id",
        validate="one_to_one"
    )

    return result


def get_pairs(data, game, noise, metric):

    selected = data[
        (data["game"] == game)
        & np.isclose(data["reward_noise"], noise)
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
            f"Missing values: {game}, {noise}, {metric}"
        )

    return pairs


def analyze_algorithm_effects(data):

    results = []

    for game in GAMES:

        noise_levels = sorted(
            data.loc[
                data["game"] == game,
                "reward_noise"
            ].unique()
        )

        for metric, alternative in METRICS.items():

            for noise in noise_levels:

                pairs = get_pairs(
                    data,
                    game,
                    noise,
                    metric
                )

                comparison = paired_comparison(
                    pairs["dqn"],
                    pairs["double"],
                    alternative=alternative
                )

                favourable = (
                    comparison["double_higher"]
                    if alternative == "greater"
                    else comparison["dqn_higher"]
                )

                results.append({
                    "game": game,
                    "reward_noise": noise,
                    "metric": metric,
                    "alternative": alternative,
                    "double_favourable": favourable,
                    **comparison,
                })

    return pd.DataFrame(results)


def analyze_interactions(data):

    results = []

    for game in GAMES:

        noise_levels = sorted(
            data.loc[
                (data["game"] == game)
                & (data["reward_noise"] > 0),
                "reward_noise"
            ].unique()
        )

        for metric, alternative in METRICS.items():

            baseline = get_pairs(
                data,
                game,
                0.0,
                metric
            )

            baseline_effect = (
                baseline["double"] - baseline["dqn"]
            )

            for noise in noise_levels:

                noisy = get_pairs(
                    data,
                    game,
                    noise,
                    metric
                )

                noisy_effect = (
                    noisy["double"] - noisy["dqn"]
                )

                dqn_change = (
                    noisy["dqn"] - baseline["dqn"]
                )

                double_change = (
                    noisy["double"] - baseline["double"]
                )

                comparison = paired_comparison(
                    dqn_change,
                    double_change,
                    alternative=alternative
                )

                interaction = comparison["mean_difference"]

                favourable = (
                    comparison["double_higher"]
                    if alternative == "greater"
                    else comparison["dqn_higher"]
                )

                results.append({
                    "game": game,
                    "reward_noise": noise,
                    "metric": metric,
                    "alternative": alternative,

                    "baseline_algorithm_effect":
                        baseline_effect.mean(),

                    "noisy_algorithm_effect":
                        noisy_effect.mean(),

                    "interaction_effect":
                        interaction,

                    "double_favourable":
                        favourable,

                    **comparison,
                })

    results = pd.DataFrame(results)

    results["p_holm"] = np.nan

    for metric, group in results.groupby("metric"):

        results.loc[group.index, "p_holm"] = (
            holm_correction(group["p_value"])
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
                    "game": group["game"].iloc[0],
                    "algorithm": group["algorithm"].iloc[0],
                    "seed": group["seed"].iloc[0],
                    "reward_noise":
                        group["reward_noise"].iloc[0],
                    "variable": variable,
                    "lag": lag,

                    "rho": lagged_spearman(
                        values,
                        scores,
                        lag
                    ),
                })

    return pd.DataFrame(results)


def plot_noise_learning_curves(evaluations):

    configurations = (
        evaluations[["game", "reward_noise"]]
        .drop_duplicates()
        .sort_values(["game", "reward_noise"])
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 8),
        sharex=True
    )

    for ax, config in zip(
        axes.flat,
        configurations.itertuples(index=False)
    ):

        for algorithm in ["dqn", "double"]:

            selected = evaluations[
                (evaluations["game"] == config.game)
                & np.isclose(
                    evaluations["reward_noise"],
                    config.reward_noise
                )
                & (evaluations["algorithm"] == algorithm)
            ]

            pivot = selected.pivot(
                index="step",
                columns="seed",
                values="mean_score"
            ).sort_index()

            x = pivot.index.to_numpy() / 1e6
            values = pivot.to_numpy()

            median = np.median(values, axis=1)

            lower = np.percentile(
                values, 10, axis=1
            )

            upper = np.percentile(
                values, 90, axis=1
            )

            ax.plot(
                x,
                median,
                color=COLORS[algorithm],
                label=(
                    "DQN"
                    if algorithm == "dqn"
                    else "Double DQN"
                )
            )

            ax.fill_between(
                x,
                lower,
                upper,
                color=COLORS[algorithm],
                alpha=0.15
            )

        ax.set_title(
            f"{config.game.capitalize()}, "
            f"noise = {config.reward_noise}"
        )

        ax.set_xlabel("Training steps (millions)")
        ax.set_ylabel("Mean episodic score")
        ax.grid(alpha=0.2)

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
        "Policy performance under noisy training rewards"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        FIGURE_DIR / "noise_learning_curves.png",
        dpi=200
    )

    plt.close(fig)


def plot_noise_metrics(data):

    metrics = [
        ("final_score", "Final score"),
        ("max_drawdown", "Maximum drawdown"),
        ("final_bias", "Final signed bias"),
        ("auc", "Time-averaged performance"),
    ]

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(10, 13)
    )

    for row, (metric, label) in enumerate(metrics):

        for col, game in enumerate(GAMES):

            ax = axes[row, col]

            selected = data[
                data["game"] == game
            ]

            for algorithm in ["dqn", "double"]:

                subset = selected[
                    selected["algorithm"] == algorithm
                ]

                summary = (
                    subset.groupby("reward_noise")[metric]
                    .agg(["mean", "sem"])
                    .sort_index()
                )

                ax.errorbar(
                    summary.index,
                    summary["mean"],
                    yerr=summary["sem"],
                    marker="o",
                    capsize=4,
                    color=COLORS[algorithm],
                    label=algorithm
                )

            ax.set_title(game.capitalize())
            ax.set_ylabel(label)
            ax.set_xlabel("Reward noise standard deviation")
            ax.grid(alpha=0.2)

    axes[0, 0].legend(frameon=False)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "noise_metric_comparison.png",
        dpi=200
    )

    plt.close(fig)


def main():

    runs, evaluations = load_experiments()

    metrics = build_metrics(
        runs,
        evaluations
    )

    effects = analyze_algorithm_effects(metrics)

    interactions = analyze_interactions(metrics)

    temporal = analyze_temporal_relationship(
        evaluations
    )

    metrics.to_csv(
        TABLE_DIR / "noise_per_run_metrics.csv",
        index=False
    )

    effects.to_csv(
        TABLE_DIR / "noise_algorithm_effects.csv",
        index=False
    )

    interactions.to_csv(
        TABLE_DIR / "noise_interactions.csv",
        index=False
    )

    temporal.to_csv(
        TABLE_DIR / "noise_temporal_correlations.csv",
        index=False
    )

    print("=" * 85)
    print("CLAIM C - REWARD NOISE EXPERIMENTS")
    print("=" * 85)

    for metric in METRICS:

        print(f"\n{metric.upper()}")
        print("-" * 85)

        selected = effects[
            effects["metric"] == metric
        ]

        columns = [
            "game",
            "reward_noise",
            "dqn_mean",
            "double_mean",
            "mean_difference",
            "double_favourable",
            "p_value",
        ]

        print(
            selected[columns]
            .round(4)
            .to_string(index=False)
        )

    print("\nINTERACTION EFFECTS")
    print("-" * 85)

    for metric in METRICS:

        print(f"\n{metric.upper()}")

        selected = interactions[
            interactions["metric"] == metric
        ]

        columns = [
            "game",
            "reward_noise",
            "baseline_algorithm_effect",
            "noisy_algorithm_effect",
            "interaction_effect",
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

    print("\nNON-OVERLAPPING BIAS CORRELATIONS")
    print("-" * 85)

    summary = (
        temporal[
            (temporal["variable"] == "bias")
            & (temporal["lag"] == 2)
        ]
        .groupby([
            "game",
            "reward_noise",
            "algorithm"
        ])["rho"]
        .agg(["mean", "median"])
    )

    print(summary.round(4).to_string())

    plot_noise_learning_curves(evaluations)
    plot_noise_metrics(metrics)

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
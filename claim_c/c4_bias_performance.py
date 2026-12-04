from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

from statistical_tests import holm_correction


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

VARIABLES = [
    "bias",
    "mean_maxq",
    "mean_return",
]

LAGS = [0, 1, 2, 3, 5]

PRIMARY_VARIABLE = "bias"
PRIMARY_LAG = 1


def lagged_spearman(x, y, lag=0):
    """
    Correlation between changes in x and
    subsequent changes in y.
    """

    x = np.diff(np.asarray(x, dtype=float))
    y = np.diff(np.asarray(y, dtype=float))

    if lag > 0:
        x = x[:-lag]
        y = y[lag:]

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan

    if np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan

    return float(
        stats.spearmanr(x, y).statistic
    )


def calculate_correlations(evaluations):
    results = []

    for run_id, group in evaluations.groupby("run_id"):

        group = group.sort_values("step")

        scores = group["mean_score"].to_numpy()

        metadata = group.iloc[0]

        for variable in VARIABLES:

            values = group[variable].to_numpy()

            for lag in LAGS:

                rho = lagged_spearman(
                    values,
                    scores,
                    lag
                )

                results.append({
                    "run_id": run_id,
                    "game": metadata["game"],
                    "algorithm": metadata["algorithm"],
                    "seed": metadata["seed"],
                    "experiment": metadata["experiment"],
                    "variable": variable,
                    "lag": lag,
                    "lag_steps": lag * metadata["eval_every"],
                    "rho": rho,
                    "n_transitions": len(group) - 1 - lag,
                })

    return pd.DataFrame(results)


def negative_sign_test(values):

    values = np.asarray(values, dtype=float)

    values = values[np.isfinite(values)]

    negative = int((values < 0).sum())
    positive = int((values > 0).sum())
    ties = int((values == 0).sum())

    n = negative + positive

    p_value = (
        stats.binomtest(
            negative,
            n,
            p=0.5,
            alternative="greater"
        ).pvalue
        if n > 0
        else np.nan
    )

    return {
        "n_valid": len(values),
        "negative": negative,
        "positive": positive,
        "ties": ties,
        "sign_test_p": p_value,
    }


def aggregate_correlations(per_run):

    results = []

    grouping = [
        "variable",
        "lag",
        "game",
        "algorithm"
    ]

    for keys, group in per_run.groupby(grouping):

        variable, lag, game, algorithm = keys

        values = group["rho"].dropna().to_numpy()

        sign_results = negative_sign_test(values)

        results.append({
            "variable": variable,
            "lag": lag,
            "game": game,
            "algorithm": algorithm,
            "mean_rho": (
                values.mean()
                if len(values) else np.nan
            ),
            "median_rho": (
                np.median(values)
                if len(values) else np.nan
            ),
            "std_rho": (
                values.std(ddof=1)
                if len(values) > 1 else np.nan
            ),
            **sign_results,
        })

    results = pd.DataFrame(results)

    results["p_holm_primary"] = np.nan

    primary = (
        (results["variable"] == PRIMARY_VARIABLE)
        & (results["lag"] == PRIMARY_LAG)
        & results["sign_test_p"].notna()
    )

    results.loc[primary, "p_holm_primary"] = (
        holm_correction(
            results.loc[primary, "sign_test_p"]
        )
    )

    return results


def plot_joint_trajectories(evaluations):

    metrics = [
        ("mean_maxq", "Estimated max Q"),
        ("mean_return", "Observed discounted return"),
        ("bias", "Signed estimation bias"),
        ("mean_score", "Mean episodic score"),
    ]

    fig, axes = plt.subplots(
        4,
        5,
        figsize=(19, 11),
        sharex=True
    )

    for col, game in enumerate(GAMES):

        for row, (metric, label) in enumerate(metrics):

            ax = axes[row, col]

            for algorithm in ["dqn", "double"]:

                selected = evaluations[
                    (evaluations["game"] == game)
                    & (evaluations["algorithm"] == algorithm)
                ]

                pivot = selected.pivot(
                    index="step",
                    columns="seed",
                    values=metric
                ).sort_index()

                x = pivot.index.to_numpy() / 1e6
                values = pivot.to_numpy()

                median = np.median(values, axis=1)
                lower = np.percentile(values, 10, axis=1)
                upper = np.percentile(values, 90, axis=1)

                ax.plot(
                    x,
                    median,
                    color=COLORS[algorithm],
                    linewidth=1.4,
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
                    alpha=0.13
                )

            if row == 0:
                ax.set_title(LABELS[game])

            if col == 0:
                ax.set_ylabel(label)

            if row == 3:
                ax.set_xlabel("Training steps (millions)")

            if metric == "bias":
                ax.axhline(
                    0,
                    color="black",
                    linewidth=0.7
                )

            ax.grid(alpha=0.15)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.96),
        frameon=False
    )

    fig.suptitle(
        "Value estimation and policy performance",
        fontsize=15
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.92]
    )

    fig.savefig(
        FIGURE_DIR / "c4_joint_trajectories.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_primary_correlations(per_run):

    selected = per_run[
        (per_run["variable"] == PRIMARY_VARIABLE)
        & (per_run["lag"] == PRIMARY_LAG)
    ]

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(15, 4.5),
        sharey=True
    )

    for ax, game in zip(axes, GAMES):

        game_data = selected[
            selected["game"] == game
        ]

        for x, algorithm in enumerate(["dqn", "double"]):

            values = (
                game_data.loc[
                    game_data["algorithm"] == algorithm,
                    "rho"
                ]
                .dropna()
                .to_numpy()
            )

            jitter = np.linspace(
                -0.06,
                0.06,
                len(values)
            )

            ax.scatter(
                x + jitter,
                values,
                color=COLORS[algorithm],
                s=35,
                zorder=3
            )

            if len(values):

                ax.scatter(
                    x,
                    np.median(values),
                    marker="D",
                    color="black",
                    s=45,
                    zorder=4
                )

        ax.axhline(
            0,
            color="gray",
            linestyle="--",
            linewidth=1
        )

        ax.set_title(LABELS[game])

        ax.set_xticks(
            [0, 1],
            ["DQN", "DDQN"]
        )

        ax.set_ylim(-1, 1)
        ax.set_xlim(-0.35, 1.35)

        ax.grid(axis="y", alpha=0.2)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Spearman correlation")

    fig.suptitle(
        "Association between bias changes "
        "and subsequent score changes"
    )

    fig.text(
        0.5,
        0.02,
        "Each point represents one training run. "
        "Black diamonds represent medians.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.92]
    )

    fig.savefig(
        FIGURE_DIR / "c4_primary_correlations.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_lag_sensitivity(aggregated):

    fig, axes = plt.subplots(
        3,
        5,
        figsize=(16, 9),
        sharex=True,
        sharey=True
    )

    for row, variable in enumerate(VARIABLES):

        for col, game in enumerate(GAMES):

            ax = axes[row, col]

            for algorithm in ["dqn", "double"]:

                selected = aggregated[
                    (aggregated["variable"] == variable)
                    & (aggregated["game"] == game)
                    & (aggregated["algorithm"] == algorithm)
                ].sort_values("lag")

                ax.plot(
                    selected["lag"],
                    selected["median_rho"],
                    marker="o",
                    color=COLORS[algorithm],
                    linewidth=1.5
                )

            ax.axhline(
                0,
                color="gray",
                linestyle="--",
                linewidth=0.8
            )

            ax.set_xticks(LAGS)
            ax.set_ylim(-1, 1)

            if row == 0:
                ax.set_title(LABELS[game])

            if col == 0:
                ax.set_ylabel(variable)

            if row == 2:
                ax.set_xlabel("Evaluation lag")

            ax.grid(alpha=0.15)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Sensitivity of bias-performance associations "
        "to evaluation lag"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        FIGURE_DIR / "c4_lag_sensitivity.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def print_summary(aggregated, variable, lag):

    selected = aggregated[
        (aggregated["variable"] == variable)
        & (aggregated["lag"] == lag)
    ]

    print(f"\nVARIABLE: {variable} | LAG: {lag}")
    print("-" * 85)

    columns = [
        "game",
        "algorithm",
        "mean_rho",
        "median_rho",
        "negative",
        "positive",
        "ties",
        "sign_test_p",
    ]

    if variable == PRIMARY_VARIABLE and lag == PRIMARY_LAG:
        columns.append("p_holm_primary")

    print(
        selected[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nDescriptive counts across games:")

    summary = selected.groupby("algorithm")[
        ["negative", "positive", "ties", "n_valid"]
    ].sum()

    print(summary.to_string())


def main():

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    evaluations = pd.read_csv(
        DATA_DIR / "evaluations.csv"
    )

    baseline = evaluations[
        (evaluations["experiment_type"] == "baseline")
        & (evaluations["step"] < evaluations["total_steps"])
    ].copy()

    assert len(baseline) == 5940
    assert baseline["run_id"].nunique() == 60

    per_run = calculate_correlations(baseline)

    aggregated = aggregate_correlations(per_run)

    per_run.to_csv(
        TABLE_DIR / "c4_per_run_correlations.csv",
        index=False
    )

    aggregated.to_csv(
        TABLE_DIR / "c4_correlation_summary.csv",
        index=False
    )

    print("=" * 85)
    print("CLAIM C4 - BIAS AND POLICY PERFORMANCE")
    print("=" * 85)

    print("\nPRIMARY ANALYSIS")

    print_summary(
        aggregated,
        "bias",
        1
    )

    print("\nSECONDARY ANALYSES")

    for variable, lag in [
        ("bias", 0),
        ("mean_maxq", 0),
        ("mean_maxq", 1),
        ("mean_return", 0),
        ("mean_return", 1),
    ]:

        print_summary(
            aggregated,
            variable,
            lag
        )

    print("\nUndefined correlations:")

    print(
        per_run["rho"].isna().sum()
    )

    plot_joint_trajectories(baseline)
    plot_primary_correlations(per_run)
    plot_lag_sensitivity(aggregated)

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
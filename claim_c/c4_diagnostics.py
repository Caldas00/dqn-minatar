from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent

DATA_DIR = HERE / "results" / "data"
TABLE_DIR = HERE / "results" / "tables"


def correlation(x, y):
    return float(spearmanr(x, y).statistic)


def calculate_diagnostics(evaluations):

    results = []

    for run_id, group in evaluations.groupby("run_id"):

        group = group.sort_values("step")

        score = group["mean_score"].to_numpy()
        bias = group["bias"].to_numpy()
        maxq = group["mean_maxq"].to_numpy()
        returns = group["mean_return"].to_numpy()

        ds = np.diff(score)
        db = np.diff(bias)
        dq = np.diff(maxq)
        dg = np.diff(returns)

        # Non-overlapping future score change:
        # Bias change ends at t.
        # Future score change starts at t+1
        # and ends at t+2.
        nonoverlap = correlation(
            db[:-2],
            ds[2:]
        )

        results.append({
            "run_id": run_id,
            "game": group["game"].iloc[0],
            "algorithm": group["algorithm"].iloc[0],
            "seed": group["seed"].iloc[0],

            "score_diff_autocorr":
                correlation(ds[:-1], ds[1:]),

            "return_diff_autocorr":
                correlation(dg[:-1], dg[1:]),

            "bias_vs_score_lag0":
                correlation(db, ds),

            "bias_vs_score_lag1":
                correlation(db[:-1], ds[1:]),

            "bias_vs_score_nonoverlap":
                nonoverlap,

            "maxq_vs_score_nonoverlap":
                correlation(dq[:-2], ds[2:]),

            "return_vs_score_nonoverlap":
                correlation(dg[:-2], ds[2:]),
        })

    return pd.DataFrame(results)


def main():

    evaluations = pd.read_csv(
        DATA_DIR / "evaluations.csv"
    )

    baseline = evaluations[
        (evaluations["experiment_type"] == "baseline")
        & (evaluations["step"] < evaluations["total_steps"])
    ].copy()

    diagnostics = calculate_diagnostics(baseline)

    columns = [
        "score_diff_autocorr",
        "return_diff_autocorr",
        "bias_vs_score_lag0",
        "bias_vs_score_lag1",
        "bias_vs_score_nonoverlap",
        "maxq_vs_score_nonoverlap",
        "return_vs_score_nonoverlap",
    ]

    summary = (
        diagnostics
        .groupby(["game", "algorithm"])[columns]
        .mean()
    )

    print("=" * 85)
    print("CLAIM C4 - TEMPORAL DIAGNOSTICS")
    print("=" * 85)

    print(summary.round(3).to_string())

    print("\nNegative correlations across runs:")

    for column in columns:

        valid = diagnostics[column].dropna()
        negative = (valid < 0).sum()

        print(
            f"{column}: "
            f"{negative}/{len(valid)}"
        )

    diagnostics.to_csv(
        TABLE_DIR / "c4_diagnostics_per_run.csv",
        index=False
    )

    summary.to_csv(
        TABLE_DIR / "c4_diagnostics_summary.csv"
    )


if __name__ == "__main__":
    main()
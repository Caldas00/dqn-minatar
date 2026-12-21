"""Claim 4.3 extension: within-run temporal association between bias changes and
score changes at lags 0..10 (MinAtar baseline runs, 5 games x 2 algorithms x 6 seeds).

Reuses the loader and the exact methodology of
report_completed/claim_c_materials/scripts/common.py (run_metrics):
  db = diff(bias), ds = diff(score) over the uniform 10-episode periodic checkpoints;
  r(lag k) = Spearman(db[:-k], ds[k:])   (lag 0: Spearman(db, ds)).
Lags 0, 1, 2 are checked against the published r_bias_lag0 / r_bias_lag1 /
r_bias_nonoverlap columns. Nothing is retrained or modified; read-only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
SCRIPTS = OUT.parent / "report_completed" / "claim_c_materials" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from common import ALGO_LABEL, COLOR, load_runs, run_metrics, spearman  # noqa: E402

LAGS = range(0, 11)
PUBLISHED = {0: -0.85, 1: 0.37, 2: 0.02}


def lagged(db, ds, k):
    return (db, ds) if k == 0 else (db[:-k], ds[k:])


def summarise(df, keys):
    def agg(g):
        r = g["rho"].dropna()
        return pd.Series(dict(
            n_runs=len(g), n_valid=len(r), mean=r.mean(), median=r.median(),
            sd=r.std(ddof=1), sem=r.std(ddof=1) / np.sqrt(len(r)),
            ci95_lo=r.mean() - 1.96 * r.std(ddof=1) / np.sqrt(len(r)),
            ci95_hi=r.mean() + 1.96 * r.std(ddof=1) / np.sqrt(len(r)),
            n_negative=int((r < 0).sum()), pct_negative=100 * (r < 0).mean(),
            n_aligned_mean=g["n_aligned"].mean(), n_aligned_min=g["n_aligned"].min(),
            n_aligned_total=g["n_aligned"].sum()))
    return df.groupby(keys).apply(agg, include_groups=False).reset_index()


def main():
    runs, periodic = load_runs()
    base = runs[runs.kind == "baseline"]
    rows = []
    for _, r in base.iterrows():
        g = periodic[periodic.run_id == r.run_id]
        db = np.diff(g["bias"].to_numpy(float))
        ds = np.diff(g["mean_score"].to_numpy(float))
        for k in LAGS:
            x, y = lagged(db, ds, k)
            rows.append(dict(run_id=r.run_id, game=r.game, algorithm=r.algorithm,
                             seed=r.seed, lag=k, n_aligned=len(x), rho=spearman(x, y)))
    per_run = pd.DataFrame(rows)
    assert per_run.run_id.nunique() == 60, per_run.run_id.nunique()

    # --- reproduction check against the original pipeline's columns
    ref = run_metrics(base, periodic).set_index("run_id")
    check = []
    for k, col in [(0, "r_bias_lag0"), (1, "r_bias_lag1"), (2, "r_bias_nonoverlap")]:
        mine = per_run[per_run.lag == k].set_index("run_id")["rho"]
        diff = float(np.nanmax(np.abs(mine - ref.loc[mine.index, col])))
        check.append(dict(lag=k, original_column=col, published=PUBLISHED[k],
                          reproduced_mean=mine.mean(), max_abs_run_diff=diff))
    check = pd.DataFrame(check)
    check.to_csv(OUT / "reproduction_check.csv", index=False)
    print(check.to_string(index=False))
    if (check.max_abs_run_diff > 1e-12).any() or \
            (abs(check.reproduced_mean.round(2) - check.published) > 0.005).any():
        sys.exit("Reproduction FAILED: stopping before extension.")

    per_run.to_csv(OUT / "per_run_correlations.csv", index=False)
    overall = summarise(per_run, ["lag"])
    by_ga = summarise(per_run, ["lag", "game", "algorithm"])
    by_algo = summarise(per_run, ["lag", "algorithm"])
    by_game = summarise(per_run, ["lag", "game"])
    overall.to_csv(OUT / "summary_by_lag.csv", index=False)
    by_ga.to_csv(OUT / "summary_by_lag_game_algorithm.csv", index=False)
    pd.concat([by_algo.assign(game="all"), by_game.assign(algorithm="all")]) \
        .to_csv(OUT / "summary_by_lag_marginals.csv", index=False)
    print(overall.round(3).to_string(index=False))

    # --- plot: correlation vs lag, mean +/- 95% CI across runs, per algorithm + pooled
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axhline(0, color="0.3", lw=0.8, zorder=0)
    for algo, off in [("dqn", -0.12), ("double", 0.12)]:
        d = by_algo[by_algo.algorithm == algo]
        ax.errorbar(d.lag + off, d["mean"], yerr=1.96 * d["sem"], fmt="o-", ms=4, lw=1.2,
                    capsize=2.5, color=COLOR[algo], label=f"{ALGO_LABEL[algo]} (30 runs)")
    ax.plot(overall.lag, overall["mean"], "k--", lw=1, label="All runs (60)")
    for k in LAGS:
        r = per_run[per_run.lag == k].rho.dropna()
        ax.scatter(np.full(len(r), k), r, s=4, color="0.6", alpha=0.5, zorder=0, lw=0)
    ax.set_xticks(list(LAGS))
    ax.set_xlabel("Lag k (evaluation intervals)")
    ax.set_ylabel(r"Spearman $\rho(\Delta\mathrm{bias}_t, \Delta\mathrm{score}_{t+k})$")
    ax.set_title("MinAtar: within-run bias–score association vs lag", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "correlation_vs_lag.png", dpi=200)
    fig.savefig(OUT / "correlation_vs_lag.pdf")


if __name__ == "__main__":
    main()

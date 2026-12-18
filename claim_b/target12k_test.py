"""Claim B, supplementary: does copying the target network less often reduce the overestimation? (Asterix)

    python3 claim_b/target12k_test.py        # run from the repository root, after analyze_claim_b.py

Compares, for each algorithm, the default Asterix runs (target network copied every 4,000 steps) with the variant
runs (copied every 12,000 steps). Background: right after a copy, the online and target networks are identical, so
Double DQN briefly behaves like DQN (the paper's reason for the tuned version; in our theory section, the estimator
correlation rho = 1 right after a copy). Copying less often should therefore lower the bias, especially for
Double DQN.

Test: the 4k and 12k runs are DIFFERENT training runs, so they are not paired; a two-sample test is used.
    main   one-sided Welch t-test (unequal variances) of H0: mean bias(12k) >= mean bias(4k) vs H1: 12k lower
    check  one-sided Mann-Whitney U test (no normality assumption)
Both on the absolute bias and on the bias %, because a different target-update period can also change the return
the agent obtains, which changes the scale of the absolute bias. Measures M2 (primary for comparisons), M3, M1.

Outputs in claim_b/results/: target12k_tests.csv and target12k_tests.md.
"""
import csv
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

DEFAULT, VARIANT = "runs_paper_asterix", "runs_tuned_asterix"   # target update every 4,000 vs 12,000 steps
ALGOS = [("dqn", "DQN"), ("double", "Double DQN")]
MEASURES = [("window", "M2: last 1M steps, epsilon 0.05, primary"),
            ("greedy", "M3: final network, greedy (epsilon 0)"),
            ("final", "M1: final network, epsilon 0.05")]


def fmt_p(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def main():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "per_run.csv"))))

    def values(folder, algo, col):
        return np.array([float(r[col]) for r in rows if r["set"] == folder and r["algo"] == algo])

    out = []
    md = ["# Supplementary: target network copied every 12,000 instead of 4,000 steps (Asterix)", "",
          "Two-sample comparison per algorithm (different runs, not paired), 6 seeds each. One-sided Welch t-test of "
          "H1: bias lower with 12k; one-sided Mann-Whitney U test as a check. Tested on the absolute bias and on the "
          "bias % (the return can differ between the two settings).", ""]
    for key, title in MEASURES:
        md += [f"## {title}", "",
               "| Algorithm | Quantity | 4k mean | 12k mean | Difference | Welch t | p (one-sided) | Mann-Whitney p |",
               "|---|---|---|---|---|---|---|---|"]
        for algo, label in ALGOS:
            for col, qname, unit in ((f"bias_{key}", "bias", ""), (f"bias_pct_{key}", "bias %", "%")):
                a = values(DEFAULT, algo, col)       # 4k
                b = values(VARIANT, algo, col)       # 12k

                # --- Welch t-test: compares two independent groups without assuming equal variances ---
                # alternative="less": H1 is that the 12k group (first argument) has the lower mean.
                w = stats.ttest_ind(b, a, equal_var=False, alternative="less")

                # --- Mann-Whitney U test: the same question using only the ranks (no normality assumption) ---
                # With 6 vs 6 runs and all 12k values below all 4k values, p = 1/924 = 0.0011, the smallest possible.
                mw = stats.mannwhitneyu(b, a, alternative="less")

                out.append(dict(measure=key, algo=algo, quantity=qname, mean_4k=a.mean(), mean_12k=b.mean(),
                                diff=b.mean() - a.mean(), t=w.statistic, df=w.df, p=w.pvalue,
                                p_mannwhitney=mw.pvalue))
                fmt = (lambda v: f"{v:+.0f}%") if unit else (lambda v: f"{v:+.2f}")
                md.append(f"| {label} | {qname} | {fmt(a.mean())} | {fmt(b.mean())} | {fmt(b.mean() - a.mean())} | "
                          f"{w.statistic:.2f} | {fmt_p(w.pvalue)} | {fmt_p(mw.pvalue)} |")
        md.append("")

    # The return obtained (true discounted return), to show whether the two settings differ in scale.
    md += ["## Mean true return (M2), for reference", "", "| Algorithm | 4k | 12k |", "|---|---|---|"]
    for algo, label in ALGOS:
        ret = {}
        for folder in (DEFAULT, VARIANT):
            b = values(folder, algo, "bias_window")
            pct = values(folder, algo, "bias_pct_window")
            ret[folder] = np.mean(100 * b / pct)      # bias % = 100 * bias / return, so return = 100 * bias / bias %
        md.append(f"| {label} | {ret[DEFAULT]:.2f} | {ret[VARIANT]:.2f} |")

    cols = ["measure", "algo", "quantity", "mean_4k", "mean_12k", "diff", "t", "df", "p", "p_mannwhitney"]
    with open(os.path.join(RESULTS, "target12k_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow({c: (f"{r[c]:.6g}" if isinstance(r.get(c), (float, np.floating)) else r.get(c, ""))
                        for c in cols})
    open(os.path.join(RESULTS, "target12k_tests.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print("written to", os.path.abspath(RESULTS))


if __name__ == "__main__":
    main()

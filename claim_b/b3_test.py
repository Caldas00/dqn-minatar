"""Claim B, sub-claim B3 (report: 3.3): Double DQN removes a lot of DQN's overestimation."""
import csv
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

GAMES = [
    ("runs_paper_asterix", "Asterix", True),
    ("runs_paper_breakout", "Breakout", True),
    ("runs_paper_freeway", "Freeway", True),
    ("runs_paper_seaquest", "Seaquest", True),
    ("runs_paper_space_invaders", "Space Invaders", True),
    ("runs_tuned_asterix", "Asterix, target update 12k (supplementary)", False),
]

# M3 is the primary measure for B3. M2 and M1 are robustness checks.
MEASURES = [("greedy", "M3: final network, greedy (epsilon 0), primary"),
            ("window", "M2: last 1M steps, epsilon 0.05"),
            ("final", "M1: final network, epsilon 0.05")]

LEVEL = 0.95 # confidence level of both the two-sided interval and the one-sided lower bound

# helper functions

def paired(rows, folder, key):
    """Bias and bias % of DQN and of Double DQN for the same seeds of one game (element i = one seed)."""
    by = {(r["algo"], int(r["seed"])): r for r in rows if r["set"] == folder}
    seeds = sorted(s for (a, s) in by if a == "dqn" and ("double", s) in by)

    def col(algo, c):
        return np.array([float(by[algo, s][c]) for s in seeds])

    return (col("dqn", f"bias_{key}"), col("double", f"bias_{key}"),
            col("dqn", f"bias_pct_{key}"), col("double", f"bias_pct_{key}"))


def fieller_ci(x, y, level):
    """Two-sided confidence interval for the fraction removed f = 1 - mean(x) / mean(y), x = Double, y = DQN.

    Fieller's method: a ratio r = mean(x) / mean(y) is plausible if the paired t-test of x - r*y against 0 is not
    rejected at this level, i.e. (mean(x) - r*mean(y))^2 <= t^2 * var(x - r*y) / n. Written out, this is a
    quadratic inequality a*r^2 + b*r + c <= 0 in r. Its two roots are the ends of the interval for r; f = 1 - r.
    If a <= 0 (DQN's bias itself is not clearly above zero), the interval is unbounded and (nan, nan) is returned.
    """
    n = len(x)
    t2 = stats.t.ppf(0.5 + level / 2, n - 1) ** 2 / n
    mx, my = x.mean(), y.mean()
    cov = np.cov(x, y, ddof=1)
    sxx, syy, sxy = cov[0, 0], cov[1, 1], cov[0, 1]
    a = my ** 2 - t2 * syy
    b = -2 * (mx * my - t2 * sxy)
    c = mx ** 2 - t2 * sxx
    disc = b ** 2 - 4 * a * c
    if a <= 0 or disc < 0:
        return np.nan, np.nan
    r1, r2 = sorted([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
    return 1 - r2, 1 - r1 # f = 1 - r reverses the order of the ends

def pct(v):
    """Format a fraction as a percentage; nan (unbounded interval) as 'unbounded'."""
    return "unbounded" if np.isnan(v) else f"{100 * v:.0f}%"

# Main tests
def main():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "per_run.csv"))))
    out = []
    md = ["# B3 (3.3): How much of DQN's overestimation does Double DQN remove?", "",
          "Fraction removed f = 1 - (mean bias(Double DQN) / mean bias(DQN)) over n = 6 paired seeds."
          "We report the estimate, a two-sided 95% confidence interval and a one-sided 95% lower bound ('removes at least'), both by Fieller's method."
          "Bias in units of discounted return; bias % = bias / true return.", ""]

    for key, title in MEASURES:
        md += [f"## {title}", "",
               "| Game | Bias DQN (%) | Bias Double (%) | Fraction removed | 95% CI | Removes at least (95%) |",
               "|---|---|---|---|---|---|"]
        for folder, name, main_game in GAMES:
            dqn, dbl, dqn_pct, dbl_pct = paired(rows, folder, key)

            # Estimate fraction of DQN's bias that Double DQN removes
            # Using the means over seeds directly, not an average of per-seed ratios, which would blow up
            # for seeds where DQN's bias happens to be small.
            frac = 1 - dbl.mean() / dqn.mean()

            # Two-sided 95% confidence interval: plausible range of f in both directions
            ci_low, ci_high = fieller_ci(dbl, dqn, LEVEL)

            # One-sided 95% lower bound: removes at least ...
            lower, _ = fieller_ci(dbl, dqn, 1 - 2 * (1 - LEVEL))

            out.append(dict(measure=key, game=name, main=main_game, n=len(dqn),
                            bias_dqn=dqn.mean(), bias_double=dbl.mean(),
                            pct_dqn=dqn_pct.mean(), pct_double=dbl_pct.mean(),
                            frac_removed=frac, ci_low=ci_low, ci_high=ci_high, lower_bound=lower))
            r = out[-1]
            md.append(f"| {name} | {r['bias_dqn']:.2f} ({r['pct_dqn']:+.0f}%) | "
                      f"{r['bias_double']:+.2f} ({r['pct_double']:+.0f}%) | {pct(frac)} | "
                      f"[{pct(ci_low)}, {pct(ci_high)}] | {pct(lower)} |")
        md.append("")

    cols = ["measure", "game", "n", "bias_dqn", "bias_double", "pct_dqn", "pct_double", "frac_removed",
            "ci_low", "ci_high", "lower_bound"]
    with open(os.path.join(RESULTS, "b3_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow({c: (f"{r[c]:.6g}" if isinstance(r.get(c), (float, np.floating)) else r.get(c, ""))
                        for c in cols})
    open(os.path.join(RESULTS, "b3_tests.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print("written to", os.path.abspath(RESULTS))


if __name__ == "__main__":
    main()

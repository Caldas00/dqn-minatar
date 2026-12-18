"""Claim B, sub-claim B2 (3.2): Double DQN's value estimates are more accurate than DQN's.

DQN and Double DQN are compared per seed. 
With the same seed they start from the same initial network, so each seed gives one pair.
For each pair we compute the difference d = bias(Double DQN) - bias(DQN); d < 0 means Double DQN's bias is lower.
"""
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

# M2 is the primary measure. M3 and M1 are robustness checks.
MEASURES = [("window", "M2: last 1M steps, epsilon 0.05, primary"),
            ("greedy", "M3: final network, greedy (epsilon 0)"),
            ("final", "M1: final network, epsilon 0.05")]

ALPHA = 0.05

# HELPER FUNCTIONS
def holm(p):
    """Holm correction for testing several games at once (same as in b1_test.py)."""
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj

def fmt_p(p):
    """Format a p-value for the tables (same as in b1_test.py)."""
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"

def paired(rows, folder, key):
    """The bias of DQN and of Double DQN for the same seeds of one game, as two arrays in seed order.
    Only seeds for which both algorithms exist are used, so element i of both arrays is one pair."""
    by = {(r["algo"], int(r["seed"])): r for r in rows if r["set"] == folder}
    seeds = sorted(s for (a, s) in by if a == "dqn" and ("double", s) in by)
    dqn = np.array([float(by["dqn", s][f"bias_{key}"]) for s in seeds])
    dbl = np.array([float(by["double", s][f"bias_{key}"]) for s in seeds])
    dqn_pct = np.array([float(by["dqn", s][f"bias_pct_{key}"]) for s in seeds])
    dbl_pct = np.array([float(by["double", s][f"bias_pct_{key}"]) for s in seeds])
    return dqn, dbl, dqn_pct, dbl_pct

# MAIN TESTS
def main():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "per_run.csv")))) # use both algorithms
    out = []
    md = ["# B2 (3.2): Double DQN's estimates are more accurate than DQN's", "",
          "Paired design: per seed, d = bias(Double DQN) - bias(DQN) (same seed = same initial network); d < 0 means "
          "Double DQN is lower. Primary test: pooled one-sided sign test over the 30 pairs of the 5 main games. "
          "Per game: one-sided paired t-test of H0: mean d >= 0 vs H1: mean d < 0 (df = 5), Holm over the 5 games, "
          "95% CI for the mean difference; one-sided Wilcoxon signed-rank test as a check without normality. "
          "Bias in units of discounted return. Bias % for comparison across different games.", ""]

    for key, title in MEASURES:
        res = []
        for folder, name, main_game in GAMES:
            dqn, dbl, dqn_pct, dbl_pct = paired(rows, folder, key)

            d = dbl - dqn
            n = len(d)
            m, sd = d.mean(), d.std(ddof=1)
            se = sd / np.sqrt(n)

            # TEST 1: one-sided paired t-test (per game)
            t = m / se
            p = stats.t.cdf(t, n - 1)

            # 95% confidence interval for the mean difference (two-sided)
            half = stats.t.ppf(0.975, n - 1) * se
            ci_low, ci_high = m - half, m + half

            # TEST 2: Wilcoxon signed-rank test (without assuming normality)
            p_wilcoxon = stats.wilcoxon(d, alternative="less").pvalue

            res.append(dict(measure=key, game=name, main=main_game, n=n,
                            bias_dqn=dqn.mean(), bias_double=dbl.mean(),
                            pct_dqn=dqn_pct.mean(), pct_double=dbl_pct.mean(),
                            mean_diff=m, sd_diff=sd, ci_low=ci_low, ci_high=ci_high, t=t, df=n - 1, p=p,
                            p_wilcoxon=p_wilcoxon, n_lower=int((d < 0).sum())))

        # Holm over the 5 main games
        main_idx = [i for i, r in enumerate(res) if r["main"]]
        for i, ph in zip(main_idx, holm([res[i]["p"] for i in main_idx])):
            res[i]["p_holm"] = ph
        out += res

        # TEST 3: pooled sign test over the 30 pairs
        # We count the pairs in which Double DQN has the lower bias. If the two algorithms were equally biased, each
        # pair would go either way with probability 1/2.
        k = sum(r["n_lower"] for r in res if r["main"])
        n_all = sum(r["n"] for r in res if r["main"])
        p_sign = stats.binomtest(k, n_all, 0.5, alternative="greater").pvalue
        for r in res:
            r["p_sign_pooled"] = p_sign if r["main"] else np.nan

        md += [f"## {title}", "",
               "| Game | Bias DQN | Bias Double | Bias % DQN | Bias % Double | Mean diff. (95% CI) | t (df 5) | "
               "p (one-sided) | p (Holm) | Wilcoxon p | Double lower |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in res:
            md.append(f"| {r['game']} | {r['bias_dqn']:.2f} | {r['bias_double']:.2f} | {r['pct_dqn']:+.0f}% | "
                      f"{r['pct_double']:+.0f}% | {r['mean_diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | "
                      f"{r['t']:.2f} | {fmt_p(r['p'])} | {fmt_p(r['p_holm']) if 'p_holm' in r else '-'} | "
                      f"{r['p_wilcoxon']:.4f} | {r['n_lower']}/{r['n']} |")

        # B2 VERDICT
        # the pooled sign test is the primary assessed measure
        n_sig = sum(r["p_holm"] < ALPHA for r in res if r["main"])
        verdict = "supported" if p_sign < ALPHA else "NOT supported"
        md += ["", f"Pooled sign test, 5 games: Double DQN lower in {k}/{n_all} pairs, one-sided p = {p_sign:.2g}. "
                   f"B2 {verdict} (primary test). Per game, Holm p < {ALPHA} on {n_sig}/5 games.", ""]

    cols = ["measure", "game", "n", "bias_dqn", "bias_double", "pct_dqn", "pct_double", "mean_diff", "sd_diff",
            "ci_low", "ci_high", "t", "df", "p", "p_holm", "p_wilcoxon", "n_lower", "p_sign_pooled"]
    with open(os.path.join(RESULTS, "b2_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow({c: (f"{r[c]:.6g}" if isinstance(r.get(c), float) else r.get(c, "")) for c in cols})
    open(os.path.join(RESULTS, "b2_tests.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print("written to", os.path.abspath(RESULTS))


if __name__ == "__main__":
    main()

import csv
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# The groups of runs to test. Each entry: (value of the "set" column in per_run.csv, name shown in the tables, 
# whether this game counts for the B1 claim).
GAMES = [
    ("runs_paper_asterix", "Asterix", True),
    ("runs_paper_breakout", "Breakout", True),
    ("runs_paper_freeway", "Freeway", True),
    ("runs_paper_seaquest", "Seaquest", True),
    ("runs_paper_space_invaders", "Space Invaders", True),
    ("runs_tuned_asterix", "Asterix, target update 12k (supplementary)", False),
]

# The three ways the bias was measured. The key ("greedy", "window", "final") is the end of the column.
# M3 is the primary measure for B1; M2 and M1.
MEASURES = [("greedy", "M3: final network, greedy (epsilon 0), primary"),
            ("window", "M2: last 1M steps, epsilon 0.05"),
            ("final", "M1: final network, epsilon 0.05")]

# significance level
ALPHA = 0.05

# HELPER FUNCTIONS
def holm(p):
    """Holm correction for testing several games at once.

    Problem: with 5 tests at 5% each, the chance that at least one is a false alarm is about 23%.
    Holm fixes this:
      1. sort the p-values from smallest to largest;
      2. multiply the smallest by 5 (the number of tests), the next by 4, then 3, 2, 1;
      3. never let an adjusted p-value be smaller than the one before it (keeps the order);
      4. cap at 1, since a probability cannot exceed 1.
    A game is significant after correction if its adjusted p-value is still below ALPHA.
    Returns the adjusted p-values in the original order of the games.
    """
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):       # rank 0 = smallest p-value, i = its position in p
        run = max(run, (len(p) - rank) * p[i])     # multiply by 5, 4, 3, ...; max() keeps the order (step 3)
        adj[i] = min(1.0, run)                     # step 4
    return adj


def fmt_p(p):
    """Format a p-value for the tables: very small values are shown as <0.0001."""
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"

# MAIN TESTS
def main():
    # load the data
    # B1 is about DQN only, so we drop the Double DQN rows.
    rows = [r for r in csv.DictReader(open(os.path.join(RESULTS, "per_run.csv"))) if r["algo"] == "dqn"]

    out = [] # every result row
    # the markdown report
    md = ["# B1: DQN overestimates on every game", "",
          "One-sided one-sample t-test per game, H0: mean bias <= 0 vs H1: mean bias > 0, "
          "n = 6 seeds (df = 5). Bias in units of discounted return; bias % for reading only. "
          "Lower bound = one-sided 95% confidence bound for the mean bias. Holm over the 5 main games.", ""]

    # Repeat the analysis for each measure in MEASURES
    for key, title in MEASURES:
        res = [] # results for this measure, one entry per game

        for folder, name, main_game in GAMES:
            # The data for one game: the bias of each of the 6 DQN seeds.
            # x = absolute bias (estimated value minus true return).
            # pct = the same bias as % of the true return. Only used for description, not for any test.
            # Each seed (training run) = one observation, so n = 6.
            x = np.array([float(r[f"bias_{key}"]) for r in rows if r["set"] == folder])
            pct = np.array([float(r[f"bias_pct_{key}"]) for r in rows if r["set"] == folder])

            # Summary values
            n = len(x) # number of seeds (6)
            m = x.mean() # mean bias over the seeds
            sd = x.std(ddof=1) # sample standard deviation
            se = sd / np.sqrt(n) # standard error

            # test 1: one-sided one-sample t-test (the main test)
            # H0: true mean bias <= 0 (no overestimation)
            # H1: true mean bias > 0 (overestimation)

            # t = how many standard errors the observed mean lies above zero
            t = m / se
            # p = probability of a t at least this large if the true mean were 0
            p = stats.t.sf(t, n - 1)

            # one-sided 95% lower confidence bound: we are 95% confident the true mean bias is at least this large
            lower95 = m - stats.t.ppf(1 - ALPHA, n - 1) * se

            # effect size (Cohen's d): mean divided by the standard deviation; measures how large the bias is relative to the seed-to-seed spread
            cohens_d = m / sd

            # test 2: Wilcoxon signed-rank test
            # H0: the biases are spread symmetrically around 0 (median 0)
            # H1: shifted above 0
            p_wilcoxon = stats.wilcoxon(x, alternative="greater").pvalue # alternative="greater" for one-sided test

            res.append(dict(measure=key, game=name, main=main_game, n=n, mean_bias=m, 
                            sd=sd, lower95=lower95, t=t, df=n - 1, p=p, cohens_d=cohens_d,
                            mean_bias_pct=pct.mean(),
                            n_positive=int((x > 0).sum()), # how many seeds overestimate
                            p_wilcoxon=p_wilcoxon))

        # Holm correction over the 5 main games
        main_idx = [i for i, r in enumerate(res) if r["main"]]
        for i, ph in zip(main_idx, holm([res[i]["p"] for i in main_idx])):
            res[i]["p_holm"] = ph
        out += res

        # markdown table
        md += [f"## {title}", "",
               "| Game | Mean bias | Bias % | 95% lower bound | t (df 5) | p (one-sided) | p (Holm) | Wilcoxon p | Seeds > 0 |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in res:
            md.append(f"| {r['game']} | {r['mean_bias']:.2f} | {r['mean_bias_pct']:+.0f}% | {r['lower95']:.2f} | "
                      f"{r['t']:.2f} | {fmt_p(r['p'])} | {fmt_p(r['p_holm']) if 'p_holm' in r else '-'} | "
                      f"{r['p_wilcoxon']:.4f} | {r['n_positive']}/{r['n']} |")

        # test 3: pooled sign test over all 30 runs
        # counts how many of the 30 DQN runs (5 games x 6 seeds) have a positive bias

        k = sum(r["n_positive"] for r in res if r["main"])
        n_all = sum(r["n"] for r in res if r["main"])
        p_sign = stats.binomtest(k, n_all, 0.5, alternative="greater").pvalue

        # Claim B1 analysis
        n_sig = sum(r["p_holm"] < ALPHA for r in res if r["main"])
        verdict = "supported" if n_sig == 5 else "NOT supported"
        md += ["", f"Pooled sign test, 5 games: {k}/{n_all} runs overestimate, one-sided p = {p_sign:.2g}. "
               f"B1 {verdict}: Holm p < {ALPHA} on {n_sig}/5 games.", ""]

    # save the outputs
    cols = ["measure", "game", "n", "mean_bias", "sd", "mean_bias_pct", "lower95", "t", "df", "p", "p_holm",
            "cohens_d", "p_wilcoxon", "n_positive"]
    with open(os.path.join(RESULTS, "b1_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow({c: (f"{r[c]:.6g}" if isinstance(r.get(c), float) else r.get(c, "")) for c in cols})

    open(os.path.join(RESULTS, "b1_tests.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print("written to", os.path.abspath(RESULTS))


if __name__ == "__main__":
    main()

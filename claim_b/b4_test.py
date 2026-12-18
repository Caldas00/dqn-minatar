import csv
import glob
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "MODELS")
RESULTS = os.path.join(HERE, "results")

GAMES = [
    ("runs_paper_asterix", "Asterix", True),
    ("runs_paper_breakout", "Breakout", True),
    ("runs_paper_freeway", "Freeway", True),
    ("runs_paper_seaquest", "Seaquest", True),
    ("runs_paper_space_invaders", "Space Invaders", True),
    ("runs_tuned_asterix", "Asterix, target update 12k (supplementary)", False),
]

MIN_RETURN = 0.5 # learning has started once the smoothed mean return exceeds this
SECOND_HALF = 2_500_000 # stability is measured on the evaluation points after this step
LAST_WINDOW = 1_000_000 # across-seed spread uses the last 1M steps (as M2)
ALPHA = 0.05

def holm(p):
    """Holm correction for testing several games at once (same as in b1_test.py)."""
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def fmt_p(p):
    """Format a p-value for the tables."""
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def smooth(y, w=5):
    """Centred moving average over w evaluations (w=5 -> 250k steps), the same smoothing as in the figure."""
    k = np.ones(w)
    return np.convolve(y, k, "same") / np.convolve(np.ones_like(y), k, "same")


def load_curves(folder):
    """{algo: {seed: (steps, bias, mean_return)}} from the periodic evaluations of every finished run.
    The 100-episode final evaluation (last row of eval.csv) is not a periodic evaluation and is left out."""
    curves = {"dqn": {}, "double": {}}
    for d in sorted(glob.glob(os.path.join(MODELS, folder, "minatar_*"))):
        m = re.search(r"_(dqn|double)_s(\d+)$", d)
        if not m or not os.path.exists(os.path.join(d, "eval.csv")):
            continue
        rows = [r for r in csv.DictReader(open(os.path.join(d, "eval.csv"))) if int(r["n_episodes"]) < 100]
        curves[m.group(1)][int(m.group(2))] = tuple(np.array([float(r[k]) for r in rows])
                                                    for k in ("step", "bias", "mean_return"))
    return curves


def onset(steps, pct_smoothed):
    """First step after which the smoothed bias % stays above 0 until the end (None if it never does)."""
    pos = pct_smoothed > 0
    if not pos[-1]:
        return None
    last_neg = np.where(~pos)[0]
    return steps[0] if len(last_neg) == 0 else steps[last_neg[-1] + 1]

# main analysis
def main():
    res = []
    for folder, name, main_game in GAMES:
        curves = load_curves(folder)
        seeds = sorted(set(curves["dqn"]) & set(curves["double"])) # seeds with both algorithms = pairs
        n_pts = min(len(curves[a][s][0]) for a in curves for s in seeds) # align all runs on the same steps
        steps = curves["dqn"][seeds[0]][0][:n_pts]

        bias = {a: np.array([curves[a][s][1][:n_pts] for s in seeds]) for a in curves}
        ret = {a: np.array([curves[a][s][2][:n_pts] for s in seeds]) for a in curves}

        # use the evaluation points after learning has started for BOTH algorithms
        mean_ret_smooth = {a: smooth(ret[a].mean(0)) for a in curves}
        keep = (mean_ret_smooth["dqn"] > MIN_RETURN) & (mean_ret_smooth["double"] > MIN_RETURN)
        start = steps[keep][0] if keep.any() else np.nan

        # bias % per seed and step, relative to the seed-mean return of that algorithm at that step
        pct = {a: 100 * bias[a][:, keep] / ret[a].mean(0)[keep] for a in curves}
        st = steps[keep]

        # lower throughout training (supporting evidence for B2 / 3.2, not for the B4 verdict)
        gap = (bias["double"][:, keep] - bias["dqn"][:, keep]).mean(1) # one value per seed
        n = len(gap)
        t_a = gap.mean() / (gap.std(ddof=1) / np.sqrt(n))
        p_a = stats.t.cdf(t_a, n - 1) # one-sided: H1 mean gap < 0
        share_lower = float(np.mean(bias["double"][:, keep].mean(0) < bias["dqn"][:, keep].mean(0)))

        # more stable (the test that decides B4)
        # Within-run fluctuation: how much each seed's bias % jumps around in the second half of training.
        # A straight line is fitted per seed first and the SD of the residuals is used, so that a steady rise or
        # fall of the bias is NOT counted as instability, only the ups and downs around it.
        late = st > SECOND_HALF
        x = st[late] / 1e6

        def fluctuation(y):
            return np.std(y - np.polyval(np.polyfit(x, y, 1), x), ddof=2)

        sd_time = {a: np.array([fluctuation(pct[a][i, late]) for i in range(len(seeds))]) for a in curves}
        d_sd = sd_time["double"] - sd_time["dqn"] # paired by seed
        t_b = d_sd.mean() / (d_sd.std(ddof=1) / np.sqrt(n))
        p_b = stats.t.cdf(t_b, n - 1) # one-sided: H1 Double fluctuates less
        # Across-seed spread: SD over the 6 seeds of the mean bias % in the last 1M steps
        last = st > steps[-1] - LAST_WINDOW + 1
        sd_seeds = {a: pct[a][:, last].mean(1).std(ddof=1) for a in curves}

        # does DQN's bias grow over training?
        # Spearman rank correlation between step and bias % per seed: +1 = steadily rising, 0 = no trend
        rho = {a: np.array([stats.spearmanr(st, pct[a][i]).statistic for i in range(n)]) for a in curves}
        t_c = rho["dqn"].mean() / (rho["dqn"].std(ddof=1) / np.sqrt(n))
        p_c = stats.t.sf(t_c, n - 1) # one-sided: H1 mean correlation > 0

        # onset of overestimation (descriptive)
        on = {a: onset(st, smooth(pct[a].mean(0))) for a in curves}

        res.append(dict(game=name, main=main_game, n=n, start=start, n_points=int(keep.sum()),
                        gap=gap.mean(), gap_ci_low=gap.mean() - stats.t.ppf(0.975, n - 1) * gap.std(ddof=1) / np.sqrt(n),
                        gap_ci_high=gap.mean() + stats.t.ppf(0.975, n - 1) * gap.std(ddof=1) / np.sqrt(n),
                        t_a=t_a, p_a=p_a, share_lower=share_lower, n_gap_negative=int((gap < 0).sum()),
                        sd_time_dqn=sd_time["dqn"].mean(), sd_time_double=sd_time["double"].mean(),
                        t_b=t_b, p_b=p_b, n_sd_lower=int((d_sd < 0).sum()),
                        sd_seeds_dqn=sd_seeds["dqn"], sd_seeds_double=sd_seeds["double"],
                        rho_dqn=rho["dqn"].mean(), rho_double=rho["double"].mean(), t_c=t_c, p_c=p_c,
                        onset_dqn=on["dqn"], onset_double=on["double"]))

    # multiple testing correction: Holm over the 5 main games, separately for each criterion
    main_idx = [i for i, r in enumerate(res) if r["main"]]
    for crit in ("a", "b", "c"):
        for i, ph in zip(main_idx, holm([res[i][f"p_{crit}"] for i in main_idx])):
            res[i][f"p_{crit}_holm"] = ph

    def holm_txt(r, crit):
        return fmt_p(r[f"p_{crit}_holm"]) if f"p_{crit}_holm" in r else "-"

    def m_txt(s):
        return "never" if s is None else f"{s / 1e6:.2f}M"

    md = ["# B4 (3.4): Double DQN's estimates are more stable during training", "",
          f"Periodic evaluations during training (every 50k steps, 10 episodes, epsilon 0.05), from the step at which "
          f"the smoothed mean return of both algorithms exceeds {MIN_RETURN} ('Start'). n = 6 seeds per game, paired "
          "by seed; one-sided t-tests over seeds (df = 5), Holm over the 5 main games for each criterion. "
          "Section 1 decides B4; sections 2 and 3 are context.", "",
          "## 1. More stable (decides B4)", "",
          f"Within run: per seed, SD of the bias % around a fitted linear trend after {SECOND_HALF / 1e6:.1f}M steps "
          "(fluctuation, a steady trend is not counted); paired test of "
          "H1: SD(Double) < SD(DQN). Across seeds (descriptive): SD over the 6 seeds of the mean bias % in the last "
          "1M steps.", "",
          "| Game | Fluctuation DQN | Fluctuation Double | t | p (one-sided) | p (Holm) | Seeds Double steadier | "
          "SD across seeds DQN | SD across seeds Double |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        md.append(f"| {r['game']} | {r['sd_time_dqn']:.1f} | {r['sd_time_double']:.1f} | {r['t_b']:.2f} | "
                  f"{fmt_p(r['p_b'])} | {holm_txt(r, 'b')} | {r['n_sd_lower']}/{r['n']} | "
                  f"{r['sd_seeds_dqn']:.1f} | {r['sd_seeds_double']:.1f} |")

    # B4 VERDICT: pooled sign test over the 30 pairs
    # Count the seed pairs in which Double DQN's bias fluctuates less than DQN's.
    sig_b = [r["p_b_holm"] < ALPHA for r in res if r["main"]]
    k = sum(r["n_sd_lower"] for r in res if r["main"])
    n_all = sum(r["n"] for r in res if r["main"])
    p_sign = stats.binomtest(k, n_all, 0.5, alternative="greater").pvalue
    for r in res:
        r["p_sign_pooled"] = p_sign if r["main"] else np.nan
    verdict = "supported" if p_sign < ALPHA else "NOT supported"
    md += ["", f"Pooled sign test, 5 games: Double DQN steadier in {k}/{n_all} pairs, one-sided p = {p_sign:.2g}. "
               f"B4 {verdict} (decision rule). Per game, Holm p < {ALPHA} on {sum(sig_b)}/5 games.", ""]

    md += ["## 2. How the bias develops over training (descriptive context)", "",
           "Mean Spearman correlation between training step and bias % (per seed, then averaged); test for DQN of "
           "H1: mean correlation > 0. Onset = first step after which the smoothed mean bias % stays above 0.", "",
           "| Game | Correlation DQN | Correlation Double | t (DQN) | p (one-sided) | p (Holm) | Onset DQN | "
           "Onset Double |",
           "|---|---|---|---|---|---|---|---|"]
    for r in res:
        md.append(f"| {r['game']} | {r['rho_dqn']:+.2f} | {r['rho_double']:+.2f} | {r['t_c']:.2f} | "
                  f"{fmt_p(r['p_c'])} | {holm_txt(r, 'c')} | {m_txt(r['onset_dqn'])} | {m_txt(r['onset_double'])} |")

    # Supporting evidence for B2 / 3.2: is Double DQN lower throughout training, not only at the end?
    sig_a = [r["p_a_holm"] < ALPHA for r in res if r["main"]]
    md += ["", "## 3. Lower throughout training (supporting evidence for B2 / 3.2, not part of the B4 verdict)", "",
           "Gap = per seed, the average over evaluation points of bias(Double) - bias(DQN), in units of discounted "
           "return; H1: mean gap < 0. 'Points lower' = share of evaluation points at which Double DQN's seed-mean "
           "bias is below DQN's.", "",
           "| Game | Start | Points | Mean gap (95% CI) | t | p (one-sided) | p (Holm) | Seeds gap < 0 | Points lower |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        md.append(f"| {r['game']} | {r['start'] / 1e6:.2f}M | {r['n_points']} | {r['gap']:+.2f} "
                  f"[{r['gap_ci_low']:+.2f}, {r['gap_ci_high']:+.2f}] | {r['t_a']:.2f} | {fmt_p(r['p_a'])} | "
                  f"{holm_txt(r, 'a')} | {r['n_gap_negative']}/{r['n']} | {100 * r['share_lower']:.0f}% |")
    md += ["", f"Lower throughout training: Holm p < {ALPHA} on {sum(sig_a)}/5 games.", ""]

    cols = ["game", "n", "start", "n_points", "gap", "gap_ci_low", "gap_ci_high", "t_a", "p_a", "p_a_holm",
            "n_gap_negative", "share_lower", "sd_time_dqn", "sd_time_double", "t_b", "p_b", "p_b_holm", "n_sd_lower",
            "sd_seeds_dqn", "sd_seeds_double", "rho_dqn", "rho_double", "t_c", "p_c", "p_c_holm", "onset_dqn",
            "onset_double", "p_sign_pooled"]
    with open(os.path.join(RESULTS, "b4_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in res:
            w.writerow({c: (f"{r[c]:.6g}" if isinstance(r.get(c), (float, np.floating)) else r.get(c, ""))
                        for c in cols})
    open(os.path.join(RESULTS, "b4_tests.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print("written to", os.path.abspath(RESULTS))


if __name__ == "__main__":
    main()

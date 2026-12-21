"""MinAtar analysis for Claim 4 (internal Claim C: C1 policy quality, C3 stability,
C4 bias/performance, reward-noise and target-update extensions).

Outputs (analysis/):
  run_metrics.csv          one row per training run (116 runs)
  policy_quality.csv       paired Double-minus-DQN comparisons, baseline, per game x metric
  stability.csv            same for stability metrics (raw and trailing-smoothed)
  pooled.csv               pooled sign tests over the 30 baseline seed pairs
  association_runs.csv     per-run temporal correlations (baseline)
  association_summary.csv  per game x algorithm summaries of the correlations
  seed_contrasts.csv       within-seed contrasts (greedy bias vs final score)
  noise_interactions.csv   algorithm x reward-noise interactions
  target_update.csv        algorithm x target-update-interval effects and interactions
  inventory.csv            run inventory used for verification
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import (ANALYSIS, GAMES, binom_one_sided, holm, load_runs, paired,
                    run_metrics, sign_flip_p)

POLICY = {  # metric -> direction favourable to Double DQN
    "final_score": "greater", "greedy_score": "greater", "best_score": "greater",
    "late_mean": "greater", "auc_norm": "greater",
}
STABILITY = {
    "mdd": "less", "rmdd": "less", "dvol": "less", "late_sd": "less", "late_cv": "less",
    "best_minus_final": "less", "mdd_smooth": "less", "rmdd_smooth": "less",
    "dvol_smooth": "less", "dvol_rel": "less",
}
BIAS = {"final_bias": "less", "greedy_bias": "less", "late_bias": "less"}


def pivot(df, metric):
    p = df.pivot(index="seed", columns="algorithm", values=metric).sort_index()
    return p["dqn"].to_numpy(), p["double"].to_numpy()


def compare(base, metrics, family_holm=True):
    rows = []
    for metric, better in metrics.items():
        block = []
        for game in GAMES:
            q, d = pivot(base[base.game == game], metric)
            block.append(dict(game=game, metric=metric, better=better, **paired(q, d, better)))
        block = pd.DataFrame(block)
        if family_holm:  # Holm over the five games, within each metric
            block["p_t_holm"] = holm(block["p_t_onesided"])
            block["p_exact_holm"] = holm(block["p_exact_onesided"])
            block["p_exact2_holm"] = holm(block["p_exact_twosided"])
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def pooled(table):
    out = []
    for metric, g in table.groupby("metric", sort=False):
        k, n = int(g["double_favoured"].sum()), int(g["n"].sum())
        out.append(dict(metric=metric, double_favoured=k, n_pairs=n,
                        p_sign_onesided=binom_one_sided(k, n),
                        mean_rel_pct=float(g["rel_pct"].mean()),
                        games_mean_favours_double=int(((g["diff"] > 0) if g["better"].iloc[0] == "greater"
                                                       else (g["diff"] < 0)).sum())))
    return pd.DataFrame(out)


def interaction(df_base, df_cond, metric, better):
    """Per-seed difference-in-differences: (Double-DQN)_cond - (Double-DQN)_base."""
    qb, db = pivot(df_base, metric)
    qc, dc = pivot(df_cond, metric)
    eff_b, eff_c = db - qb, dc - qc
    dd = eff_c - eff_b
    n = len(dd)
    se = dd.std(ddof=1) / np.sqrt(n)
    crit = stats.t.ppf(0.975, n - 1)
    return dict(metric=metric, better=better, n=n,
                dqn_base=qb.mean(), double_base=db.mean(), dqn_cond=qc.mean(), double_cond=dc.mean(),
                effect_base=eff_b.mean(), effect_cond=eff_c.mean(),
                dqn_change=(qc - qb).mean(), double_change=(dc - db).mean(),
                interaction=dd.mean(), ci_lo=dd.mean() - crit * se, ci_hi=dd.mean() + crit * se,
                p_exact_twosided=sign_flip_p(dd, "two-sided"),
                p_t_twosided=float(stats.ttest_1samp(dd, 0).pvalue),
                favours_double=int((dd > 0).sum() if better == "greater" else (dd < 0).sum()))


def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    runs, periodic = load_runs()
    m = run_metrics(runs, periodic)
    m.to_csv(ANALYSIS / "run_metrics.csv", index=False)

    inv = m.groupby(["set", "algorithm"]).agg(
        runs=("run_id", "size"), seeds=("seed", lambda s: ",".join(map(str, sorted(s)))),
        total_steps=("total_steps", "first"), target_update=("target_update", "first"),
        reward_noise=("reward_noise", "first"), n_periodic=("n_periodic", "min"),
        device=("device", "first"), greedy_available=("greedy_score", lambda s: int(s.notna().sum())))
    inv.to_csv(ANALYSIS / "inventory.csv")

    base = m[m.kind == "baseline"]
    pq = compare(base, POLICY)
    st = compare(base, STABILITY)
    bi = compare(base, BIAS)
    pq.to_csv(ANALYSIS / "policy_quality.csv", index=False)
    st.to_csv(ANALYSIS / "stability.csv", index=False)
    bi.to_csv(ANALYSIS / "bias_reference.csv", index=False)
    pd.concat([pooled(pq), pooled(st), pooled(bi)]).to_csv(ANALYSIS / "pooled.csv", index=False)

    # ---- C4: temporal association diagnostics (baseline runs only)
    cols = ["r_bias_lag0", "r_bias_lag1", "r_bias_nonoverlap", "r_q_lag0", "r_q_nonoverlap",
            "r_return_lag0", "ac_score", "ac_return"]
    base[["run_id", "game", "algorithm", "seed", "n_diffs"] + cols].to_csv(
        ANALYSIS / "association_runs.csv", index=False)
    summ = []
    for (game, algo), g in base.groupby(["game", "algorithm"]):
        row = dict(game=game, algorithm=algo)
        for c in cols:
            row[c + "_mean"] = g[c].mean()
            row[c + "_neg"] = int((g[c] < 0).sum())
        summ.append(row)
    summ = pd.DataFrame(summ)
    allrow = dict(game="all", algorithm="all")
    for c in cols:
        allrow[c + "_mean"] = base[c].mean()
        allrow[c + "_neg"] = int((base[c] < 0).sum())
        allrow[c + "_min"] = base[c].min()
        allrow[c + "_max"] = base[c].max()
    summ = pd.concat([summ, pd.DataFrame([allrow])], ignore_index=True)
    summ.to_csv(ANALYSIS / "association_summary.csv", index=False)

    # ---- C4: between-algorithm contrasts within seed (cross-sectional)
    sc = []
    for game in GAMES:
        g = base[base.game == game]
        for seed in sorted(g.seed.unique()):
            a = g[(g.seed == seed) & (g.algorithm == "dqn")].iloc[0]
            b = g[(g.seed == seed) & (g.algorithm == "double")].iloc[0]
            sc.append(dict(game=game, seed=seed,
                           d_greedy_bias=b.greedy_bias - a.greedy_bias,
                           d_late_bias=b.late_bias - a.late_bias,
                           d_final_score=b.final_score - a.final_score,
                           d_greedy_score=b.greedy_score - a.greedy_score,
                           rel_final_score=(b.final_score - a.final_score) / a.final_score,
                           dqn_final=a.final_score))
    sc = pd.DataFrame(sc)
    # z-score contrasts within game before pooling, so raw point scales do not dominate
    for c in ["d_greedy_bias", "d_final_score", "d_late_bias"]:
        sc[c + "_z"] = sc.groupby("game")[c].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
    sc.to_csv(ANALYSIS / "seed_contrasts.csv", index=False)
    lower_bias = sc[sc.d_greedy_bias < 0]
    contr = dict(
        pairs_lower_greedy_bias=len(lower_bias),
        of_which_higher_final_score=int((lower_bias.d_final_score > 0).sum()),
        spearman_within_game=[float(stats.spearmanr(g.d_greedy_bias, g.d_final_score).statistic)
                              for _, g in sc.groupby("game", sort=False)],
        spearman_pooled_raw_d=float(stats.spearmanr(sc.d_greedy_bias, sc.d_final_score).statistic),
    )
    pd.Series(contr).to_json(ANALYSIS / "seed_contrasts_summary.json", indent=2)

    # ---- reward-noise interactions
    nz = []
    conds = [("asterix", 1.0, "runs_noise1_asterix", "runs_paper_asterix"),
             ("breakout", 0.25, "runs_noise025_breakout", "runs_paper_breakout"),
             ("breakout", 0.5, "runs_noise05_breakout", "runs_paper_breakout")]
    metrics = {"final_score": "greater", "best_score": "greater", "late_mean": "greater",
               "final_bias": "less", "late_bias": "less", "mdd": "less", "dvol": "less"}
    for game, sigma, cset, bset in conds:
        for metric, better in metrics.items():
            nz.append(dict(game=game, sigma=sigma,
                           **interaction(m[m.set == bset], m[m.set == cset], metric, better)))
    nz = pd.DataFrame(nz)
    nz["p_exact_holm"] = nz.groupby("metric")["p_exact_twosided"].transform(holm)
    nz["p_t_holm"] = nz.groupby("metric")["p_t_twosided"].transform(holm)
    # algorithm effect within each noisy condition
    within = []
    for game, sigma, cset, _ in conds:
        for metric, better in metrics.items():
            q, d = pivot(m[m.set == cset], metric)
            within.append(dict(game=game, sigma=sigma, metric=metric, **paired(q, d, better)))
    nz.to_csv(ANALYSIS / "noise_interactions.csv", index=False)
    pd.DataFrame(within).to_csv(ANALYSIS / "noise_within.csv", index=False)

    # ---- target-update interval (Asterix 4k vs 12k)
    tm = {"final_score": "greater", "greedy_score": "greater", "best_score": "greater",
          "late_mean": "greater", "final_bias": "less", "greedy_bias": "less",
          "late_bias": "less", "mdd": "less", "dvol": "less", "late_sd": "less"}
    tu = [interaction(m[m.set == "runs_paper_asterix"], m[m.set == "runs_tuned_asterix"], k, v)
          for k, v in tm.items()]
    tu = pd.DataFrame(tu)
    tu.to_csv(ANALYSIS / "target_update.csv", index=False)
    tw = []
    for s in ["runs_paper_asterix", "runs_tuned_asterix"]:
        for metric, better in tm.items():
            q, d = pivot(m[m.set == s], metric)
            tw.append(dict(set=s, metric=metric, **paired(q, d, better)))
    pd.DataFrame(tw).to_csv(ANALYSIS / "target_update_within.csv", index=False)

    # ---- pilots (descriptive only)
    pil = []
    for s in ["runs_pilot_g999_breakout", "runs_pilot_lr1e3_breakout"]:
        for metric in ["final_score", "best_score", "final_bias"]:
            q, d = pivot(m[m.set == s], metric)
            pil.append(dict(set=s, metric=metric, dqn=list(q), double=list(d),
                            diff_mean=float((d - q).mean())))
    pd.DataFrame(pil).to_csv(ANALYSIS / "pilots.csv", index=False)
    print("MinAtar analysis written to", ANALYSIS)


if __name__ == "__main__":
    main()

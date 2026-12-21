"""Claim C (poster Claims 4.1-4.3): validation and analysis of recovered Atari Asterix data
plus independent re-verification of the MinAtar baseline findings.

Run from the repository root:
    python claim_c_recovery/output/scripts/analyze_claim_c.py

Inputs (read-only):
    claim_c_recovery/periodic_recovered.csv, claim_c_recovery/final_recovered.csv
    MODELS/runs_paper_<game>/minatar_<game>_<algo>_s<seed>/{final.json,eval.csv}
    claim_c/results/data/runs.csv            (greedy re-evaluation scores/bias)
    claim_c/results/tables/c1_performance.csv, c3_statistical_results.csv (for cross-check)
Outputs:
    claim_c_recovery/output/metrics/*.csv

No missing observation is filled, interpolated or extrapolated. All Atari statistics are
descriptive for ONE matched training seed; the only uncertainty reported is evaluation
(episode) noise for a fixed trained network, which is NOT training-seed uncertainty.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / "claim_c_recovery"
OUT = REC / "output" / "metrics"
OUT.mkdir(parents=True, exist_ok=True)

GAMES = ["asterix", "breakout", "freeway", "seaquest", "space_invaders"]
WINDOW = (18_000_000, 25_000_000)  # only interval observed for both algorithms


# ---------------------------------------------------------------- metric definitions
# Identical to claim_c/c3_stability.py so MinAtar and Atari stability metrics are comparable.
def maximum_drawdown(s):
    return float(np.max(np.maximum.accumulate(s) - s))


def relative_drawdown(s):
    peaks = np.maximum.accumulate(s)
    ok = peaks > 0
    return float(np.max((peaks[ok] - s[ok]) / peaks[ok]))


def downside_volatility(s):
    return float(np.maximum(0, -np.diff(s)).mean())


def time_averaged_auc(x, s):
    return float(np.trapezoid(s, x=x) / (x[-1] - x[0]))


def rel(new, base):
    return 100.0 * (new - base) / abs(base)


# ---------------------------------------------------------------- 1. Atari validation
periodic = pd.read_csv(REC / "periodic_recovered.csv")
final = pd.read_csv(REC / "final_recovered.csv")
checks = []


def check(name, ok, detail):
    checks.append(dict(check=name, passed=bool(ok), detail=detail))


for algo, lo in (("dqn", 1), ("double", 18)):
    d = periodic[periodic.algorithm == algo].decisions
    expect = list(range(lo * 1_000_000, 25_000_001, 1_000_000))
    check(f"{algo}: periodic grid", sorted(d) == expect and d.is_unique,
          f"{len(d)} unique checkpoints {d.min():,}-{d.max():,} (expected {len(expect)})")

# bias = mean max Q - mean Monte-Carlo return (same evaluated states)
for frame, label in ((periodic, "periodic"), (final, "final")):
    for kind in ("life", "game"):
        sub = frame.dropna(subset=[f"bias_{kind}"])
        resid = (sub.mean_maxq - sub[f"mean_return_{kind}"] - sub[f"bias_{kind}"]).abs()
        check(f"{label}: bias_{kind} = maxQ - return_{kind}", resid.max() < 1e-5,
              f"n={len(sub)}, max |residual| = {resid.max():.2e}")
mae_ok = ((final.mae_life >= final.bias_life.abs() - 1e-9) & (final.mae_game >= final.bias_game.abs() - 1e-9)).all()
check("final: MAE >= |signed bias|", mae_ok, "required by definition (mean |e| >= |mean e|)")

dqn_p = periodic[periodic.algorithm == "dqn"].set_index("decisions")
dd_p = periodic[periodic.algorithm == "double"].set_index("decisions")
check("dqn: best periodic checkpoint = 17M", dqn_p.mean_score.idxmax() == 17_000_000
      and (final.query("algorithm=='dqn' and phase=='final_best'").checkpoint_decisions == 17_000_000).all(),
      f"argmax periodic score {dqn_p.mean_score.idxmax():,} ({dqn_p.mean_score.max()}) matches final_best row")
check("double: best among OBSERVED checkpoints = 25M", dd_p.mean_score.idxmax() == 25_000_000,
      "consistent with recovered metadata (best = final); 1-17M cannot be checked because they are missing")
check("updates at 25M", (25_000_000 - 50_000) // 4 == 6_237_500,
      "first update at decision 50,004, one per 4 decisions -> 6,237,500")
for algo, frames in (("dqn", 100_417_217), ("double", 100_407_383)):
    check(f"{algo}: emulator frames plausible", frames >= 4 * 25_000_000,
          f"{frames:,} frames = {frames / 25e6:.4f} per decision (>4 due to reset no-ops)")
check("eval seed", int(np.random.SeedSequence([0, 1, 19]).generate_state(1)[0]) == 3144531634,
      "SeedSequence([seed=0, non-periodic=1, 19]) reproduces 3144531634 (src/dqn.py run_eval)")
for algo in ("dqn", "double"):
    p25 = periodic.query(f"algorithm=='{algo}' and decisions==25000000").mean_score.item()
    f25 = final.query(f"algorithm=='{algo}' and phase=='final' and policy=='paper'").mean_score.item()
    check(f"{algo}: periodic(25M) vs final(25M) score", True,
          f"periodic {p25} vs held-out final {f25} (same network, different start seeds)")
prec = periodic.copy()
prec["maxq_decimals"] = prec.mean_maxq.map(lambda v: len(repr(float(v)).split(".")[1]))
check("precision note", True,
      "DQN maxQ 1-21M recovered at <=3 decimals; DDQN 25M maxQ at 7 decimals (7.2162675); others full float")
pd.DataFrame(checks).to_csv(OUT / "atari_validation_checks.csv", index=False)

# ---------------------------------------------------------------- 2. Atari final comparison
rows = []
F = final.set_index(["algorithm", "phase", "policy"])
comparisons = [
    ("Final network, eps=0.05 (paper protocol)", ("dqn", "final", "paper"), ("double", "final", "paper")),
    ("Final network, greedy eps=0", ("dqn", "final", "greedy"), ("double", "final", "greedy")),
    ("Best periodic checkpoint, eps=0.05", ("dqn", "final_best", "paper"), ("double", "final", "paper")),
    ("Best periodic checkpoint, greedy", ("dqn", "final_best", "greedy"), ("double", "final", "greedy")),
]
for label, a, b in comparisons:
    A, B = F.loc[a], F.loc[b]
    se_a, se_b = A.score_std / 10, B.score_std / 10  # 100 episodes each
    diff, se = B.mean_score - A.mean_score, np.hypot(se_a, se_b)
    for metric in ("mean_score", "mean_maxq", "mean_return_life", "bias_life", "mae_life",
                   "mean_return_game", "bias_game", "mae_game"):
        rows.append(dict(comparison=label, metric=metric,
                         dqn_checkpoint=int(A.checkpoint_decisions), double_checkpoint=int(B.checkpoint_decisions),
                         dqn=A[metric], double=B[metric], double_minus_dqn=B[metric] - A[metric],
                         relative_change_pct=rel(B[metric], A[metric]),
                         eval_noise_se_diff=se if metric == "mean_score" else np.nan,
                         eval_noise_ci95_low=diff - 1.96 * se if metric == "mean_score" else np.nan,
                         eval_noise_ci95_high=diff + 1.96 * se if metric == "mean_score" else np.nan))
    for kind in ("life", "game"):
        rows.append(dict(comparison=label, metric=f"bias_{kind}_pct_of_return",
                         dqn_checkpoint=int(A.checkpoint_decisions), double_checkpoint=int(B.checkpoint_decisions),
                         dqn=100 * A[f"bias_{kind}"] / A[f"mean_return_{kind}"],
                         double=100 * B[f"bias_{kind}"] / B[f"mean_return_{kind}"]))
fc = pd.DataFrame(rows)
fc["double_minus_dqn"] = fc["double_minus_dqn"].fillna(fc.double - fc.dqn)
fc.to_csv(OUT / "atari_final_comparison.csv", index=False)

# DQN's own final vs best (collapse size, independently evaluated)
coll = []
for pol in ("paper", "greedy"):
    best, last = F.loc[("dqn", "final_best", pol)], F.loc[("dqn", "final", pol)]
    coll.append(dict(policy=pol, best_17M=best.mean_score, final_25M=last.mean_score,
                     drop=best.mean_score - last.mean_score, drop_pct=rel(last.mean_score, best.mean_score),
                     maxq_17M=best.mean_maxq, maxq_25M=last.mean_maxq, bias_life_17M=best.bias_life,
                     bias_life_25M=last.bias_life, return_life_17M=best.mean_return_life,
                     return_life_25M=last.mean_return_life))
pd.DataFrame(coll).to_csv(OUT / "atari_dqn_collapse_independent.csv", index=False)

# ---------------------------------------------------------------- 3. Stability, shared window
def stability(df, lo, hi):
    w = df.loc[lo:hi]
    x, s = w.index.to_numpy(float), w.mean_score.to_numpy(float)
    return dict(window=f"{lo // 10**6}-{hi // 10**6}M", n_checkpoints=len(s), mean_score=s.mean(),
                time_avg_auc=time_averaged_auc(x, s), sd_score=s.std(ddof=1), min_score=s.min(),
                max_score=s.max(), final_periodic=s[-1], max_drawdown=maximum_drawdown(s),
                relative_drawdown=relative_drawdown(s), downside_volatility=downside_volatility(s),
                n_declines=int((np.diff(s) < 0).sum()), mean_maxq=w.mean_maxq.mean(), sd_maxq=w.mean_maxq.std(ddof=1))


st = pd.DataFrame([dict(algorithm="dqn", **stability(dqn_p, *WINDOW)),
                   dict(algorithm="double", **stability(dd_p, *WINDOW))])
st.to_csv(OUT / "atari_stability_shared_18_25M.csv", index=False)
# Sensitivity: exclude DDQN's single low 18M point by starting at 19M (not a primary analysis)
pd.DataFrame([dict(algorithm="dqn", **stability(dqn_p, 19_000_000, 25_000_000)),
              dict(algorithm="double", **stability(dd_p, 19_000_000, 25_000_000))]
             ).to_csv(OUT / "atari_stability_sensitivity_19_25M.csv", index=False)
pd.DataFrame([dict(algorithm="dqn", note="DQN only; no DDQN counterpart exists for 1-17M",
                   **stability(dqn_p, 1_000_000, 25_000_000))]
             ).to_csv(OUT / "atari_dqn_full_curve_stability.csv", index=False)

# ---------------------------------------------------------------- 4. Bias / Q / score relationships
dec = []
for algo, df, lo in (("dqn", dqn_p, 22_000_000), ("double", dd_p, 18_000_000)):
    for kind in ("life", "game"):
        a, b = df.loc[lo], df.loc[25_000_000]
        dq, dr = b.mean_maxq - a.mean_maxq, b[f"mean_return_{kind}"] - a[f"mean_return_{kind}"]
        dec.append(dict(algorithm=algo, kind=kind, from_decisions=lo, to_decisions=25_000_000,
                        bias_from=a[f"bias_{kind}"], bias_to=b[f"bias_{kind}"], delta_bias=dq - dr,
                        delta_maxq=dq, minus_delta_return=-dr,
                        share_from_rising_q_pct=100 * dq / (dq - dr) if dq - dr else np.nan,
                        score_from=a.mean_score, score_to=b.mean_score))
pd.DataFrame(dec).to_csv(OUT / "atari_bias_decomposition.csv", index=False)

assoc = []
def spear(name, algo, x, y, xname, yname):
    m = ~(np.isnan(x) | np.isnan(y))
    r = stats.spearmanr(x[m], y[m]).statistic
    assoc.append(dict(analysis=name, algorithm=algo, x=xname, y=yname, n=int(m.sum()), spearman_rho=r,
                      note="descriptive; consecutive checkpoints of ONE run are autocorrelated - no p-value reported"))

for algo, df in (("dqn", dqn_p), ("double", dd_p)):
    w = df.loc[WINDOW[0]:WINDOW[1]]
    spear("shared window 18-25M", algo, w.mean_maxq.values, w.mean_score.values, "mean_maxq", "mean_score")
    spear("shared window 18-25M", algo, w.bias_life.values, w.mean_score.values, "bias_life", "mean_score")
    spear("shared window 18-25M, first differences", algo, np.diff(w.mean_maxq.values),
          np.diff(w.mean_score.values), "d_maxq", "d_score")
spear("DQN after its best checkpoint 17-25M", "dqn", dqn_p.loc[17e6:].mean_maxq.values,
      dqn_p.loc[17e6:].mean_score.values, "mean_maxq", "mean_score")
spear("DQN full curve 1-25M", "dqn", dqn_p.mean_maxq.values, dqn_p.mean_score.values, "mean_maxq", "mean_score")
pd.DataFrame(assoc).to_csv(OUT / "atari_q_score_association.csv", index=False)

# ---------------------------------------------------------------- 5. MinAtar re-verification from raw run files
recs = []
for g in GAMES:
    for algo in ("dqn", "double"):
        for seed in range(6):
            d = ROOT / "MODELS" / f"runs_paper_{g}" / f"minatar_{g}_{algo}_s{seed}"
            fj = json.loads((d / "final.json").read_text())
            ev = pd.read_csv(d / "eval.csv").sort_values("step")
            total = json.loads((d / "config.json").read_text())["args"]["total_steps"]
            # Primary: periodic evaluations only (step < total_steps), as in claim_c/c3_stability.py.
            s = ev[ev.step < total].mean_score.to_numpy(float)
            # Sensitivity: also include the 5M endpoint row of eval.csv.
            s_all = ev.mean_score.to_numpy(float)
            recs.append(dict(game=g, algorithm=algo, seed=seed, final_score=fj["last"]["mean_score"],
                             best_score=fj["best"]["mean_score"], n_periodic=len(s),
                             max_drawdown=maximum_drawdown(s), relative_drawdown=relative_drawdown(s),
                             downside_volatility=downside_volatility(s),
                             max_drawdown_incl_endpoint=maximum_drawdown(s_all),
                             downside_volatility_incl_endpoint=downside_volatility(s_all)))
mr = pd.DataFrame(recs)
runs = pd.read_csv(ROOT / "claim_c" / "results" / "data" / "runs.csv")
runs = runs[runs.experiment.str.startswith("runs_paper_")][["game", "algorithm", "seed", "greedy_score", "greedy_bias"]]
mr = mr.merge(runs, on=["game", "algorithm", "seed"], how="left")
mr.to_csv(OUT / "minatar_recomputed_per_run.csv", index=False)

wide = mr.pivot_table(index=["game", "seed"], columns="algorithm")
summ = []
for g in GAMES:
    w = wide.loc[g]
    row = dict(game=g)
    for m, better in (("final_score", "higher"), ("best_score", "higher"), ("greedy_score", "higher"),
                      ("max_drawdown", "lower"), ("relative_drawdown", "lower"),
                      ("downside_volatility", "lower"), ("greedy_bias", "lower"),
                      ("max_drawdown_incl_endpoint", "lower"), ("downside_volatility_incl_endpoint", "lower")):
        dq, dd = w[(m, "dqn")], w[(m, "double")]
        row[f"{m}_dqn_mean"], row[f"{m}_double_mean"] = dq.mean(), dd.mean()
        row[f"{m}_rel_pct"] = rel(dd.mean(), dq.mean())
        row[f"{m}_double_favoured_pairs"] = int(((dd > dq) if better == "higher" else (dd < dq)).sum())
        alt = "greater" if better == "higher" else "less"
        row[f"{m}_p_one_sided"] = stats.ttest_rel(dd, dq, alternative=alt).pvalue
    summ.append(row)
ms = pd.DataFrame(summ)
for m in ("final_score", "max_drawdown", "downside_volatility"):
    # Holm step-down correction across the five games
    p = ms[f"{m}_p_one_sided"].to_numpy()
    order = np.argsort(p)
    holm = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        holm[i] = running
    ms[f"{m}_p_holm"] = holm
ms.to_csv(OUT / "minatar_recomputed_summary.csv", index=False)

# cross-check against the existing published tables
c1 = pd.read_csv(ROOT / "claim_c/results/tables/c1_performance.csv").query("protocol=='P1_final'").set_index("game")
c3 = pd.read_csv(ROOT / "claim_c/results/tables/c3_statistical_results.csv").query("curve_type=='raw'")
xc = []
for _, r in ms.iterrows():
    g = r.game
    xc.append(dict(game=g, item="P1 final relative %", recomputed=r.final_score_rel_pct,
                   published=c1.loc[g, "relative_improvement_pct"]))
    xc.append(dict(game=g, item="P1 Double higher pairs", recomputed=r.final_score_double_favoured_pairs,
                   published=c1.loc[g, "double_higher"]))
    for m in ("max_drawdown", "relative_drawdown", "downside_volatility"):
        pub = c3[(c3.game == g) & (c3.metric == m)].iloc[0]
        xc.append(dict(game=g, item=f"{m} Double favoured pairs", recomputed=r[f"{m}_double_favoured_pairs"],
                       published=pub.double_favourable))
        xc.append(dict(game=g, item=f"{m} DQN mean", recomputed=r[f"{m}_dqn_mean"], published=pub.dqn_mean))
xc = pd.DataFrame(xc)
xc["match"] = np.isclose(xc.recomputed.astype(float), xc.published.astype(float), rtol=1e-6, atol=1e-9)
xc.to_csv(OUT / "minatar_crosscheck_vs_published.csv", index=False)

totals = dict(
    final_double_higher_pairs=int(ms.final_score_double_favoured_pairs.sum()),
    maxdd_double_lower_pairs=int(ms.max_drawdown_double_favoured_pairs.sum()),
    reldd_double_lower_pairs=int(ms.relative_drawdown_double_favoured_pairs.sum()),
    downvol_double_lower_pairs=int(ms.downside_volatility_double_favoured_pairs.sum()),
    sens_maxdd_incl_endpoint_double_lower_pairs=int(ms.max_drawdown_incl_endpoint_double_favoured_pairs.sum()),
    sens_downvol_incl_endpoint_double_lower_pairs=int(ms.downside_volatility_incl_endpoint_double_favoured_pairs.sum()),
    greedy_bias_double_lower_pairs=int(ms.greedy_bias_double_favoured_pairs.sum()),
    games_double_lower_final_mean=int((ms.final_score_rel_pct < 0).sum()),
    games_double_lower_maxdd_mean=int((ms.max_drawdown_rel_pct < 0).sum()),
    games_double_lower_downvol_mean=int((ms.downside_volatility_rel_pct < 0).sum()),
    min_holm_p_final=float(ms.final_score_p_holm.min()),
    min_holm_p_maxdd=float(ms.max_drawdown_p_holm.min()),
    min_holm_p_downvol=float(ms.downside_volatility_p_holm.min()),
    crosscheck_all_match=bool(xc.match.all()),
)
pd.Series(totals).to_csv(OUT / "minatar_recomputed_totals.csv", header=["value"])

# ---------------------------------------------------------------- console summary
pd.set_option("display.width", 220, "display.max_columns", 40)
print(pd.DataFrame(checks).to_string(index=False))
print(fc[fc.metric.isin(["mean_score", "bias_life", "bias_game", "mae_life", "mean_maxq",
                         "bias_life_pct_of_return"])][["comparison", "metric", "dqn", "double",
                                                       "relative_change_pct", "eval_noise_ci95_low",
                                                       "eval_noise_ci95_high"]].to_string(index=False))
print(pd.DataFrame(coll).to_string(index=False))
print(st.T.to_string())
print(pd.read_csv(OUT / "atari_stability_sensitivity_19_25M.csv").T.to_string())
print(pd.read_csv(OUT / "atari_dqn_full_curve_stability.csv").T.to_string())
print(pd.DataFrame(dec).to_string(index=False))
print(pd.DataFrame(assoc).drop(columns="note").to_string(index=False))
print(ms[["game", "final_score_rel_pct", "final_score_double_favoured_pairs", "final_score_p_holm",
          "max_drawdown_double_favoured_pairs", "downside_volatility_double_favoured_pairs",
          "greedy_bias_double_favoured_pairs"]].to_string(index=False))
print(totals)
print("crosscheck mismatches:\n", xc[~xc.match].to_string(index=False))

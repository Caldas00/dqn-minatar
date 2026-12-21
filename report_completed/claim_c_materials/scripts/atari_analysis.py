"""Atari Asterix (one matched seed, 25M decisions per algorithm) descriptive analysis.

Input: claim_c_recovery/periodic_recovered.csv and final_recovered.csv. These are
manual transcriptions of genuine terminal output (the Renku storage holding the raw
logs is inaccessible); they are NOT the original log files. Missing cells stay
missing: nothing is interpolated, extrapolated or imputed.

Rules implemented here:
  * no full-training comparative AUC or stability (Double DQN periodic data exist only
    for 18M-25M decisions); comparative curve metrics use the shared 18M-25M window,
  * DQN full-curve metrics (1M-25M) are reported separately and labelled DQN-only,
  * episode-level uncertainty (100 evaluation episodes) is reported as such; there is
    no training-seed uncertainty with a single seed per algorithm.
Outputs: analysis/atari_*.csv and analysis/atari_summary.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from common import ANALYSIS, RECOVERY, downside_volatility, max_drawdown, relative_drawdown

CROSS_CHECK = {  # values quoted in the task brief, verified against the recovered file
    ("dqn", "final", "paper"): dict(mean_score=1671.0, bias_life=11.2593, bias_game=10.4073),
    ("dqn", "final", "greedy"): dict(mean_score=1882.0),
    ("double", "final", "paper"): dict(mean_score=6191.5, bias_life=2.0762, bias_game=1.3950),
    ("double", "final", "greedy"): dict(mean_score=7408.5),
}
PAPER_NOOP_ASTERIX = dict(dqn=6011.67, double=15150.00)  # van Hasselt et al. (2016), Table 3


def window_metrics(g: pd.DataFrame) -> dict:
    t = g["decisions"].to_numpy(float)
    s = g["mean_score"].to_numpy(float)
    return dict(n_points=len(s), first=int(t[0]), last=int(t[-1]),
                mean_score=s.mean(), sd_score=s.std(ddof=1),
                auc_per_decision=float(np.trapezoid(s, t) / (t[-1] - t[0])),
                peak=s.max(), peak_at=int(t[s.argmax()]), min=s.min(), end=s[-1],
                mdd=max_drawdown(s), rmdd=relative_drawdown(s), dvol=downside_volatility(s),
                end_vs_peak_pct=100 * (s[-1] - s.max()) / s.max())


def main():
    per = pd.read_csv(RECOVERY / "periodic_recovered.csv")
    fin = pd.read_csv(RECOVERY / "final_recovered.csv")
    out = {}

    # ---- integrity checks on the recovered tables
    checks = []
    for (algo, phase, policy), exp in CROSS_CHECK.items():
        row = fin[(fin.algorithm == algo) & (fin.phase == phase) & (fin.policy == policy)].iloc[0]
        for k, v in exp.items():
            checks.append(dict(item=f"{algo}/{phase}/{policy}/{k}", expected=v, recovered=row[k],
                               ok=bool(abs(row[k] - v) < 5e-4 * max(1, abs(v)))))
    # bias = maxQ - return identity on the final rows
    for _, r in fin.iterrows():
        for kind in ("life", "game"):
            resid = r["mean_maxq"] - r[f"mean_return_{kind}"] - r[f"bias_{kind}"]
            checks.append(dict(item=f"{r.algorithm}/{r.phase}/{r.policy}: maxQ-return_{kind}-bias_{kind}",
                               expected=0.0, recovered=resid, ok=bool(abs(resid) < 1e-4)))  # float32 max-Q precision
    for _, r in per.dropna(subset=["bias_life"]).iterrows():
        for kind in ("life", "game"):
            resid = r["mean_maxq"] - r[f"mean_return_{kind}"] - r[f"bias_{kind}"]
            checks.append(dict(item=f"periodic {r.algorithm}@{r.decisions}: identity_{kind}",
                               expected=0.0, recovered=resid, ok=bool(abs(resid) < 1e-4)))  # float32 max-Q precision
    checks = pd.DataFrame(checks)
    checks.to_csv(ANALYSIS / "atari_integrity_checks.csv", index=False)
    out["integrity_all_ok"] = bool(checks.ok.all())
    out["integrity_failures"] = checks[~checks.ok].to_dict("records")

    # ---- coverage (what exists, what is missing)
    cov = []
    for algo, g in per.groupby("algorithm"):
        for col in ["mean_score", "mean_maxq", "mean_return_life", "bias_life", "bias_game"]:
            have = g.dropna(subset=[col])["decisions"]
            cov.append(dict(algorithm=algo, field=col, n=len(have),
                            first=int(have.min()) if len(have) else None,
                            last=int(have.max()) if len(have) else None))
    pd.DataFrame(cov).to_csv(ANALYSIS / "atari_coverage.csv", index=False)

    # ---- final evaluations
    f = fin.set_index(["algorithm", "phase", "policy"])
    rows = []
    for policy in ["paper", "greedy"]:
        q, d = f.loc[("dqn", "final", policy)], f.loc[("double", "final", policy)]
        se_q, se_d = q.score_std / 10, d.score_std / 10           # 100 episodes
        diff = d.mean_score - q.mean_score
        se = np.hypot(se_q, se_d)
        dfw = se ** 4 / (se_q ** 4 / 99 + se_d ** 4 / 99)         # Welch-Satterthwaite
        crit = stats.t.ppf(0.975, dfw)
        rows.append(dict(policy=policy, dqn=q.mean_score, double=d.mean_score,
                         dqn_sd=q.score_std, double_sd=d.score_std, diff=diff,
                         rel_pct=100 * diff / q.mean_score, ratio=d.mean_score / q.mean_score,
                         episode_ci_lo=diff - crit * se, episode_ci_hi=diff + crit * se,
                         dqn_bias_life=q.bias_life, double_bias_life=d.bias_life,
                         dqn_bias_game=q.bias_game, double_bias_game=d.bias_game,
                         bias_life_reduction_pct=100 * (1 - d.bias_life / q.bias_life),
                         bias_game_reduction_pct=100 * (1 - d.bias_game / q.bias_game),
                         dqn_mae_life=q.mae_life, double_mae_life=d.mae_life,
                         dqn_maxq=q.mean_maxq, double_maxq=d.mean_maxq,
                         dqn_return_life=q.mean_return_life, double_return_life=d.mean_return_life,
                         dqn_return_game=q.mean_return_game, double_return_game=d.mean_return_game,
                         dqn_rel_bias_life_pct=100 * q.bias_life / q.mean_return_life,
                         double_rel_bias_life_pct=100 * d.bias_life / d.mean_return_life))
    final = pd.DataFrame(rows)
    final.to_csv(ANALYSIS / "atari_final.csv", index=False)
    out["final"] = final.to_dict("records")

    # ---- best checkpoint: DQN best periodic = 17M (independently re-evaluated);
    # Double DQN best periodic = 25M = last network, so its final rows are its best rows.
    bq = f.loc[("dqn", "final_best", "paper")]
    bqg = f.loc[("dqn", "final_best", "greedy")]
    dq = f.loc[("double", "final", "paper")]
    dqg = f.loc[("double", "final", "greedy")]
    out["best"] = dict(
        dqn_best_at=int(bq.checkpoint_decisions), dqn_best_paper=bq.mean_score, dqn_best_greedy=bqg.mean_score,
        double_best_paper=dq.mean_score, double_best_greedy=dqg.mean_score,
        rel_paper_pct=100 * (dq.mean_score - bq.mean_score) / bq.mean_score,
        rel_greedy_pct=100 * (dqg.mean_score - bqg.mean_score) / bqg.mean_score,
        dqn_best_bias_life=bq.bias_life, dqn_best_bias_game=bq.bias_game,
        dqn_last_vs_best_pct=100 * (f.loc[("dqn", "final", "paper")].mean_score - bq.mean_score) / bq.mean_score,
        dqn_last_vs_best_greedy_pct=100 * (f.loc[("dqn", "final", "greedy")].mean_score - bqg.mean_score) / bqg.mean_score,
        dqn_bias_life_change_best_to_last=f.loc[("dqn", "final", "paper")].bias_life - bq.bias_life,
        episode_diff_ci=None,
    )
    se = np.hypot(bq.score_std, dq.score_std) / 10
    out["best"]["episode_diff_ci"] = [dq.mean_score - bq.mean_score - 1.97 * se,
                                      dq.mean_score - bq.mean_score + 1.97 * se]

    # ---- shared 18M-25M window (comparative) and DQN-only full curve
    win = []
    for algo in ["dqn", "double"]:
        g = per[(per.algorithm == algo) & (per.decisions >= 18_000_000)].sort_values("decisions")
        win.append(dict(algorithm=algo, window="18M-25M (shared)", **window_metrics(g)))
    g = per[per.algorithm == "dqn"].sort_values("decisions")
    win.append(dict(algorithm="dqn", window="1M-25M (DQN only)", **window_metrics(g)))
    win = pd.DataFrame(win)
    win.to_csv(ANALYSIS / "atari_windows.csv", index=False)
    out["windows"] = win.to_dict("records")

    # ---- Q-value and calibration trajectories over the available points
    traj = per[["algorithm", "decisions", "mean_score", "mean_maxq", "mean_return_life",
                "bias_life", "bias_game"]].copy()
    traj.to_csv(ANALYSIS / "atari_trajectories.csv", index=False)
    d = per[per.algorithm == "dqn"].set_index("decisions")
    dd = per[per.algorithm == "double"].set_index("decisions")
    out["trajectories"] = dict(
        dqn_maxq_18M=d.loc[18_000_000, "mean_maxq"], dqn_maxq_25M=d.loc[25_000_000, "mean_maxq"],
        dqn_maxq_1M=d.loc[1_000_000, "mean_maxq"], dqn_maxq_17M=d.loc[17_000_000, "mean_maxq"],
        double_maxq_min=dd["mean_maxq"].min(), double_maxq_max=dd["mean_maxq"].max(),
        dqn_return_life_22M=d.loc[22_000_000, "mean_return_life"],
        dqn_return_life_25M=d.loc[25_000_000, "mean_return_life"],
        dqn_bias_life_22M=d.loc[22_000_000, "bias_life"], dqn_bias_life_25M=d.loc[25_000_000, "bias_life"],
        double_bias_life_range=[dd["bias_life"].min(), dd["bias_life"].max()],
        double_bias_life_18M=dd.loc[18_000_000, "bias_life"],
        double_return_life_range=[dd["mean_return_life"].min(), dd["mean_return_life"].max()],
        # rank association of maxQ and score over the DQN-only curve; descriptive only,
        # 25 autocorrelated points from one run
        dqn_spearman_maxq_score_levels=float(stats.spearmanr(d["mean_maxq"], d["mean_score"]).statistic),
        dqn_spearman_maxq_score_18_25=float(stats.spearmanr(d.loc[18_000_000:, "mean_maxq"],
                                                             d.loc[18_000_000:, "mean_score"]).statistic),
    )
    out["paper_noop_asterix"] = PAPER_NOOP_ASTERIX
    out["paper_ratio"] = PAPER_NOOP_ASTERIX["double"] / PAPER_NOOP_ASTERIX["dqn"]
    out["notes"] = [
        "Periodic and final evaluations use different evaluation seeds (periodic: SeedSequence([seed,0,19]) "
        "= 2283809948; final: SeedSequence([seed,1,19]) = 3144531634 for seed 0), so they are distinct measurements.",
        "Double DQN's best periodic checkpoint is reported as 25M (= last network); selection keeps the first "
        "maximum, which implies every missing 1M-17M Double DQN periodic score was below 6015. This is a "
        "logical bound from the recovered selection record, not a recovered observation.",
    ]
    (ANALYSIS / "atari_summary.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()

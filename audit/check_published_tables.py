"""Reconcile saved Claim B/C tables to raw curves or the independent seed metrics."""
import json

import numpy as np
import pandas as pd

from recalculate import OUT, ROOT, rank_corr


def compare(a, b, tolerance=1e-8):
    np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance, equal_nan=True)


def main():
    t = ROOT / "claim_c/results/tables"
    runs = pd.read_csv(OUT/"seed_metrics.csv")
    inv = pd.read_csv(OUT/"inventory.csv")
    keys = ["experiment", "seed", "algorithm"]
    runs = runs.merge(inv[keys+["run_id","steps"]], on=keys, validate="one_to_one").set_index("run_id")
    ref = pd.read_csv(ROOT/"claim_c/results/data/runs.csv").set_index("run_id")
    assert set(ref.index) == set(runs.index)
    mapping = {"final_score":"final_score","best_score":"selected_score","greedy_score":"greedy_score",
               "final_maxq":"final_q","final_return":"final_return","final_bias":"final_bias","greedy_bias":"greedy_bias",
               "max_drawdown":"drawdown","auc":"auc_per_step","late_std":"late_sd","best_final_gap":"selected_final_gap",
               "late_mean":"late_mean","late_bias":"late_bias"}
    for data in (ref, *(pd.read_csv(t/f).set_index("run_id") for f in ["c5_per_run_metrics.csv","noise_per_run_metrics.csv"])):
        for col, new in mapping.items():
            if col in data:
                compare(data[col], runs.loc[data.index,new])
    c1 = pd.read_csv(t/"c1_performance.csv")
    for r in c1.itertuples():
        g = runs[runs.experiment.eq("runs_paper_"+r.game)]
        col = {"P1_final":"final_score","P2_best":"selected_score","P3_greedy":"greedy_score"}[r.protocol]
        for algo in ["dqn","double"]:
            compare(g.loc[g.algorithm.eq(algo),col].mean(), getattr(r,algo+"_mean"))
    c3 = pd.read_csv(t/"c3_per_run_metrics.csv")
    curves = {}
    for run_id, r in runs.iterrows():
        df = pd.read_csv(ROOT/"MODELS"/run_id/"eval.csv")
        curves[run_id] = df[df.step < r.steps]
    for r in c3.itertuples():
        df = curves[r.run_id]
        score = df.mean_score
        if r.curve_type == "smoothed":
            score = score.rolling(5,center=True,min_periods=1).mean()
        peak = np.maximum.accumulate(score)
        valid = peak > 0
        late = score[df.step > 4000000]
        compare([r.auc,r.max_drawdown,r.relative_drawdown,r.downside_volatility,r.late_mean,r.late_std,r.best_final_gap],
                [np.trapezoid(score,df.step)/(df.step.iloc[-1]-df.step.iloc[0]),(peak-score).max(),
                 ((peak-score)[valid]/peak[valid]).max(),np.maximum(-np.diff(score),0).mean(),
                 late.mean(),late.std(),runs.loc[r.run_id,"selected_final_gap"]])
    for r in pd.read_csv(t/"c3_statistical_results.csv").itertuples():
        g = c3[(c3.game==r.game)&(c3.curve_type==r.curve_type)]
        compare([r.dqn_mean,r.double_mean],[g.loc[g.algorithm==a,r.metric].mean() for a in ["dqn","double"]])
    for filename in ["c4_per_run_correlations.csv","c5_temporal_correlations.csv","noise_temporal_correlations.csv"]:
        for r in pd.read_csv(t/filename).itertuples():
            df = curves[r.run_id]
            x, y = np.diff(df[r.variable]), np.diff(df.mean_score)
            compare(rank_corr(x[:len(x)-r.lag],y[r.lag:]),r.rho)
    per = pd.read_csv(t/"c4_per_run_correlations.csv")
    for r in pd.read_csv(t/"c4_correlation_summary.csv").itertuples():
        v = per[(per.game==r.game)&(per.algorithm==r.algorithm)&(per.variable==r.variable)&(per.lag==r.lag)].rho
        compare([r.mean_rho,r.median_rho,r.std_rho],[v.mean(),v.median(),v.std()])
    diag = pd.read_csv(t/"c4_diagnostics_per_run.csv").set_index("run_id")
    for old,new in [("maxq_vs_score_nonoverlap","rho_q_2"),("return_vs_score_nonoverlap","rho_return_2"),
                    ("bias_vs_score_lag0","rho_bias_0"),("bias_vs_score_lag1","rho_bias_1"),("bias_vs_score_nonoverlap","rho_bias_2")]:
        compare(diag[old],runs.loc[diag.index,new])
    summary = pd.read_csv(t/"c4_diagnostics_summary.csv").set_index(["game","algorithm"])
    compare(summary,diag.groupby(["game","algorithm"])[summary.columns].mean().loc[summary.index])
    for prefix, code in [("c5","target_update"),("noise","reward_noise")]:
        data = pd.read_csv(t/f"{prefix}_per_run_metrics.csv")
        for r in pd.read_csv(t/f"{prefix}_algorithm_effects.csv").itertuples():
            g = data[data[code]==getattr(r,code)]
            if prefix=="noise":
                g = g[g.game==r.game]
            compare([r.dqn_mean,r.double_mean],[g.loc[g.algorithm==a,r.metric].mean() for a in ["dqn","double"]])
        for r in pd.read_csv(t/f"{prefix}_interactions.csv").itertuples():
            g = data if prefix=="c5" else data[data.game==r.game]
            means = g.groupby([code,"algorithm"])[r.metric].mean().unstack()
            uplift = means["double"]-means["dqn"]
            low, high = (4000,12000) if prefix=="c5" else (0,r.reward_noise)
            compare(uplift.loc[high]-uplift.loc[low],r.interaction_effect)
    for r in pd.read_csv(t/"c5_target_update_effects.csv").itertuples():
        frame = pd.read_csv(t/"c5_per_run_metrics.csv")
        means = frame[frame.algorithm==r.algorithm].groupby("target_update")[r.metric].mean()
        compare(means.loc[12000]-means.loc[4000],r.mean_change)
    b = pd.read_csv(ROOT/"claim_b/results/per_run.csv")
    for r in b.itertuples():
        selected = runs[(runs.experiment==r.set)&(runs.seed==r.seed)&(runs.algorithm==r.algo)]
        key = selected.index.item()
        df = curves[key]
        late = df[df.step>4000000]
        raw = ROOT/"MODELS"/key
        greedy = json.loads((raw/"eval_greedy.json").read_text())
        vals = [runs.loc[key,"final_bias"],late.bias.mean(),greedy["bias"]]
        denom = [runs.loc[key,"final_return"],late.mean_return.mean(),greedy["mean_return"]]
        compare(np.round(vals,4),[r.bias_final,r.bias_window,r.bias_greedy])
        compare(np.round(100*np.array(vals)/denom,2),[r.bias_pct_final,r.bias_pct_window,r.bias_pct_greedy])
    print("Claim B seed metrics and Claim C tables reconciled on the columns checked.")


if __name__ == "__main__":
    main()

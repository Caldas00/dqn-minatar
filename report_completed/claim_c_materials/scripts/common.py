"""Shared loading and statistics helpers for the Claim 4 (internal: Claim C) analysis.

All MinAtar quantities are read directly from the archived run directories under
MODELS/ (config.json, eval.csv, final.json, eval_greedy.json). Nothing is trained,
re-evaluated or imputed. Run every script from any directory; paths are resolved
relative to this file.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
MATERIALS = HERE.parent
REPO = MATERIALS.parent.parent           # dqn-minatarFork/
MODELS = REPO / "MODELS"
RECOVERY = REPO / "claim_c_recovery"
ANALYSIS = MATERIALS / "analysis"
TABLES = MATERIALS / "tables"
FIGURES = MATERIALS / "figures"
REPORT_FIGURES = MATERIALS.parent / "figures_claim4"

GAMES = ["asterix", "breakout", "freeway", "seaquest", "space_invaders"]
LABEL = {"asterix": "Asterix", "breakout": "Breakout", "freeway": "Freeway",
         "seaquest": "Seaquest", "space_invaders": "Space Invaders"}
ALGOS = ["dqn", "double"]
ALGO_LABEL = {"dqn": "DQN", "double": "Double DQN"}
# Same hues as the existing Claim 3 figures (DQN red, Double DQN blue).
COLOR = {"dqn": "#d62a2a", "double": "#2a78d6"}

SETS = {
    "runs_paper_asterix": "baseline", "runs_paper_breakout": "baseline",
    "runs_paper_freeway": "baseline", "runs_paper_seaquest": "baseline",
    "runs_paper_space_invaders": "baseline", "runs_tuned_asterix": "target12k",
    "runs_noise1_asterix": "noise", "runs_noise025_breakout": "noise",
    "runs_noise05_breakout": "noise", "runs_pilot_g999_breakout": "pilot",
    "runs_pilot_lr1e3_breakout": "pilot",
}

SMOOTH_WINDOW = 5  # trailing (causal) moving average used for the smoothing sensitivity check


# --------------------------------------------------------------------------- loading
def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (runs, periodic). `periodic` holds only the uniform 10-episode periodic
    checkpoints (step < total_steps); the 100-episode end-of-training row of eval.csv
    is excluded so every curve point has the same evaluation budget."""
    runs, curves = [], []
    for set_name, kind in SETS.items():
        for run_dir in sorted((MODELS / set_name).glob("minatar_*_s*")):
            cfg = _read_json(run_dir / "config.json")["args"]
            final = _read_json(run_dir / "final.json")
            greedy = _read_json(run_dir / "eval_greedy.json")
            ev = pd.read_csv(run_dir / "eval.csv")
            total = int(cfg["total_steps"])
            per = ev[(ev["n_episodes"] == cfg["eval_episodes"]) & (ev["step"] < total)].copy()
            per = per.sort_values("step")
            runs.append(dict(
                run_id=f"{set_name}/{run_dir.name}", set=set_name, kind=kind,
                game=cfg["game"], algorithm=cfg["algo"], seed=int(cfg["seed"]),
                total_steps=total, target_update=int(cfg["target_update"]),
                reward_noise=float(cfg.get("reward_noise", 0.0)), gamma=float(cfg["gamma"]),
                lr=float(cfg["lr"]), device=cfg.get("device"),
                n_periodic=len(per),
                final_score=final["last"]["mean_score"], final_bias=final["last"]["bias"],
                final_maxq=final["last"]["mean_maxq"], final_return=final["last"]["mean_return"],
                best_score=final["best"]["mean_score"], best_bias=final["best"]["bias"],
                best_step=final["best"]["step"], best_selection_score=final["best"]["selection_score"],
                greedy_score=greedy["mean_score"] if greedy else np.nan,
                greedy_bias=greedy["bias"] if greedy else np.nan,
            ))
            per["run_id"] = f"{set_name}/{run_dir.name}"
            curves.append(per)
    return pd.DataFrame(runs), pd.concat(curves, ignore_index=True)


# --------------------------------------------------------------------------- run metrics
def max_drawdown(x):
    return float(np.max(np.maximum.accumulate(x) - x))


def relative_drawdown(x):
    peak = np.maximum.accumulate(x)
    ok = peak > 0
    return float(np.max((peak[ok] - x[ok]) / peak[ok])) if ok.any() else np.nan


def downside_volatility(x):
    return float(np.mean(np.maximum(0.0, -np.diff(x))))


def trailing_mean(x, w=SMOOTH_WINDOW):
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def spearman(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(stats.spearmanr(a, b).statistic)


def run_metrics(runs: pd.DataFrame, periodic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in runs.iterrows():
        g = periodic[periodic["run_id"] == r["run_id"]]
        t = g["step"].to_numpy(float)
        s = g["mean_score"].to_numpy(float)
        b = g["bias"].to_numpy(float)
        q = g["mean_maxq"].to_numpy(float)
        G = g["mean_return"].to_numpy(float)
        T = r["total_steps"]
        late = (t > 0.8 * T) & (t < T)
        sm = trailing_mean(s)
        ds, db, dq, dG = np.diff(s), np.diff(b), np.diff(q), np.diff(G)
        rows.append(dict(
            run_id=r["run_id"],
            auc_norm=float(np.trapezoid(s, t) / (t[-1] - t[0])),
            late_mean=float(s[late].mean()), late_sd=float(s[late].std(ddof=1)),
            late_cv=float(s[late].std(ddof=1) / s[late].mean()) if s[late].mean() > 0 else np.nan,
            n_late=int(late.sum()),
            peak=float(s.max()),
            mdd=max_drawdown(s), rmdd=relative_drawdown(s), dvol=downside_volatility(s),
            mdd_smooth=max_drawdown(sm), rmdd_smooth=relative_drawdown(sm),
            dvol_smooth=downside_volatility(sm),
            dvol_rel=downside_volatility(s) / s.mean() if s.mean() > 0 else np.nan,
            best_minus_final=r["best_score"] - r["final_score"],
            late_bias=float(b[late].mean()), all_bias=float(b.mean()),
            late_maxq=float(q[late].mean()), late_return=float(G[late].mean()),
            # temporal association diagnostics (first differences, Spearman, within run)
            r_bias_lag0=spearman(db, ds),
            r_bias_lag1=spearman(db[:-1], ds[1:]),
            r_bias_nonoverlap=spearman(db[:-2], ds[2:]),
            r_q_lag0=spearman(dq, ds),
            r_q_nonoverlap=spearman(dq[:-2], ds[2:]),
            r_return_lag0=spearman(dG, ds),
            ac_score=spearman(ds[:-1], ds[1:]), ac_return=spearman(dG[:-1], dG[1:]),
            n_diffs=len(ds),
        ))
    return runs.merge(pd.DataFrame(rows), on="run_id")


# --------------------------------------------------------------------------- statistics
def sign_flip_p(d, alternative="two-sided"):
    """Exact sign-flip (paired permutation) test of the mean difference, enumerating
    all 2^n sign assignments. alternative: 'greater', 'less' or 'two-sided'."""
    d = np.asarray(d, float)
    obs = d.mean()
    sims = (np.array(list(product([-1, 1], repeat=len(d)))) * d).mean(axis=1)
    tol = 1e-12
    if alternative == "greater":
        return float(np.mean(sims >= obs - tol))
    if alternative == "less":
        return float(np.mean(sims <= obs + tol))
    return float(np.mean(np.abs(sims) >= abs(obs) - tol))


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    adj = np.minimum(np.maximum.accumulate(pv[order] * np.arange(m, 0, -1)), 1.0)
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def paired(dqn, double, better="greater"):
    """Paired summary of d = Double - DQN. `better` gives the direction that favours
    Double DQN ('greater' for scores, 'less' for drawdown/bias)."""
    dqn, double = np.asarray(dqn, float), np.asarray(double, float)
    d = double - dqn
    n = len(d)
    sd = d.std(ddof=1)
    se = sd / np.sqrt(n)
    crit = stats.t.ppf(0.975, n - 1)
    if np.allclose(d, 0):
        p_t = 1.0
    else:
        p_t = float(stats.ttest_1samp(d, 0.0, alternative=better).pvalue)
    return dict(
        n=n, dqn_mean=dqn.mean(), double_mean=double.mean(), diff=d.mean(),
        ci_lo=d.mean() - crit * se, ci_hi=d.mean() + crit * se,
        rel_pct=100 * d.mean() / abs(dqn.mean()) if dqn.mean() != 0 else np.nan,
        dz=d.mean() / sd if sd > 0 else np.nan,
        double_favoured=int((d > 0).sum() if better == "greater" else (d < 0).sum()),
        p_t_onesided=p_t,
        p_exact_onesided=sign_flip_p(d, better),
        p_exact_twosided=sign_flip_p(d, "two-sided"),
    )


def binom_one_sided(k, n):
    return float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue)


def fmt(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if not sign else s.replace("-", "$-$").replace("+", "$+$")


def fmt_p(p):
    if not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"

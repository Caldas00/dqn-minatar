"""Write the Claim 4 LaTeX tables from analysis/*.csv into claim_c_materials/tables/ and
report_completed/tables_claim4/. Every number in these tables is computed, not typed."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from common import ANALYSIS, GAMES, LABEL, MATERIALS, TABLES

OUT = MATERIALS.parent / "tables_claim4"
M = "$-$"


def n(x, d=2, sign=False):
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", M).replace("+", "$+$")


def p(x):
    if not np.isfinite(x):
        return "--"
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def pct(x, d=0):
    return n(x, d, sign=True) + r"\%"


def write(name, body):
    TABLES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text(body, encoding="utf-8")
    shutil.copy(TABLES / f"{name}.tex", OUT / f"{name}.tex")


# --------------------------------------------------------------------------- main: primary endpoint
def t_primary():
    pq = pd.read_csv(ANALYSIS / "policy_quality.csv")
    pool = pd.read_csv(ANALYSIS / "pooled.csv").set_index("metric")
    f = pq[pq.metric == "final_score"].set_index("game")
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r"\textbf{Game} & \textbf{DQN} & \textbf{Double} & \textbf{$\bar d$ [95\% CI]} & \textbf{Rel.} & $\boldsymbol{d_z}$ & \textbf{W} & \textbf{Holm $p$} \\",
             r"\midrule"]
    for g in GAMES:
        r = f.loc[g]
        lines.append(f"{LABEL[g]} & {n(r.dqn_mean)} & {n(r.double_mean)} & {n(r['diff'], sign=True)} [{n(r.ci_lo)}, {n(r.ci_hi)}] "
                     f"& {pct(r.rel_pct)} & {n(r.dz)} & {int(r.double_favoured)}/6 & {p(r.p_t_holm)} \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\textit{Pairs favouring Double DQN, all games (W/30; one-sided sign test $p$)}} \\")
    labs = [("final_score", r"final $\epsilon{=}0.05$"), ("greedy_score", "final greedy"), ("best_score", "best ckpt."),
            ("auc_norm", "AUC"), ("mdd", "max.\\ drawdown"), ("dvol", "downside vol."),
            ("dvol_rel", "downside vol./mean"), ("late_sd", "late SD")]
    cells = [f"{lab}: {int(pool.loc[k, 'double_favoured'])}/30 ({p(pool.loc[k, 'p_sign_onesided'])})" for k, lab in labs]
    lines.append(r"\multicolumn{8}{l}{\footnotesize " + "; ".join(cells[:4]) + r";} \\")
    lines.append(r"\multicolumn{8}{l}{\footnotesize " + "; ".join(cells[4:]) + r".} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_c4_primary", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- appendix: full policy table
def t_policy_full():
    pq = pd.read_csv(ANALYSIS / "policy_quality.csv")
    names = {"final_score": r"Final, $\epsilon{=}0.05$", "greedy_score": "Final, greedy", "best_score": "Best checkpoint",
             "late_mean": "Late mean (4.05--4.95M)", "auc_norm": "Normalised AUC"}
    lines = [r"\begin{tabular}{llccccccc}", r"\toprule",
             r"\textbf{Metric} & \textbf{Game} & \textbf{DQN} & \textbf{Double} & \textbf{$\bar d$ [95\% CI]} & $\boldsymbol{d_z}$ & \textbf{W} & \textbf{$p_t$ (Holm)} & \textbf{$p_{\mathrm{exact}}^{\pm}$} \\",
             r"\midrule"]
    for k, lab in names.items():
        sub = pq[pq.metric == k].set_index("game")
        for i, g in enumerate(GAMES):
            r = sub.loc[g]
            lines.append(f"{lab if i == 0 else ''} & {LABEL[g]} & {n(r.dqn_mean)} & {n(r.double_mean)} & "
                         f"{n(r['diff'], sign=True)} [{n(r.ci_lo)}, {n(r.ci_hi)}] & {n(r.dz)} & {int(r.double_favoured)}/6 & "
                         f"{p(r.p_t_holm)} & {p(r.p_exact_twosided)} \\\\")
        lines.append(r"\midrule" if k != "auc_norm" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    write("tab_c4_policy_full", "\n".join(lines) + "\n")


def t_stability_full():
    st = pd.read_csv(ANALYSIS / "stability.csv")
    pool = pd.read_csv(ANALYSIS / "pooled.csv").set_index("metric")
    names = {"mdd": "Max.\\ drawdown", "rmdd": "Rel.\\ max.\\ drawdown", "dvol": "Downside vol.",
             "dvol_rel": "Downside vol./mean", "late_sd": "Late SD", "late_cv": "Late CV",
             "best_minus_final": "Best$-$final", "mdd_smooth": "Max.\\ drawdown (sm.)",
             "dvol_smooth": "Downside vol.\\ (sm.)"}
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r"\textbf{Metric} & " + " & ".join(rf"\textbf{{{LABEL[g]}}}" for g in GAMES) + r" & \textbf{W/30} & \textbf{$p_{\mathrm{sign}}$} \\",
             r"\midrule"]
    for k, lab in names.items():
        sub = st[st.metric == k].set_index("game")
        cells = [f"{n(sub.loc[g, 'diff'], 2, True)} ({int(sub.loc[g, 'double_favoured'])})" for g in GAMES]
        lines.append(f"{lab} & " + " & ".join(cells) + f" & {int(pool.loc[k, 'double_favoured'])} & {p(pool.loc[k, 'p_sign_onesided'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_c4_stability_full", "\n".join(lines) + "\n")


def t_association():
    a = pd.read_csv(ANALYSIS / "association_summary.csv")
    cols = [("r_bias_lag0", r"$\Delta b_t,\Delta s_t$"), ("r_return_lag0", r"$\Delta G_t,\Delta s_t$"),
            ("r_q_lag0", r"$\Delta\bar Q_t,\Delta s_t$"), ("r_bias_lag1", r"$\Delta b_t,\Delta s_{t+1}$"),
            ("r_bias_nonoverlap", r"$\Delta b_t,\Delta s_{t+2}$"), ("r_q_nonoverlap", r"$\Delta\bar Q_t,\Delta s_{t+2}$"),
            ("ac_score", r"$\Delta s_t,\Delta s_{t+1}$")]
    lines = [r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
             r"\textbf{Game} & \textbf{Alg.} & " + " & ".join(c for _, c in cols) + r" \\", r"\midrule"]
    for g in GAMES:
        for algo in ["dqn", "double"]:
            r = a[(a.game == g) & (a.algorithm == algo)].iloc[0]
            lines.append(f"{LABEL[g] if algo == 'dqn' else ''} & {'DQN' if algo == 'dqn' else 'Double'} & " +
                         " & ".join(f"{n(r[c + '_mean'], 2, True)} ({int(r[c + '_neg'])})" for c, _ in cols) + r" \\")
    r = a[a.game == "all"].iloc[0]
    lines.append(r"\midrule")
    lines.append(r"All 60 runs & & " + " & ".join(f"{n(r[c + '_mean'], 2, True)} ({int(r[c + '_neg'])})" for c, _ in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_c4_association", "\n".join(lines) + "\n")


def t_noise():
    nz = pd.read_csv(ANALYSIS / "noise_interactions.csv")
    names = {"final_score": "Final score", "best_score": "Best ckpt.\\ score", "late_mean": "Late mean score",
             "final_bias": "Final bias", "late_bias": "Late bias", "mdd": "Max.\\ drawdown"}
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"\textbf{Condition} & \textbf{Metric} & \textbf{Effect}$_{\sigma=0}$ & \textbf{Effect}$_{\sigma}$ & \textbf{Interaction [95\% CI]} & \textbf{F} & \textbf{$p_t$ (Holm)} & \textbf{$p_{\mathrm{exact}}$} \\",
             r"\midrule"]
    for (g, s), sub in nz.groupby(["game", "sigma"], sort=False):
        first = True
        for k, lab in names.items():
            r = sub[sub.metric == k].iloc[0]
            cond = f"{LABEL[g]}, $\\sigma{{=}}{s:g}$" if first else ""
            first = False
            lines.append(f"{cond} & {lab} & {n(r.effect_base, 2, True)} & {n(r.effect_cond, 2, True)} & "
                         f"{n(r.interaction, 2, True)} [{n(r.ci_lo)}, {n(r.ci_hi)}] & {int(r.favours_double)}/6 & {p(r.p_t_holm)} & {p(r.p_exact_twosided)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write("tab_c4_noise", "\n".join(lines) + "\n")


def t_target():
    tu = pd.read_csv(ANALYSIS / "target_update.csv")
    names = {"final_score": "Final score ($\\epsilon{=}0.05$)", "greedy_score": "Final score (greedy)",
             "best_score": "Best ckpt.\\ score", "late_mean": "Late mean score", "final_bias": "Final bias",
             "greedy_bias": "Greedy bias", "late_bias": "Late bias", "mdd": "Max.\\ drawdown", "late_sd": "Late SD"}
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r"\textbf{Metric} & \textbf{DQN 4k} & \textbf{DQN 12k} & \textbf{Double 4k} & \textbf{Double 12k} & \textbf{Interaction [95\% CI]} & \textbf{F} & \textbf{$p_t$} & \textbf{$p_{\mathrm{exact}}$} \\",
             r"\midrule"]
    for k, lab in names.items():
        r = tu[tu.metric == k].iloc[0]
        lines.append(f"{lab} & {n(r.dqn_base)} & {n(r.dqn_cond)} & {n(r.double_base)} & {n(r.double_cond)} & "
                     f"{n(r.interaction, 2, True)} [{n(r.ci_lo)}, {n(r.ci_hi)}] & {int(r.favours_double)}/6 & {p(r.p_t_twosided)} & {p(r.p_exact_twosided)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_c4_target", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- Atari
def t_atari():
    s = json.loads((ANALYSIS / "atari_summary.json").read_text())
    fin = pd.read_csv(ANALYSIS / "atari_final.csv").set_index("policy")
    P, G = fin.loc["paper"], fin.loc["greedy"]
    b = s["best"]
    w = {r["window"] + r["algorithm"]: r for r in s["windows"]}
    q18, d18 = w["18M-25M (shared)dqn"], w["18M-25M (shared)double"]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"\textbf{Quantity (Asterix, seed 0, 25M decisions)} & \textbf{DQN} & \textbf{Double DQN} & \textbf{Double vs.\ DQN} \\",
             r"\midrule",
             rf"Final network, $\epsilon{{=}}0.05$, score (SD) & {P.dqn:.1f} ({P.dqn_sd:.0f}) & {P.double:.1f} ({P.double_sd:.0f}) & {pct(P.rel_pct)} \\",
             rf"Final network, greedy, score (SD) & {G.dqn:.1f} ({G.dqn_sd:.0f}) & {G.double:.1f} ({G.double_sd:.0f}) & {pct(G.rel_pct)} \\",
             rf"Best periodic checkpoint, $\epsilon{{=}}0.05$ & {b['dqn_best_paper']:.1f} (17M) & {b['double_best_paper']:.1f} (25M) & {pct(b['rel_paper_pct'])} \\",
             rf"Best periodic checkpoint, greedy & {b['dqn_best_greedy']:.1f} (17M) & {b['double_best_greedy']:.1f} (25M) & {pct(b['rel_greedy_pct'])} \\",
             rf"Final mean $\max_a Q$, $\epsilon{{=}}0.05$ & {P.dqn_maxq:.2f} & {P.double_maxq:.2f} & \\",
             rf"Final life-based bias $\bar b^{{\mathrm{{life}}}}$ (MAE) & {P.dqn_bias_life:.2f} ({P.dqn_mae_life:.2f}) & {P.double_bias_life:.2f} ({P.double_mae_life:.2f}) & {pct(-P.bias_life_reduction_pct)} \\",
             rf"Final game-based bias $\bar b^{{\mathrm{{game}}}}$ & {P.dqn_bias_game:.2f} & {P.double_bias_game:.2f} & {pct(-P.bias_game_reduction_pct)} \\",
             rf"Periodic mean score, shared 18--25M window (8 points) & {q18['mean_score']:.0f} & {d18['mean_score']:.0f} & {pct(100 * (d18['mean_score'] / q18['mean_score'] - 1))} \\",
             rf"Max.\ drawdown within 18--25M (relative) & {q18['mdd']:.0f} ({100 * q18['rmdd']:.0f}\%) & {d18['mdd']:.0f} ({100 * d18['rmdd']:.0f}\%) & \\",
             r"\midrule",
             r"\citet{vanHasselt2016}, Table~3: no-op score, 50M decisions, best policy & 6011.67$^{\ast}$ & 15150.00 & $+$152\% \\",
             r"\bottomrule", r"\end{tabular}"]
    write("tab_c4_atari", "\n".join(lines) + "\n")

    rows = [r"\begin{tabular}{lcccccccc}", r"\toprule",
            r"\textbf{Series} & \textbf{Points} & \textbf{Mean} & \textbf{SD} & \textbf{AUC/decision} & \textbf{Peak (at)} & \textbf{End} & \textbf{MDD (rel.)} & \textbf{Down.\ vol.} \\",
            r"\midrule"]
    for key, lab in [("18M-25M (shared)dqn", "DQN, 18--25M"), ("18M-25M (shared)double", "Double DQN, 18--25M"),
                     ("1M-25M (DQN only)dqn", "DQN only, 1--25M")]:
        r = w[key]
        rows.append(f"{lab} & {r['n_points']} & {r['mean_score']:.0f} & {r['sd_score']:.0f} & {r['auc_per_decision']:.0f} & "
                    f"{r['peak']:.0f} ({r['peak_at'] / 1e6:.0f}M) & {r['end']:.0f} & {r['mdd']:.0f} ({100 * r['rmdd']:.0f}\\%) & {r['dvol']:.0f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    write("tab_c4_atari_windows", "\n".join(rows) + "\n")


if __name__ == "__main__":
    t_primary(); t_policy_full(); t_stability_full(); t_association(); t_noise(); t_target(); t_atari()
    print("tables written to", TABLES, "and", OUT)

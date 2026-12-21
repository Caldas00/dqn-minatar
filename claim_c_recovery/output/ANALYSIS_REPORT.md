# Claim C analysis report: Double DQN policy quality, stability and overestimation

UZH Reinforcement Learning, project P42 (group 11). Claim C, shown on the poster as **Claims 4.1–4.3**. Author: Matei Ciobanu.

On MinAtar (5 games × 6 seeds, 5M steps), Double DQN reliably reduces overestimation. It does **not** produce higher scores or clearly more stable learning. None of the policy-quality or stability effects is significant after Holm correction.

On full Atari Asterix (paper protocol, one matched seed, 25M decisions), Double DQN ends with a **3.7× higher** independently evaluated score (6,191.5 vs. 1,671, +271%) and **82% less** signed overestimation (+2.08 vs. +11.26). DQN loses 68% of its best-checkpoint score after 17M while its max Q rises. This matches the qualitative pattern of the paper's Figure 3. It is one seed with partially recovered logs, so the Atari result is **descriptive support**: it is neither a statistically established effect nor causal evidence.

Claim mapping: original C1 (final policy quality) → poster 4.1, C3 (stability) → 4.2, C4 (overestimation ↔ performance) → 4.3. C2 (performance throughout training) is reported only for the shared 18–25M window. C5 is summarized from existing MinAtar results. C6 is untested.

All numbers below come from `metrics/*.csv`, produced by `scripts/analyze_claim_c.py`. Data provenance is in `DATA_PROVENANCE.md`.

---

## 1. Research questions and claims tested

The paper claims that Double DQN "improves over DQN both in terms of value accuracy and in terms of policy quality" (p. 4). It says learning is "much more stable" (Fig. 3). It also claims that "the overestimations of DQN were indeed leading to poorer policies" (p. 1), and observes that in Asterix and Wizard of Wor "the scores drop when the overestimations begin" (Fig. 3).

- **C1 / 4.1:** Does Double DQN achieve higher final scores under the same budget?
- **C3 / 4.2:** Is Double DQN's evaluated performance more stable during training?
- **C4 / 4.3:** Is lower overestimation associated with better policy performance?

## 2. Experimental setups

| | MinAtar (existing) | Atari Asterix (new) |
|---|---|---|
| Games | Asterix, Breakout, Freeway, Seaquest, Space Invaders | Asterix (ALE 0.12.1, minimal action set, 9 actions) |
| Seeds | 6 matched pairs per game (30 pairs) | 1 matched pair (seed 0) |
| Budget | 5M steps | 25M decisions (paper: 50M) |
| Input | 10×10 object planes | 84×84×4 luminance frames, max-pooled, frame repeat 4 |
| Rewards | unclipped | clipped to [−1, 1] for learning; raw scores for evaluation |
| Periodic evaluation | every 50k steps, 10 episodes | every 1M decisions, 100 episodes, ε = 0.05 |
| Final evaluation | 100 episodes, ε = 0.05 and greedy | 100 held-out episodes, ε = 0.05 and greedy, final and best checkpoint |
| Bias | mean max Q − discounted return from the same states | same, with returns to life loss ("life") and to game over ("game") |

The Atari implementation and its protocol choices are documented in `ATARI_IMPLEMENTATION_REPORT.md`. These include the 10k-decision target copy, centered RMSProp with the historical denominator, life-loss bootstrap masking, and a 1M-decision ε anneal after a 50k warm-up.

---

## 3. MinAtar findings (verified from raw run files)

`analyze_claim_c.py` recomputes every headline MinAtar number from `MODELS/runs_paper_*`. All 40 cross-checked quantities match the published tables (`metrics/minatar_crosscheck_vs_published.csv`).

### 3.1 Policy quality (C1)

- Final network, ε = 0.05 (P1): Double DQN's mean is lower in **all 5 games**. Relative differences range from −1.2% (Freeway) to −25.0% (Breakout). Double DQN is higher in **13/30** seed pairs. Holm-adjusted one-sided p = 1.0 in every game.
- Best checkpoint (P2): Double DQN is higher on Seaquest (+4.5%) and Space Invaders (+2.1%) and lower on the other three games. None is significant.
- Greedy (P3): lower in all 5 games. None is significant.

**Verdict: not supported.** We find no evidence that Double DQN improves final policies on MinAtar at 5M steps. With 6 pairs per game the confidence intervals are wide (Space Invaders' final-score CI spans more than 80 points), so moderate effects in either direction cannot be excluded.

### 3.2 Stability (C3)

The metrics are computed on the 99 periodic evaluations of each run, using the `claim_c/c3_stability.py` definitions.

| Metric | Games where Double DQN's mean is better | Seed pairs favouring Double DQN | Smallest Holm p |
|---|---|---|---|
| Max drawdown | 4/5 | 15/30 | 0.27 |
| Relative max drawdown | 2/5 | 9/30 | 0.44 |
| Downside volatility | 5/5 | 23/30 | 0.12 |

Sensitivity: if the 5M endpoint row is included in each curve, the counts become 12/30 (max drawdown) and 22/30 (downside volatility). The drawdown result therefore depends on a single evaluation point, which further weakens it.

**Verdict: not supported.** Downside volatility hints at fewer or smaller short-term drops. It is not significant, and it is confounded with Double DQN's lower score level, since smaller scores allow smaller absolute drops.

### 3.3 Overestimation and performance (C4)

- Double DQN lowers bias: late-training signed bias is lower in 27/30 pairs, greedy final bias in 24/30 (Claim B tables).
- **Contemporaneous** Spearman correlations between changes in bias and changes in score are strongly negative in all 60 runs (≈ −0.80 to −0.89). This is largely **mathematical coupling**: bias = max Q − return, and return moves with score.
- **Lag-1** correlations are *positive* in all 60 runs. This contradicts the claim that rising bias predicts later decline, and is explained by negative lag-1 autocorrelation of score differences (all 60 runs).
- **Non-overlapping** intervals give mean correlations between −0.044 and +0.085. Only 31/60 runs are negative.
- Extensions: reward noise raised bias in both algorithms, and Double DQN removed more of it, but there was no significant gain in score or drawdown. A longer target-update interval (12k) cut bias sharply (Double DQN late bias 0.91 → 0.06) without improving scores. The score interaction was +0.64 [−7.39, +8.66].

**Verdict: not supported.** On MinAtar, lower bias did not translate into better policies. The experiments do not rule out a causal role of overestimation under other conditions.

---

## 4. Atari Asterix findings (one seed, recovered data)

### 4.1 Final policy quality (C1)

Independent evaluations used 100 episodes on held-out starts with an identical evaluation seed for both algorithms (`metrics/atari_final_comparison.csv`).

| Comparison | DQN | Double DQN | Relative | 95% interval, evaluation noise only* |
|---|---:|---:|---:|---|
| Final network, ε = 0.05 | 1,671 (SE 106) | 6,191.5 (SE 188) | **+270.5%** | +4,098 to +4,943 |
| Final network, greedy | 1,882 | 7,408.5 | **+293.7%** | +5,121 to +5,932 |
| Best checkpoint, ε = 0.05 | 5,219 (17M) | 6,191.5 (25M) | **+18.6%** | +425 to +1,520 |
| Best checkpoint, greedy | 4,989.5 (17M) | 7,408.5 (25M) | **+48.5%** | +1,856 to +2,982 |

\*The SE is score SD/√100 per algorithm, combined as for independent samples. It describes episode-to-episode variability **for these two fixed trained networks**. It does *not* describe variability across training seeds and cannot support a claim that Double DQN beats DQN in general. Training-seed variance in Atari DQN is known to be large.

Double DQN beats DQN under all four comparisons. Its advantage is largest against DQN's final network, because DQN collapsed late (§4.3). Even against DQN's own best independently evaluated checkpoint, Double DQN's final network scores 19% higher (ε = 0.05) or 48% higher (greedy).

**Context, not a like-for-like comparison:** at 50M decisions the paper reports no-op Asterix scores of 6,011.67 (DQN, from Mnih et al.) and 15,150 (Double DQN). Our Double DQN reaches 6,191.5 at half that budget, on a different ALE version.

### 4.2 Overestimation (C4, value side)

| Final network | DQN | Double DQN | Change |
|---|---:|---:|---:|
| Mean max Q (ε = 0.05) | 14.25 | 7.17 | −49.7% |
| Signed bias, life return (ε = 0.05) | +11.26 | +2.08 | **−81.6%** |
| Signed bias, game return (ε = 0.05) | +10.41 | +1.39 | **−86.6%** |
| MAE, life return | 11.26 | 2.22 | −80.3% |
| Signed bias, life (greedy) | +10.52 | +1.58 | −85.0% |
| Signed bias, game (greedy) | +9.79 | +1.09 | −88.8% |
| Bias as % of life return (ε = 0.05) | 377% | 41% | |
| DQN best checkpoint (17M), life bias | +5.86 | (+2.08 final) | −64.6% |

Life-based and game-based bias agree in sign and in ranking. Game-based bias is slightly smaller for both algorithms, because game returns are longer and larger. Both algorithms overestimate. Double DQN reduces the overestimation but does not remove it. For DQN, MAE ≈ |bias|, so almost every sampled state is overestimated.

### 4.3 The late DQN collapse

- Periodic score peaked at **5,552 (17M)**, stayed between 3,988 and 5,278 through 23M, then fell to 3,239.5 (24M) and **1,671.5 (25M)**. That is **−69.9%** under the periodic protocol (100 episodes, ε = 0.05, fixed periodic start seeds). Over the same checkpoints, periodic mean max Q rose from 10.79 to 14.50. Poster v2 quotes only these periodic numbers. The independent-evaluation numbers below use held-out starts and are not mixed with them.
- Independent evaluation confirms the collapse: 5,219 at 17M vs. 1,671 at 25M (**−68.0%**, ε = 0.05). The greedy policy shows the same drop (4,989.5 → 1,882, −62.3%).
- Over the same interval DQN's max Q rose from 10.76 to 14.25. The steepest rise (12.19 → 14.50, periodic) coincides with the two steepest score drops.
- **Bias decomposition, DQN 22M → 25M** (`metrics/atari_bias_decomposition.csv`): life bias rose +4.66 (7.02 → 11.68). About **56%** of the rise comes from higher max Q (+2.60) and **44%** from lower realised returns (−2.06), because the worse policy collects less. The bias increase therefore partly *reflects* the collapse as well as accompanying it. This is the same coupling found on MinAtar.
- Earlier, DQN also had transient dips (2,651 at 12M; 3,988.5 at 19M) and recovered from both. The 25M endpoint is the last observation, so we cannot tell whether DQN would have recovered again.

### 4.4 Stability over the shared 18–25M window (C3)

Eight checkpoints per algorithm, metric definitions identical to MinAtar (`metrics/atari_stability_shared_18_25M.csv`).

| Metric (18–25M) | DQN | Double DQN | Favours |
|---|---:|---:|---|
| Max drawdown (points) | 3,606 | 1,540 | Double |
| Relative max drawdown | 68.3% | 27.9% | Double |
| Downside volatility (mean drop per step) | 709.5 | 220.0 | Double |
| SD of periodic score | 1,219 | 1,055 | Double (small) |
| Mean periodic score (partial-window C2) | 4,190 | 4,714 (+12.5%) | Double |
| Time-averaged AUC, 18–25M only (C2) | 4,297 | 4,768 (+11.0%) | Double |
| SD of periodic max Q | 1.19 | 0.16 | Double |
| Number of declines (of 7 steps) | 4 | 4 | equal |

Notes:

- Double DQN's window includes a low first point (2,661 at 18M). Its preceding trajectory is unknown, so we cannot tell whether 18M was a dip or a still-rising phase. Starting the window at 19M removes it: Double DQN's SD falls to 704 vs. DQN's 1,238, and the drawdown metrics are unchanged (`atari_stability_sensitivity_19_25M.csv`).
- Double DQN's largest drawdown (5,525 at 19M → 3,985 at 23M, −28%) was followed by recovery to its observed best at 25M.
- **Full-training stability and full-training AUC are not computed for Double DQN**, because 1–17M is missing. DQN alone over 1–25M has max drawdown 3,880.5 (69.9% of its 17M peak) and downside volatility 396 (`atari_dqn_full_curve_stability.csv`). There is no Double DQN counterpart for these values.

### 4.5 Q estimates, overestimation and performance (C4)

Spearman correlations are in `metrics/atari_q_score_association.csv`. They are descriptive only. Consecutive checkpoints of one run are autocorrelated, so no p-values are reported.

| Series | n | ρ |
|---|---:|---:|
| DQN max Q vs. score, 17–25M (after its peak) | 9 | −0.95 |
| DQN max Q vs. score, 18–25M | 8 | −0.93 |
| DQN Δmax Q vs. Δscore, 18–25M | 7 | −0.71 |
| Double DQN max Q vs. score, 18–25M | 8 | −0.24 |
| Double DQN Δmax Q vs. Δscore, 18–25M | 7 | +0.29 |
| DQN max Q vs. score, 1–25M | 25 | +0.04 |
| Double DQN life bias vs. score, 18–25M | 8 | −0.95 (coupled) |

**Interpretation.**

- **Established for this seed.** DQN's estimates were larger, more biased and more volatile than Double DQN's. In DQN's late phase, higher max Q went with lower scores. Double DQN's max Q stayed nearly flat (7.15–7.62) and showed little relation to its score.
- Across the full DQN run the correlation is ≈ 0. Early in training, Q and score rise together as the agent learns. The negative relation is specific to the late phase. This is what the paper's Figure 3 describes: scores drop when the overestimations begin.
- Bias–score correlations (ρ ≈ −0.95 for Double DQN) are mostly mathematical coupling and should not be read as evidence of a mechanism.
- **Not established.** We cannot show that overestimation *caused* the DQN collapse. Temporal precedence cannot be resolved at a 1M-decision grid. There is no intervention: we did not, for example, hold the policy fixed and vary the bias, or vice versa. And there is a single seed. Rising Q-values could be a consequence of a deteriorating policy, a symptom of a shared cause such as feedback in bootstrapped targets or replay distribution shift, or a cause. The data cannot distinguish these.

### 4.6 Verdicts for Atari

| Claim | Atari Asterix verdict |
|---|---|
| 4.1 Higher final score | **Supported descriptively (1 seed).** Higher under all four final/best comparisons. |
| 4.2 More stable | **Supported descriptively over 18–25M (1 seed).** Lower drawdown, relative drawdown and downside volatility. Full-training stability is not testable. |
| 4.3 Lower bias ↔ better play | **Association observed, consistent with the paper; not causal.** |

---

## 5. Why MinAtar and Atari differ

**Empirically established:**

1. On MinAtar, Double DQN lowers bias consistently but does not improve scores at 5M steps (30 pairs).
2. On Atari Asterix, with the paper protocol and one seed, Double DQN lowers bias and scores much higher at 25M, mainly because DQN collapses late.
3. On MinAtar, lowering bias by other means (target-update interval, reward-noise conditions) also failed to improve scores. Lower bias alone is not sufficient for better policies there.

**Plausible explanations (not tested here):**

- **Action rankings vs. value offsets.** The greedy policy depends on the *ranking* of actions, not on the level of the estimates. A bias shared roughly equally across actions changes calibration without changing actions. In MinAtar, DQN's bias may be largely such a common offset. In Atari, the overestimation may grow large and action-specific enough, together with longer training and bootstrapping feedback, to corrupt rankings. Action gaps and per-action errors were not logged, so this cannot be checked.
- **Magnitude and feedback.** DQN's Atari bias reached about 377% of the true life return, against roughly 10–90% on MinAtar (Claim B, M1–M3). Large errors feed back through bootstrapped targets. A collapse mechanism that needs large, growing errors may simply not be triggered within MinAtar's 5M steps.
- **Training horizon.** The Atari collapse appeared after 17M decisions. MinAtar runs stop at 5M steps. Late-training effects may not have been reached.
- **Representation and function approximation.** Pixel inputs and a convolutional encoder vs. hand-separated object planes. These change both how errors arise and how strongly they are shared across actions. A shared state-level error does not change the argmax.
- **Reward processing.** Atari clips rewards to [−1, 1]. MinAtar rewards are unclipped and small. Reward scale changes the relative size of estimation noise and action gaps.
- **Other protocol differences.** These include replay size and warm-up, evaluation episodes, life-loss handling and the optimizer denominator. The audit (`REPRODUCIBILITY_AUDIT.md` §7) ranks these as plausible but unverified.

**Untested hypotheses:**

- That Atari DQN's collapse is caused by overestimation rather than accompanied by it.
- That MinAtar would show a Double DQN advantage at longer horizons.
- That the Atari result generalizes to other seeds or games. The paper itself reports no universal per-game benefit (e.g. no-op Breakout favours DQN).

Because these factors are **confounded**, the two settings differ in all of them at once. These experiments cannot attribute the discrepancy to any single factor.

---

## 6. Limitations

1. **One Atari seed.** Every Atari comparison is a single matched pair. No training-seed significance is claimed. The intervals in §4.1 reflect evaluation noise only.
2. **Partial, recovered logs.** The Atari data are transcriptions of terminal output, not original files. Double DQN periodic data for 1–17M and DQN returns/bias for 1–21M are missing. There is no per-episode data.
3. **Half the paper's horizon** (25M vs. 50M decisions). The DQN collapse at 24–25M is at the end of the observed window. Its persistence is unknown.
4. **One game.** Asterix is one of the games where the paper highlights the effect (Fig. 3). It may be favourable to the claim.
5. **Descriptive associations.** Bias is mathematically coupled to returns. Correlations over consecutive checkpoints are autocorrelated. There was no causal intervention.
6. **Implementation differences from the original** (ALE 0.12.1 vs. Xitari, PyTorch defaults, preprocessing details). The comparison is internally matched but not an exact historical reproduction.
7. **MinAtar power.** Six pairs per game leave wide intervals. "Not significant" is not evidence of no effect.
8. **C6 (robustness to initial conditions / human starts)** was not tested. C2 was evaluated only over the shared 18–25M window.

## 7. Files

| File | Content |
|---|---|
| `metrics/atari_validation_checks.csv` | data-consistency checks (all pass) |
| `metrics/atari_final_comparison.csv` | final, greedy and best-checkpoint comparisons, relative changes, evaluation-noise intervals |
| `metrics/atari_dqn_collapse_independent.csv` | DQN 17M vs. 25M independent evaluations |
| `metrics/atari_stability_shared_18_25M.csv` | stability and partial-window C2 metrics |
| `metrics/atari_stability_sensitivity_19_25M.csv` | sensitivity without Double DQN's 18M point |
| `metrics/atari_dqn_full_curve_stability.csv` | DQN-only 1–25M metrics |
| `metrics/atari_bias_decomposition.csv` | Δbias = Δmax Q − Δreturn |
| `metrics/atari_q_score_association.csv` | descriptive Spearman correlations |
| `metrics/minatar_recomputed_*.csv`, `minatar_crosscheck_vs_published.csv` | MinAtar re-verification |
| `figures/fig_c_poster_atari_curves.*` | poster Fig. C (score and max Q / return curves) |
| `figures/fig_atari_final_scores.*` | final, greedy and best-checkpoint scores with evaluation-noise whiskers |
| `figures/fig_atari_final_bias.*` | final life/game bias, ε = 0.05 and greedy |
| `figures/fig_atari_late_q_vs_score.*` | late-training max Q vs. score paths |
| `scripts/` | `analyze_claim_c.py`, `make_figures.py`, `build_poster.py`, `qa_poster.py`, `inspect_poster.py`, `render_poster.py` |

Reproduce from the repository root (Windows with PowerPoint for the last two steps):

```
python claim_c_recovery/output/scripts/analyze_claim_c.py
python claim_c_recovery/output/scripts/make_figures.py
python claim_c_recovery/output/scripts/build_poster.py
python claim_c_recovery/output/scripts/qa_poster.py
```

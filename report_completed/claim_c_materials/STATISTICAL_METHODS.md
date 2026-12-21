# Statistical methods — Claim 4

## Units and independence
- Unit of inference: one training run. DQN and Double DQN with the same seed form a matched pair (same initial
  network, same environment/evaluation seeds). n = 6 pairs per game/condition (pilots: 2).
- Periodic checkpoints within a run are temporally dependent and are only summarised within the run
  (AUC, drawdown, correlations), never used as independent observations.
- Atari: one run per algorithm. The 100 evaluation episodes quantify only evaluation noise of a fixed network
  (reported as "episode-level", Welch interval). There is no training-seed inference for Atari.

## Metric definitions (s_k: 10-episode periodic mean score, k = 1..99, 50k..4.95M steps)
- Final score (primary): final network, 100 held-out episodes, ε=0.05. Greedy: same, ε=0. Best checkpoint: highest
  periodic score, re-evaluated on held-out episodes. Late mean: checkpoints in (4.0M, 5.0M) → 19 points.
- Normalised AUC = trapz(s, t) / (t_K − t_1).
- P_k = max_{j≤k} s_j; MDD = max_k (P_k − s_k); RMDD = max_{k: P_k>0} (P_k − s_k)/P_k;
  DV = mean_k max(0, s_{k−1} − s_k); DV/mean = DV / mean_k s_k; late SD (ddof=1); late CV = SD/mean;
  best−final = best-checkpoint score − final score; smoothing sensitivity: trailing 5-point mean (causal).
- Bias b_k = mean over evaluation states of max_a Q(S_t,a) − mean of G_t = Σ γ^j R_{t+j+1} (γ=0.99, true rewards).
  Atari: G^life truncated at life loss (matches the masked learning target), G^game at game over, clipped rewards.
- Association: within-run Spearman ρ of first differences: (Δb_k, Δs_k), (Δb_k, Δs_{k+1}), (Δb_k, Δs_{k+2}) and the
  same with Δ mean-max-Q; also (ΔG_k, Δs_k) and the lag-1 autocorrelation of Δs.

## Tests
- Paired difference d_i = Double − DQN. Mean, 95% t-interval (df=5), d_z = mean/SD, W = pairs favouring Double.
- Confirmatory: one-sided paired t-test in the paper's direction (scores higher; drawdown/volatility/bias lower),
  Holm-adjusted over the 5 games within each metric (Holm 1979).
- Robustness: exact sign-flip test enumerating all 2^6 = 64 assignments (one- and two-sided). Minimum one-sided
  p = 1/64 = 0.0156, minimum two-sided 0.031; after Holm over 5 games the smallest attainable is 0.078 > 0.05, so
  exact per-game tests cannot reach significance: a power limitation, stated explicitly in the report.
- Pooled: one-sided binomial sign test on the 30 game-seed pairs (as used for Claim 3.2). Caveat: the same seed
  labels recur across games and the games are a fixed, not random, set.
- Interactions (noise, target period): per-seed difference-in-differences (d_cond − d_base), t-interval,
  two-sided t-test and exact sign-flip; for noise, Holm over the three noise conditions within metric.
  Seeds are paired by label across sets; noise sets differ in backend (CUDA vs MPS/CPU) from the baselines.
- Association results are summarised per game×algorithm (mean ρ, count negative) and across the 60 runs; the runs
  are independent, the checkpoints within a run are not.

## Assumptions and their checks
- t-procedures assume approximately normal seed differences; with n=6 this is unverifiable, hence the exact test.
- Exchangeability under H0 for the sign-flip test is justified by seed-matched pairing.
- Non-significant ≠ equivalent; intervals are reported to show which effect sizes remain compatible.
- Confirmatory family: only the primary endpoint (final ε=0.05 score, 5 games). All other endpoints, extensions,
  pilots and correlations are exploratory and reported with their multiplicity stated.

## Derivations used in the report
1. Coupling: Cov(Δb,Δs) = Cov(ΔQ̄,Δs) − Cov(ΔḠ,Δs); Ḡ and s come from the same episodes.
2. Differenced noise: s_k = μ_k + e_k ⇒ Corr(Δs_k,Δs_{k+1}) → −1/2 when Var(Δμ) ≪ σ_e².
3. Lag-one coupling: Cov(e^G_k, e_k) = κ > 0 ⇒ Cov(Δb_k, Δs_{k+1}) ≈ +κ.
4. Offset invariance: argmax_a [Q(s,a) + c(s)] = argmax_a Q(s,a); bias is additive in E[c(S)].

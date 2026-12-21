# Claim 4.3 — extended temporal lags (MinAtar)

**Data:** 60 baseline training runs (5 games × {DQN, Double DQN} × 6 seeds), `MODELS/runs_paper_*`.
Loaded with the original `report_completed/claim_c_materials/scripts/common.py` (`load_runs`, `spearman`).
Nothing was retrained or modified.

**Method (unchanged):** first differences over the 10-episode periodic evaluations,
ρ_k = Spearman(Δbias_t, Δscore_{t+k}), computed within each run and then summarised across runs.

## Reproduction
| Lag | Published | Reproduced | Max per-run difference vs original column |
|---|---|---|---|
| 0 | −0.85 | −0.846 | 0 (`r_bias_lag0`) |
| 1 | +0.37 | +0.366 | 0 (`r_bias_lag1`) |
| 2 | +0.02 | +0.021 | 0 (`r_bias_nonoverlap`) |

## Lags 0–10 (all 60 runs)
| Lag | Mean | Median | SD | 95% CI of mean | Negative | Aligned obs./run |
|---|---|---|---|---|---|---|
| 0 | −0.846 | −0.848 | 0.058 | [−0.861, −0.832] | 60 (100%) | 98 |
| 1 | +0.366 | +0.367 | 0.095 | [+0.342, +0.390] | 0 (0%) | 97 |
| 2 | +0.021 | −0.004 | 0.127 | [−0.011, +0.053] | 31 (52%) | 96 |
| 3 | +0.001 | +0.018 | 0.110 | [−0.027, +0.029] | 28 (47%) | 95 |
| 4 | +0.010 | +0.009 | 0.111 | [−0.018, +0.038] | 26 (43%) | 94 |
| 5 | −0.026 | −0.014 | 0.132 | [−0.059, +0.008] | 34 (57%) | 93 |
| 6 | +0.030 | +0.030 | 0.140 | [−0.005, +0.065] | 23 (38%) | 92 |
| 7 | −0.019 | +0.022 | 0.131 | [−0.053, +0.014] | 27 (45%) | 91 |
| 8 | −0.001 | −0.019 | 0.135 | [−0.035, +0.034] | 33 (55%) | 90 |
| 9 | −0.004 | −0.004 | 0.116 | [−0.033, +0.025] | 30 (50%) | 89 |
| 10 | +0.009 | +0.007 | 0.129 | [−0.024, +0.042] | 29 (48%) | 88 |

## Interpretation
- The lag-0 / lag-1 pattern is identical in every game × algorithm cell: lag 0 has 6/6 runs negative everywhere, and lag 1 has 0/6 runs negative everywhere.
  It is consistent with an evaluation-noise artefact: Δbias_t and Δscore_{t+1} share the evaluation at t.
- From lag 2 (the first non-overlapping lag) to lag 10, the means are within ±0.03 of zero and every 95% CI contains 0.
  Roughly half the runs are negative at each lag, and no game or algorithm deviates by more than about 0.08.
- DQN and Double DQN are indistinguishable at every lag.
- **Conclusion:** there is no evidence that bias changes predict later score changes for up to 10 evaluation intervals.

## Files
- `extended_lags.py`: the script. It exits before the extension if the lag 0–2 reproduction fails.
- `reproduction_check.csv`
- `per_run_correlations.csv`: 60 runs × 11 lags.
- `summary_by_lag.csv`
- `summary_by_lag_game_algorithm.csv`
- `summary_by_lag_marginals.csv`: by algorithm and by game.
- `correlation_vs_lag.png` / `.pdf`: the mean ± 95% CI for each algorithm, the pooled mean, the per-run points and the zero line.

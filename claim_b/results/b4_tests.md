# B4 (3.4): Double DQN's estimates are more stable during training

Periodic evaluations during training (every 50k steps, 10 episodes, epsilon 0.05), from the step at which the smoothed mean return of both algorithms exceeds 0.5 ('Start'). n = 6 seeds per game, paired by seed; one-sided t-tests over seeds (df = 5), Holm over the 5 main games for each criterion. Section 1 decides B4; sections 2 and 3 are context.

## 1. More stable (decides B4)

Within run: per seed, SD of the bias % around a fitted linear trend after 2.5M steps (fluctuation, a steady trend is not counted); paired test of H1: SD(Double) < SD(DQN). Across seeds (descriptive): SD over the 6 seeds of the mean bias % in the last 1M steps.

| Game | Fluctuation DQN | Fluctuation Double | t | p (one-sided) | p (Holm) | Seeds Double steadier | SD across seeds DQN | SD across seeds Double |
|---|---|---|---|---|---|---|---|---|
| Asterix | 27.9 | 25.9 | -0.82 | 0.2247 | 1.0000 | 4/6 | 6.9 | 5.5 |
| Breakout | 20.0 | 18.8 | -0.79 | 0.2316 | 1.0000 | 4/6 | 10.9 | 5.6 |
| Freeway | 5.3 | 5.7 | 1.57 | 0.9118 | 1.0000 | 2/6 | 4.8 | 8.0 |
| Seaquest | 25.2 | 22.3 | -0.76 | 0.2401 | 1.0000 | 3/6 | 13.0 | 3.1 |
| Space Invaders | 13.4 | 12.5 | -0.69 | 0.2614 | 1.0000 | 5/6 | 2.1 | 5.2 |
| Asterix, target update 12k (supplementary) | 23.4 | 24.9 | 0.98 | 0.8132 | - | 2/6 | 9.6 | 5.7 |

Pooled sign test, 5 games: Double DQN steadier in 18/30 pairs, one-sided p = 0.18. B4 NOT supported (decision rule). Per game, Holm p < 0.05 on 0/5 games.

## 2. How the bias develops over training (descriptive context)

Mean Spearman correlation between training step and bias % (per seed, then averaged); test for DQN of H1: mean correlation > 0. Onset = first step after which the smoothed mean bias % stays above 0.

| Game | Correlation DQN | Correlation Double | t (DQN) | p (one-sided) | p (Holm) | Onset DQN | Onset Double |
|---|---|---|---|---|---|---|---|
| Asterix | +0.62 | +0.41 | 25.11 | <0.0001 | <0.0001 | 2.35M | 2.60M |
| Breakout | +0.28 | +0.57 | 7.94 | 0.0003 | 0.0008 | 0.25M | 0.45M |
| Freeway | +0.37 | +0.49 | 4.25 | 0.0041 | 0.0081 | 1.20M | 1.65M |
| Seaquest | +0.10 | +0.26 | 0.85 | 0.2164 | 0.2164 | 3.10M | 3.95M |
| Space Invaders | +0.60 | +0.65 | 21.92 | <0.0001 | <0.0001 | 0.25M | 1.80M |
| Asterix, target update 12k (supplementary) | +0.58 | +0.40 | 10.34 | <0.0001 | - | 3.60M | 4.55M |

## 3. Lower throughout training (supporting evidence for B2 / 3.2, not part of the B4 verdict)

Gap = per seed, the average over evaluation points of bias(Double) - bias(DQN), in units of discounted return; H1: mean gap < 0. 'Points lower' = share of evaluation points at which Double DQN's seed-mean bias is below DQN's.

| Game | Start | Points | Mean gap (95% CI) | t | p (one-sided) | p (Holm) | Seeds gap < 0 | Points lower |
|---|---|---|---|---|---|---|---|---|
| Asterix | 1.70M | 66 | -1.25 [-1.43, -1.07] | -17.48 | <0.0001 | <0.0001 | 6/6 | 91% |
| Breakout | 0.05M | 99 | -1.42 [-1.86, -0.97] | -8.20 | 0.0002 | 0.0007 | 6/6 | 97% |
| Freeway | 0.55M | 89 | -0.08 [-0.13, -0.03] | -4.41 | 0.0035 | 0.0035 | 6/6 | 89% |
| Seaquest | 3.10M | 38 | -0.61 [-0.88, -0.33] | -5.75 | 0.0011 | 0.0022 | 6/6 | 100% |
| Space Invaders | 0.05M | 99 | -2.11 [-2.41, -1.80] | -17.67 | <0.0001 | <0.0001 | 6/6 | 98% |
| Asterix, target update 12k (supplementary) | 2.05M | 59 | -0.57 [-0.83, -0.31] | -5.61 | 0.0012 | - | 6/6 | 80% |

Lower throughout training: Holm p < 0.05 on 5/5 games.

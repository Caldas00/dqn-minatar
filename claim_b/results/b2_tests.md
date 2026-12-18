# B2 (3.2): Double DQN's estimates are more accurate than DQN's

Paired design: per seed, d = bias(Double DQN) - bias(DQN) (same seed = same initial network); d < 0 means Double DQN is lower. Primary test: pooled one-sided sign test over the 30 pairs of the 5 main games. Per game: one-sided paired t-test of H0: mean d >= 0 vs H1: mean d < 0 (df = 5), Holm over the 5 games, 95% CI for the mean difference; one-sided Wilcoxon signed-rank test as a check without normality. Bias in units of discounted return. Bias % for comparison across different games.

## M2: last 1M steps, epsilon 0.05, primary

| Game | Bias DQN | Bias Double | Bias % DQN | Bias % Double | Mean diff. (95% CI) | t (df 5) | p (one-sided) | p (Holm) | Wilcoxon p | Double lower |
|---|---|---|---|---|---|---|---|---|---|---|
| Asterix | 2.69 | 0.91 | +70% | +27% | -1.78 [-2.16, -1.40] | -12.01 | <0.0001 | 0.0002 | 0.0156 | 6/6 |
| Breakout | 5.58 | 4.74 | +92% | +82% | -0.84 [-1.83, +0.16] | -2.17 | 0.0411 | 0.0822 | 0.0781 | 5/6 |
| Freeway | 0.29 | 0.24 | +13% | +11% | -0.05 [-0.13, +0.04] | -1.32 | 0.1213 | 0.1213 | 0.1094 | 4/6 |
| Seaquest | 1.15 | 0.29 | +32% | +9% | -0.85 [-1.28, -0.43] | -5.19 | 0.0017 | 0.0052 | 0.0156 | 6/6 |
| Space Invaders | 6.21 | 3.78 | +54% | +34% | -2.43 [-3.03, -1.83] | -10.44 | <0.0001 | 0.0003 | 0.0156 | 6/6 |
| Asterix, target update 12k (supplementary) | 1.28 | 0.06 | +36% | +2% | -1.22 [-1.68, -0.76] | -6.84 | 0.0005 | - | 0.0156 | 6/6 |

Pooled sign test, 5 games: Double DQN lower in 27/30 pairs, one-sided p = 4.2e-06. B2 supported (primary test). Per game, Holm p < 0.05 on 3/5 games.

## M3: final network, greedy (epsilon 0)

| Game | Bias DQN | Bias Double | Bias % DQN | Bias % Double | Mean diff. (95% CI) | t (df 5) | p (one-sided) | p (Holm) | Wilcoxon p | Double lower |
|---|---|---|---|---|---|---|---|---|---|---|
| Asterix | 2.36 | 0.40 | +60% | +11% | -1.96 [-3.47, -0.46] | -3.36 | 0.0101 | 0.0505 | 0.0156 | 6/6 |
| Breakout | 4.05 | 3.32 | +61% | +50% | -0.72 [-1.35, -0.10] | -2.97 | 0.0156 | 0.0623 | 0.0312 | 5/6 |
| Freeway | 0.23 | 0.16 | +10% | +7% | -0.07 [-0.19, +0.05] | -1.45 | 0.1029 | 0.2058 | 0.1094 | 5/6 |
| Seaquest | 1.36 | 0.56 | +28% | +14% | -0.80 [-1.88, +0.28] | -1.90 | 0.0582 | 0.1745 | 0.0781 | 5/6 |
| Space Invaders | 4.80 | 3.61 | +39% | +34% | -1.20 [-3.80, +1.41] | -1.18 | 0.1456 | 0.2058 | 0.2812 | 3/6 |
| Asterix, target update 12k (supplementary) | 1.27 | -0.04 | +33% | +2% | -1.30 [-2.83, +0.22] | -2.20 | 0.0396 | - | 0.0781 | 4/6 |

Pooled sign test, 5 games: Double DQN lower in 24/30 pairs, one-sided p = 0.00072. B2 supported (primary test). Per game, Holm p < 0.05 on 0/5 games.

## M1: final network, epsilon 0.05

| Game | Bias DQN | Bias Double | Bias % DQN | Bias % Double | Mean diff. (95% CI) | t (df 5) | p (one-sided) | p (Holm) | Wilcoxon p | Double lower |
|---|---|---|---|---|---|---|---|---|---|---|
| Asterix | 2.74 | 0.76 | +76% | +23% | -1.98 [-3.43, -0.53] | -3.52 | 0.0085 | 0.0423 | 0.0156 | 6/6 |
| Breakout | 4.95 | 4.55 | +79% | +78% | -0.40 [-1.31, +0.51] | -1.14 | 0.1526 | 0.1698 | 0.1562 | 5/6 |
| Freeway | 0.33 | 0.26 | +16% | +12% | -0.07 [-0.17, +0.03] | -1.92 | 0.0566 | 0.1698 | 0.0469 | 5/6 |
| Seaquest | 1.69 | 0.83 | +35% | +22% | -0.86 [-1.82, +0.09] | -2.32 | 0.0341 | 0.1364 | 0.0781 | 4/6 |
| Space Invaders | 6.22 | 4.51 | +56% | +46% | -1.72 [-4.22, +0.79] | -1.76 | 0.0696 | 0.1698 | 0.2188 | 3/6 |
| Asterix, target update 12k (supplementary) | 1.73 | 0.20 | +49% | +7% | -1.52 [-2.84, -0.20] | -2.97 | 0.0156 | - | 0.0156 | 6/6 |

Pooled sign test, 5 games: Double DQN lower in 23/30 pairs, one-sided p = 0.0026. B2 supported (primary test). Per game, Holm p < 0.05 on 1/5 games.

# B1: DQN overestimates on every game

One-sided one-sample t-test per game, H0: mean bias <= 0 vs H1: mean bias > 0, n = 6 seeds (df = 5). Bias in units of discounted return; bias % for reading only. Lower bound = one-sided 95% confidence bound for the mean bias. Holm over the 5 main games.

## M3: final network, greedy (epsilon 0), primary

| Game | Mean bias | Bias % | 95% lower bound | t (df 5) | p (one-sided) | p (Holm) | Wilcoxon p | Seeds > 0 |
|---|---|---|---|---|---|---|---|---|
| Asterix | 2.36 | +60% | 1.53 | 5.74 | 0.0011 | 0.0023 | 0.0156 | 6/6 |
| Breakout | 4.05 | +61% | 3.71 | 24.47 | <0.0001 | <0.0001 | 0.0156 | 6/6 |
| Freeway | 0.23 | +10% | 0.16 | 6.87 | 0.0005 | 0.0015 | 0.0156 | 6/6 |
| Seaquest | 1.36 | +28% | 0.77 | 4.64 | 0.0028 | 0.0028 | 0.0156 | 6/6 |
| Space Invaders | 4.80 | +39% | 3.88 | 10.48 | <0.0001 | 0.0003 | 0.0156 | 6/6 |
| Asterix, target update 12k (supplementary) | 1.27 | +33% | 0.50 | 3.33 | 0.0104 | - | 0.0156 | 6/6 |

Pooled sign test, 5 games: 30/30 runs overestimate, one-sided p = 9.3e-10. B1 supported: Holm p < 0.05 on 5/5 games.

## M2: last 1M steps, epsilon 0.05

| Game | Mean bias | Bias % | 95% lower bound | t (df 5) | p (one-sided) | p (Holm) | Wilcoxon p | Seeds > 0 |
|---|---|---|---|---|---|---|---|---|
| Asterix | 2.69 | +70% | 2.45 | 22.94 | <0.0001 | <0.0001 | 0.0156 | 6/6 |
| Breakout | 5.58 | +92% | 5.01 | 19.83 | <0.0001 | <0.0001 | 0.0156 | 6/6 |
| Freeway | 0.29 | +13% | 0.21 | 7.08 | 0.0004 | 0.0009 | 0.0156 | 6/6 |
| Seaquest | 1.15 | +32% | 0.75 | 5.84 | 0.0010 | 0.0010 | 0.0156 | 6/6 |
| Space Invaders | 6.21 | +54% | 6.03 | 67.28 | <0.0001 | <0.0001 | 0.0156 | 6/6 |
| Asterix, target update 12k (supplementary) | 1.28 | +36% | 1.04 | 10.53 | <0.0001 | - | 0.0156 | 6/6 |

Pooled sign test, 5 games: 30/30 runs overestimate, one-sided p = 9.3e-10. B1 supported: Holm p < 0.05 on 5/5 games.

## M1: final network, epsilon 0.05

| Game | Mean bias | Bias % | 95% lower bound | t (df 5) | p (one-sided) | p (Holm) | Wilcoxon p | Seeds > 0 |
|---|---|---|---|---|---|---|---|---|
| Asterix | 2.74 | +76% | 1.95 | 6.97 | 0.0005 | 0.0009 | 0.0156 | 6/6 |
| Breakout | 4.95 | +79% | 4.68 | 36.61 | <0.0001 | <0.0001 | 0.0156 | 6/6 |
| Freeway | 0.33 | +16% | 0.25 | 7.81 | 0.0003 | 0.0008 | 0.0156 | 6/6 |
| Seaquest | 1.69 | +35% | 1.12 | 5.97 | 0.0009 | 0.0009 | 0.0156 | 6/6 |
| Space Invaders | 6.22 | +56% | 5.36 | 14.52 | <0.0001 | <0.0001 | 0.0156 | 6/6 |
| Asterix, target update 12k (supplementary) | 1.73 | +49% | 1.00 | 4.80 | 0.0024 | - | 0.0156 | 6/6 |

Pooled sign test, 5 games: 30/30 runs overestimate, one-sided p = 9.3e-10. B1 supported: Holm p < 0.05 on 5/5 games.

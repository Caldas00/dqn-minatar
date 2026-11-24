# Claim B: DQN overestimates, Double DQN reduces the overestimation

6 seeds per algorithm, 5M steps. Mean ± standard error over seeds. Bias = mean max Q − discounted true return of the same states (positive = overestimation); bias % = bias / true return. Paired tests use Double DQN minus DQN for the same seed.

### B1. Final network, epsilon 0.05

100 fresh episodes with the paper's evaluation policy (5% random actions).

| Set | Bias % DQN | Bias % Double | Double lower (seeds) | p (paired t) | DQN bias > 0 |
|---|---|---|---|---|---|
| Asterix | +76 ± 19 | +23 ± 9 | 6/6 | 0.017 | 6/6 |
| Breakout | +79 ± 3 | +78 ± 5 | 5/6 | 0.305 | 6/6 |
| Freeway | +16 ± 2 | +12 ± 2 | 5/6 | 0.113 | 6/6 |
| Seaquest | +35 ± 5 | +22 ± 8 | 4/6 | 0.068 | 6/6 |
| Space Invaders | +56 ± 7 | +46 ± 10 | 3/6 | 0.139 | 6/6 |
| Asterix, tuned (target update 12k) | +49 ± 13 | +7 ± 6 | 6/6 | 0.031 | 6/6 |

5 games pooled: Double DQN has the lower bias in **23/30** seed pairs, sign test p = 0.0052.

### B2. Last 1M steps, epsilon 0.05

Average of the ~20 periodic evaluations between 4M and 5M steps: less noise than a single point.

| Set | Bias % DQN | Bias % Double | Double lower (seeds) | p (paired t) | DQN bias > 0 |
|---|---|---|---|---|---|
| Asterix | +70 ± 5 | +27 ± 3 | 6/6 | <0.001 | 6/6 |
| Breakout | +92 ± 6 | +82 ± 4 | 5/6 | 0.082 | 6/6 |
| Freeway | +13 ± 2 | +11 ± 4 | 4/6 | 0.243 | 6/6 |
| Seaquest | +32 ± 5 | +9 ± 1 | 6/6 | 0.003 | 6/6 |
| Space Invaders | +54 ± 1 | +34 ± 3 | 6/6 | <0.001 | 6/6 |
| Asterix, tuned (target update 12k) | +36 ± 5 | +2 ± 2 | 6/6 | 0.001 | 6/6 |

5 games pooled: Double DQN has the lower bias in **27/30** seed pairs, sign test p = 8.4e-06.

### B3. Final network, greedy (epsilon 0)

The same 100 fresh episodes as B1 with epsilon 0, so max Q and the return refer to the same greedy policy and the bias is not inflated by exploration.

| Set | Bias % DQN | Bias % Double | Double lower (seeds) | p (paired t) | DQN bias > 0 |
|---|---|---|---|---|---|
| Asterix | +60 ± 18 | +11 ± 6 | 6/6 | 0.020 | 6/6 |
| Breakout | +61 ± 3 | +50 ± 2 | 5/6 | 0.031 | 6/6 |
| Freeway | +10 ± 2 | +7 ± 2 | 5/6 | 0.206 | 6/6 |
| Seaquest | +28 ± 7 | +14 ± 8 | 5/6 | 0.116 | 6/6 |
| Space Invaders | +39 ± 6 | +34 ± 9 | 3/6 | 0.291 | 6/6 |
| Asterix, tuned (target update 12k) | +33 ± 13 | +2 ± 7 | 4/6 | 0.079 | 6/6 |

5 games pooled: Double DQN has the lower bias in **24/30** seed pairs, sign test p = 0.0014.

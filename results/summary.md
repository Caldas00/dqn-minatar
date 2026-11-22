# DQN vs Double DQN on MinAtar: results

Final network (5M steps), 100 evaluation episodes per run, epsilon 0.05. Mean ± standard error over seeds.
Bias = mean max Q − discounted true return (positive = overestimation). Differences are Double DQN minus DQN for the same seed.

| Set | Seeds | Score DQN | Score Double | Bias % DQN | Bias % Double | Δ score (p, paired t) | Double higher score | Δ bias (p, paired t) | Double lower bias | Spearman(bias %, score) |
|---|---|---|---|---|---|---|---|---|---|---|
| Asterix | 6 | 23.3 ± 3.8 | 18.6 ± 2.0 | +76 ± 19 | +23 ± 9 | -4.6 (0.43) | 2/6 | -1.98 (0.017) | 6/6 | -0.29 |
| Breakout | 6 | 18.5 ± 1.0 | 13.9 ± 1.3 | +79 ± 3 | +78 ± 5 | -4.6 (0.07) | 2/6 | -0.40 (0.305) | 5/6 | -0.55 |
| Freeway | 6 | 55.2 ± 0.7 | 54.6 ± 2.3 | +16 ± 2 | +12 ± 2 | -0.6 (0.77) | 5/6 | -0.07 (0.113) | 5/6 | -0.15 |
| Seaquest | 6 | 22.2 ± 3.8 | 18.9 ± 3.9 | +35 ± 5 | +22 ± 8 | -3.3 (0.31) | 2/6 | -0.86 (0.068) | 4/6 | +0.15 |
| Space Invaders | 6 | 62.0 ± 7.3 | 52.3 ± 10.2 | +56 ± 7 | +46 ± 10 | -9.8 (0.56) | 2/6 | -1.72 (0.139) | 3/6 | -0.77 |
| Asterix, tuned (target update 12k) | 6 | 20.6 ± 2.8 | 16.6 ± 2.1 | +49 ± 13 | +7 ± 6 | -4.0 (0.37) | 2/6 | -1.52 (0.031) | 6/6 | -0.36 |

## Pooled over the 5 games (30 seed pairs, default settings)

- Claim B (Double DQN overestimates less): Double has lower bias in 23/30 pairs, sign test p = 0.0052.
- Claim C (Double DQN scores higher): Double has the higher score in 13/30 pairs, sign test p = 0.58.

Spearman is computed over all runs of a set (both algorithms); negative means runs with more overestimation tend to score lower.

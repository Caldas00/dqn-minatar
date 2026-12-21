# B3 (3.3): How much of DQN's overestimation does Double DQN remove?

Fraction removed f = 1 - (mean bias(Double DQN) / mean bias(DQN)) over n = 6 paired seeds.We report the estimate, a two-sided 95% confidence interval and a one-sided 95% lower bound ('removes at least'), both by Fieller's method.Bias in units of discounted return; bias % = bias / true return.

## M3: final network, greedy (epsilon 0), primary

| Game | Bias DQN (%) | Bias Double (%) | Fraction removed | 95% CI | Removes at least (95%) |
|---|---|---|---|---|---|
| Asterix | 2.36 (+60%) | +0.40 (+11%) | 83% | [33%, 107%] | 49% |
| Breakout | 4.05 (+61%) | +3.32 (+50%) | 18% | [3%, 31%] | 6% |
| Freeway | 0.23 (+10%) | +0.16 (+7%) | 29% | [-29%, 74%] | -13% |
| Seaquest | 1.36 (+28%) | +0.56 (+14%) | 59% | [-38%, 110%] | -6% |
| Space Invaders | 4.80 (+39%) | +3.61 (+34%) | 25% | [-37%, 68%] | -21% |
| Asterix, target update 12k (supplementary) | 1.27 (+33%) | -0.04 (+2%) | 103% | [-67%, 144%] | 20% |

## M2: last 1M steps, epsilon 0.05

| Game | Bias DQN (%) | Bias Double (%) | Fraction removed | 95% CI | Removes at least (95%) |
|---|---|---|---|---|---|
| Asterix | 2.69 (+70%) | +0.91 (+27%) | 66% | [56%, 75%] | 59% |
| Breakout | 5.58 (+92%) | +4.74 (+82%) | 15% | [-3%, 29%] | 1% |
| Freeway | 0.29 (+13%) | +0.24 (+11%) | 16% | [-13%, 62%] | -7% |
| Seaquest | 1.15 (+32%) | +0.29 (+9%) | 74% | [66%, 79%] | 68% |
| Space Invaders | 6.21 (+54%) | +3.78 (+34%) | 39% | [30%, 49%] | 32% |
| Asterix, target update 12k (supplementary) | 1.28 (+36%) | +0.06 (+2%) | 95% | [75%, 110%] | 80% |

## M1: final network, epsilon 0.05

| Game | Bias DQN (%) | Bias Double (%) | Fraction removed | 95% CI | Removes at least (95%) |
|---|---|---|---|---|---|
| Asterix | 2.74 (+76%) | +0.76 (+23%) | 72% | [29%, 98%] | 41% |
| Breakout | 4.95 (+79%) | +4.55 (+78%) | 8% | [-11%, 25%] | -7% |
| Freeway | 0.33 (+16%) | +0.26 (+12%) | 22% | [-9%, 52%] | -1% |
| Seaquest | 1.69 (+35%) | +0.83 (+22%) | 51% | [-8%, 91%] | 9% |
| Space Invaders | 6.22 (+56%) | +4.51 (+46%) | 28% | [-15%, 60%] | -5% |
| Asterix, target update 12k (supplementary) | 1.73 (+49%) | +0.20 (+7%) | 88% | [24%, 113%] | 47% |

# Double DQN on MinAtar and Atari · Claim 4

**The clearest replicated result is lower measured overestimation. The experiments do not establish either proposed explanation for the inconsistent score and stability gains.** All differences below are Double DQN minus DQN. Signed bias means average maximum predicted Q minus realized discounted policy return, γ = 0.99. Lower positive bias means less optimism against this reference.

## Findings for the report

| Comparison | Result | Interpretation |
|---|---|---|
| Original MinAtar, 5M, 6 pairs per game | At ε = 0.05 over 100 fresh episodes, mean score differences were −4.633 Asterix, −4.640 Breakout, −0.645 Freeway, −3.340 Seaquest and −9.752 Space Invaders. All five paired 95% intervals include zero. | Mean signed bias fell on every game and in 23/30 pairs. Late temporal score SD fell on three games. No consistent performance or stability improvement. |
| MinAtar Asterix probe, 5M, 6 pairs | Bias 2.7103 → 0.6601. Greedy disagreement 253/384. Mean forced-action effect −0.00470 [−0.02404, 0.01464], mean absolute effect 0.09246. | Gains and losses offset. A small net effect coexists with frequent disagreement. |
| Full Atari Asterix probe, 5M, 1 pair | Life bias 3.5776 → 1.5010. Disagreement 48/64. Life effect −0.07824 [−0.23420, 0.09036], game effect −0.00650 [−0.13737, 0.13768]. | Larger unsigned effects, yet little net game advantage. State uncertainty only. |
| MinAtar Asterix extension, 3 pairs | Score differences at 5, 10, 15, 20 and 25M were −3.250, −3.097, −2.935, −3.290 and −2.573 over matched preceding 1M windows. | Every pair favored DQN on score in every window. Change from 5M to 25M was +0.677 [−9.358, 10.712]. |
| New Full Atari Asterix, 1 resumed pair | At 5, 10 and 15M, final ε = 0.05 score differences were +164.5, +1,109.0 and −422.0 while life bias differences were −2.570, −3.335 and −3.700. | The gap in optimism widened without a sustained increase in score advantage. The 11–15M average still favored Double DQN by 721.3. |

**H1 has limited descriptive support.** The Asterix probes change only the first greedy action and average over both continuations. Smaller measured MinAtar action effects are compatible with weaker consequences. The environments differ in reward, dynamics, actions and evaluation design. Representation complexity was never isolated.

**H2 is unsupported as a general duration explanation over these horizons.** Bias can rise as scores fall. MinAtar’s late score variability decreased more under Double DQN, but its mean score remained lower. Neither experiment traces bootstrapped errors from one update to the next.

Intervals are marginal 95% paired t intervals over MinAtar training pairs or source-stratified bootstrap intervals over Atari probe states. The Atari training sample is one pair. Historical 25M Atari terminal transcriptions lack raw logs and are treated separately. All synthetic and reconstructed estimates, including misleadingly named REAL files, are excluded.

## Reading guide

[Inventory and audit trail](01_data_inventory_and_provenance.md) · [H1 action effects](02_H1_methodology_and_results.md) · [H2 duration and baseline tables](03_H2_methodology_and_results.md) · [Scientific limits](04_scientific_conclusions_and_limitations.md) · [Report placement](05_report_integration_recommendations.md)

Primary inputs are `dqn-minatarFork/MODELS/runs_paper_*`, `dqn-minatarFork/action_probe_results/production`, `claim4_backups/recovered_20261217/claim4_atari_h1`, `claim4_backups/minatar_final_25m/claim4_extended_20261216/production_renku` and `claim4_extended_20261216/production_windows`. Displayed results are rounded. CSVs preserve computed precision.

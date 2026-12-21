# Recommended report integration

## Main text

Lead with the five-game result. Use one compact table of final score and signed bias differences with paired intervals from [the baseline results](03_H2_methodology_and_results.md). Identify 5M agent steps, six matched pairs per game, 100 fresh episodes, ε = 0.05 and γ = 0.99. Keep the original baseline separate from the three-pair extension. Define differences as Double DQN minus DQN throughout.

### Suggested findings paragraph

> Double DQN reduced mean signed overestimation in all five MinAtar games. Mean final scores were lower in all five, although each paired 95% score interval included zero. On Asterix, the networks chose different greedy actions on 253 of 384 sampled MinAtar states. Holding the continuation policy fixed and averaging over both continuations, substituting the Double DQN action changed discounted return by −0.00470 [−0.02404, 0.01464]. Positive and negative effects offset each other. The single Full Atari pair also showed little net whole-game benefit, with a difference of −0.00650 [−0.13737, 0.13768] over 64 states. These comparisons leave the role of representation complexity unresolved.

> In three extended MinAtar Asterix pairs, the mean score difference moved from −3.250 to −2.573 between the windows preceding 5M and 25M steps. The paired change was +0.677 [−9.358, 10.712]. In a separate Full Atari pair, held-out score differences were +164.5, +1,109.0 and −422.0 after 5M, 10M and 15M decisions. Signed life-return bias separated further while the score advantage reversed. We found no systematic increase in performance advantage with training duration. The measurements do not directly track error propagation through bootstrap updates.

Add that MinAtar intervals use training pairs and Atari probe intervals resample states within source policy. State that the 11–15M Atari periodic mean favored Double DQN by 721.3. This qualifies the negative endpoint. Temporal score SD fell on three of five baseline games and the final extended MinAtar window, with no consistent Atari direction.

### Figure choice

Use [duration.pdf](figures/duration.pdf) in the main report at full text width. Suggested caption follows.

> Asterix differences between Double DQN and DQN. Negative bias differences indicate less signed optimism and negative SD differences indicate less temporal score variation. MinAtar lines show three individual seed pairs and their mean over 20 ten-episode evaluations immediately preceding each milestone. Atari uses one resumed pair, final ε = 0.05 evaluations and five-checkpoint periodic score SD. Bars quantify 95% uncertainty across 100 paired evaluation episodes conditional on the trained networks. Axes differ across environments.

Include [actions.pdf](figures/actions.pdf) alongside H1 if space permits. Otherwise place it first in the appendix. Explain that the two Atari panels show different stopping rules for identical states. The plot ranks states by effect, so it conveys opposing signs without implying a time trend.

## Appendix

1. Include [probe design and cancellation checks](02_H1_methodology_and_results.md), especially continuation and source splits, the 16-future split check, cap counts and the distinction between whole-game and life returns.
2. Include [seed-level scores and bias](tables/minatar_runs.csv), [paired changes](tables/change_from_5M.csv), [temporal SD](tables/minatar_summary.csv), [periodic and greedy Atari results](tables/atari_evaluations.csv) and the uncertainty assumptions. Distinguish single milestones from equal-length windows, and last checkpoints from selected best checkpoints.
3. Preserve [provenance](01_data_inventory_and_provenance.md), including the Breakout terminal-row exception, MinAtar restart, duplicate archives and exclusions. If historical context is necessary, label the [25M transcription](tables/historical_transcriptions_only.csv) as unverified secondary material. Original logs were lost. Keep it outside the 15M plot, pooled estimates and abstract.
4. State that the probes compare learned actions under fixed continuation and the duration series observes calibration and behavior. Avoid claims that simplicity protects policies, that training causes errors to propagate, that either algorithm is equivalent, or that one game represents the Atari suite.

The numerical sources are `MODELS/runs_paper_*` and `action_probe_results/production` in the fork, the recovered `claim4_atari_h1` production and probe logs, and the completed `production_renku` and `production_windows` runs identified in the inventory. These recommendations leave the existing report unchanged.

# Scientific conclusions and limitations

## What the data establish

The original five-game experiment provides the broadest evidence. At 5M steps, six matched seeds per game and 100 fresh ε = 0.05 episodes per network, Double DQN reduced mean signed bias in all five games. It reduced bias in 23/30 individual pairs and in 24/30 greedy checks. All five mean final score differences were negative and their paired 95% intervals included zero. The direction of temporal variability differed by game. These results describe the sampled tasks. The same seed labels recur across games, and raw score units differ.

Signed bias is the average maximum Q prediction minus the corresponding discounted Monte Carlo return at γ = 0.99. It depends on evaluation actions, state selection, reward processing and horizon. Comparing maximum Q with an exploratory policy’s realized return can itself produce optimism. Lower signed bias can also reflect underestimation. In the matched Asterix probe the absolute own-policy discrepancy decreases too, from 2.76258 to 1.06742 on MinAtar and 3.65589 to 2.10953 on Atari life returns. This strengthens the calibration interpretation within those samples.

## H1 · Consequences versus cause

**Supporting observations.** For 384 MinAtar snapshots from six pairs, changing the first action at 5M produced a mean absolute discounted effect of 0.09246 [0.05305, 0.13187]. The analogous 64-state Atari sample yielded 0.32766 [0.19715, 0.47467] through life loss and 0.27665 [0.16702, 0.40391] across lives. A common upward shift in action values can increase optimism without changing rankings. That mathematical possibility does not show that the observed errors have this form.

**Counterevidence.** MinAtar actions differed 65.89% of the time. Positive and negative estimated effects contributed +0.04388 and −0.04858 per sampled state. Even the Atari whole-game net effect was only −0.00650. Fixing the continuation to DQN versus Double DQN changes the MinAtar estimate from +0.02139 to −0.03079. Choices and later behavior interact. The smaller MinAtar net effect cannot be equated with uniformly inconsequential mistakes.

**Identification limits.** A forced first action has an interpretable local effect within the saved simulator states. A disagreement cannot tell us which network made an estimation error. Training changes many downstream decisions and the distribution of visited states. Object planes versus stacked pixels also changes the environment, action set, dynamics, reward scale, action repetition and network. Sixteen stochastic futures on MinAtar average away variation that a single deterministic Atari branch cannot sample. Finite futures inflate absolute effect estimates, and capped trajectories omit potential tail reward. The samples provide no controlled estimate of representation complexity.

**Verdict.** Small average local consequences are supported on MinAtar Asterix. A stronger claim that simple representations cause them remains unresolved. The data cannot establish practical equivalence without a justified margin.

## H2 · Duration versus propagation

**Supporting observations.** Over 5–25M MinAtar Asterix steps, mean DQN bias rose by about 0.605 in comparable ten-episode evaluation windows. In the new Atari experiment, DQN’s held-out life bias rose from 4.079 to 7.569 through 15M. At 10M Double DQN led by 1,109.0 raw points [531.5, 1,686.5] for the fixed networks. At 25M MinAtar temporal score SD was 6.781 versus 4.176. Some longer horizons therefore coincide with larger optimism or lower variability under Double DQN.

**Counterevidence.** MinAtar’s 5M-to-25M change in the paired bias difference was −0.060 [−1.621, 1.500]. Its 25M held-out score difference was −4.127 [−6.396, −1.857] across three pairs. The small-sample t interval is model-dependent. The new Atari final score difference at 15M was −422.0 [−906.5, 62.5] despite a larger bias separation. Periodic temporal SD differences at 5M, 10M and 15M were +169.838, −149.366 and +162.078. The historical 25M records have insufficient provenance to resolve the reversal.

**Identification limits.** Temporal SD is the sample SD of 20 preceding MinAtar or five periodic Atari checkpoint scores. It captures trend, evaluation noise and level effects. Atari score intervals reflect 100 matched evaluation episodes, with no estimate of between-training variation. MinAtar intervals use paired training seeds. Checkpoints reuse learned weights and evaluation streams. Neither additional checkpoints nor repeated episodes create new training seeds. Agent steps also translate to different emulator exposure and target-copy counts. Longer training alters replay composition, behavior, value scale and optimization simultaneously.

The identity Δbias = ΔQ − ΔG allows deterioration in realized return to increase measured bias even when predicted values are stable. Aggregate logs lack a reference error for each successor state linked to the bootstrap target and subsequent predecessor updates. There is no intervention separating propagated error from changing policy quality. A time trend alone cannot establish that causal chain.

**Verdict.** The observed duration series contradict a simple monotonic increase in Double DQN’s performance advantage. A delayed effect beyond the measured horizon, task-specific benefits and bootstrap propagation remain possible. No conclusion generalizes to the entire Atari suite.

## Evidence trail

The source records are indexed in [the inventory](01_data_inventory_and_provenance.md). The primary calculations are [probe estimates](tables/probe_summary.csv), [baseline and extended seed contrasts](tables/minatar_pairs.csv), [within-pair changes](tables/change_from_5M.csv) and [fixed-pair Atari comparisons](tables/atari_differences.csv). The methods and denominators are detailed in [H1](02_H1_methodology_and_results.md) and [H2](03_H2_methodology_and_results.md).

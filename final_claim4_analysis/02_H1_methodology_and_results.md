# H1 · Does changing the greedy action improve return?

**Asterix at 5M.** The MinAtar networks chose different actions on 253/384 states. Substituting Double DQN’s action changed expected discounted return by −0.00470 [−0.02404, 0.01464]. On Atari, 48/64 states differed and the whole-game estimate was −0.00650 [−0.13737, 0.13768]. Individual gains and losses were larger on Atari in these samples. Neither experiment isolates representation complexity.

## What was compared

For each matched pair, sample 32 greedy source episodes per network. Reservoir sampling selects one pre-action state uniformly within each episode up to 5,000 decisions. This weights episodes equally and mixes the two state sources equally. Evaluate both networks on the same snapshot. For each greedy continuation c, force either first action, then follow c. Reuse identical branches on agreement. At discount 0.99, sum rewards from the forced action for at most 1,000 decisions with no estimated tail.

Define g(s) as the average across the two continuations of G(s, Double action, c) − G(s, DQN action, c), averaging paired futures first. Its mean includes zero on agreement. Conditional estimates restrict to disagreement within each seed and then average seeds. Signed bias for network j is max Qⱼ(s) minus the mean rollout return under its own first action and continuation. Absolute bias takes the absolute value per state. These are discrepancies against sampled policy returns, subject to truncation and Monte Carlo error. They cannot identify errors relative to optimal Q or the contribution of the maximization operator alone.

| Design | MinAtar Asterix | ALE Asterix-v5 |
|---|---|---|
| Training | Six original paper pairs, seeds 0–5, final weights | One paper pair, seed 0, 5M snapshot |
| Observations and actions | Object planes, six full actions, sticky probability 0.1 | Four 84×84 frames, nine minimal actions, repeat 4, no stickiness |
| Futures per state and branch | 16 matched random seeds, probe root 20261215 | One deterministic continuation, root 20261216 |
| Return | Native reward to episode end or cap | Clipped reward through first life loss or game end, each capped |
| Recorded branches | 20,384 trajectories, 54 cap hits | 224 trajectories, 66 cap hits, 23 unfinished life returns |
| Uncertainty | Paired seed means, Student t with 5 df | Conditional percentile bootstrap, 20,000 draws of 32 states per source with replacement, RNG 20261218 |

Atari life returns align with the training terminal rule. Whole-game returns preserve rewards beyond a life loss. The same 64 states contribute to both. The bootstrap conditions on one trained pair and ignores uncertainty from training. It may also understate uncertainty if snapshots repeat similar situations. Intervals below are marginal 95% intervals. The original bootstrap RNG differs slightly. No equivalence margin was specified.

## Calibration and action effects

<!-- probe -->
| Estimate and 95% interval | MinAtar | ALE life | ALE game |
| --- | ---: | ---: | ---: |
| Signed bias D | 2.71031 [2.00062, 3.41999] | 3.57761 [2.99176, 4.16551] | 3.18488 [2.55900, 3.79682] |
| Signed bias B | 0.66014 [0.12530, 1.19497] | 1.50097 [1.01484, 1.97010] | 0.82213 [0.24201, 1.37998] |
| Δ signed bias | -2.05017 [-3.06387, -1.03648] | -2.07664 [-2.54034, -1.60125] | -2.36275 [-2.76381, -1.94532] |
| Absolute bias D | 2.76258 [2.10462, 3.42053] | 3.65589 [3.09819, 4.22010] | 3.54306 [3.03593, 4.04097] |
| Absolute bias B | 1.06742 [0.78446, 1.35038] | 2.10953 [1.80710, 2.42863] | 2.08406 [1.74865, 2.44064] |
| Disagreement | 0.65885 [0.53380, 0.78391] | 0.75000 [0.64062, 0.85938] | 0.75000 [0.64062, 0.85938] |
| Mean gap | -0.00470 [-0.02404, 0.01464] | -0.07824 [-0.23420, 0.09036] | -0.00650 [-0.13737, 0.13768] |
| Gap on disagreement | -0.00387 [-0.03368, 0.02595] | -0.10432 [-0.31078, 0.12019] | -0.00867 [-0.18398, 0.18291] |
| Absolute gap | 0.09246 [0.05305, 0.13187] | 0.32766 [0.19715, 0.47467] | 0.27665 [0.16702, 0.40391] |
| Gain | 0.04388 [0.01863, 0.06913] | 0.12471 [0.02506, 0.24957] | 0.13507 [0.04403, 0.25297] |
| Loss | -0.04858 [-0.06664, -0.03052] | -0.20295 [-0.30768, -0.11092] | -0.14158 [-0.21913, -0.07343] |
| D continuation | 0.02139 [-0.01567, 0.05846] | -0.07610 [-0.28655, 0.14784] | 0.03318 [-0.13072, 0.23021] |
| B continuation | -0.03079 [-0.05621, -0.00538] | -0.08037 [-0.33145, 0.17138] | -0.04619 [-0.25698, 0.15919] |
| D source | 0.00995 [-0.03944, 0.05934] | -0.07055 [-0.24232, 0.13634] | -0.03743 [-0.22109, 0.17266] |
| B source | -0.01935 [-0.05310, 0.01439] | -0.08592 [-0.33839, 0.18374] | 0.02442 [-0.15086, 0.23128] |
<!-- end probe -->

D and B denote DQN and Double DQN. Disagreement is a fraction. Gain and loss are means of max(g,0) and min(g,0) over **all** states. Their sum is the gap. Absolute gap measures the typical unsigned size after averaging continuations. Source and continuation rows hold the indicated component fixed. See [state records](tables/probe_states.csv), [pair summaries](tables/probe_pairs.csv) and [all intervals](tables/probe_summary.csv).

![Ordered state-level return differences](figures/actions.png)

*Each panel sorts its own sample. The vertical scale is shared for readability, but reward units differ. The two Atari panels reuse states. The curves are empirical quantiles, not learning trajectories.*

| Sample | Positive / zero / negative | ≥ +0.1 / ≤ −0.1 | Minimum / maximum | Positive + negative contributions |
|---|---|---|---|---|
| MinAtar | 97 / 181 / 106 | 39 / 54 | −1.98111 / 1.95029 | 0.04388 − 0.04858 |
| Atari life | 7 / 36 / 21 | 6 / 20 | −2.00149 / 2.26669 | 0.12471 − 0.20295 |
| Atari game | 11 / 35 / 18 | 11 / 15 | −1.24643 / 2.37037 | 0.13507 − 0.14158 |

The 0.1 cutoff illustrates scale in discounted reward units. It carries no established practical or statistical significance. MinAtar’s 24 NOOP/FIRE-only disagreements all had zero measured gap. Excluding those from the disagreement count leaves 229/384 (59.64%). The six pair means were −0.00734, −0.02884, +0.01728, +0.01718, −0.01344 and −0.01306. The archived two-sided sign-flip p is 0.5625.

**How much cancellation is reproducible?** Taking absolute values amplifies rollout noise. As an exploratory check, choose the sign of each MinAtar effect using futures 1–8 and multiply it by the gap on futures 9–16, then swap halves and average (zero sign gives zero). The mean falls from the in-sample absolute 0.09246 to a held-out signed 0.03171 [−0.01752, 0.08094]. This measures out-of-sample directional consistency, with attenuation when signs are uncertain. Cancellation is visible in the estimates, but the true magnitude of opposing effects is uncertain. Atari has no independent replicate split.

**Interpretation.** Normalizing each pair’s net effect by the mean of the two own-policy returns gives −0.126% on MinAtar, −1.694% for Atari life and −0.126% for Atari game. MinAtar’s smaller absolute gap is consistent with weaker local consequences. Frequent disagreement, continuation-dependent signs and a similarly small Atari game mean weaken a MinAtar-specific explanation. Changing a single action cannot estimate the effect of replacing a policy throughout an episode. State distribution, action semantics, reward clipping, stochasticity, architecture, evaluation horizon and training seed all vary alongside representation. H1 has descriptive support for small average consequences and no identified causal mechanism.

## Source trail

Paths start at the workspace root. MinAtar uses `dqn-minatarFork/action_probe_results/production/{manifest.json,s*.json.gz,summary.json}`, its sibling `replay_audit.json` and `dqn-minatarFork/claim_c/action_probe.py`. Atari uses `claim4_backups/recovered_20261217/claim4_atari_h1/action_probe_5m/{manifest.json,states.jsonl,summary.json}` and the parent’s `action_probe_atari.py`. [Analysis code](scripts/analysis.py) rebuilds contrasts from saved branch returns and checks the archived means. No policies were rerun.

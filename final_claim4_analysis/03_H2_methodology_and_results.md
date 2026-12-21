# H2 · Does the Double DQN advantage grow with training?

**No systematic increase was observed.** In the three extended MinAtar Asterix pairs the score difference stayed negative at every pre-milestone window. In the one new Atari pair a positive difference at 10M reversed at 15M. Atari’s signed bias gap widened in the held-out evaluations. This divergence between bias and score is central to the duration test.

## Common definitions and uncertainty

All contrasts are Double DQN minus DQN. M means one million agent steps or decisions. Raw score is the mean undiscounted episode score. Signed bias is state-averaged max online Q minus realized discounted return from the visited state, γ = 0.99. A positive value indicates optimism relative to the evaluation policy. Q and G denote these estimated and realized terms. States are sampled by each policy separately. ε-greedy actions, finite horizons and visitation shifts can change the discrepancy independently of estimation quality.

Temporal SD is the sample standard deviation of checkpoint mean scores within a run, with divisor K−1. Average the run SDs across seeds. Negative ΔSD means less temporal variation. This includes learning trends and evaluation noise. A lower mean or a persistent failure can also reduce SD. It measures neither seed dispersion nor episode dispersion. MinAtar drift in the CSVs is the last ten checkpoint means averaged minus the first ten averaged within the window.

Pair by game and training seed before averaging. MinAtar intervals use mean ± t₀.₉₇₅ × sample SD of paired differences / √n with 5 or 2 df. Changes from 5M subtract each pair’s own earlier contrast. With three pairs the normality assumption is consequential and the smallest possible two-sided exact sign-flip p is 0.25. These are unadjusted descriptive 95% intervals across multiple outcomes. Repeated checkpoints are dependent. No pooling across games, stages or platforms.

## Original MinAtar at 5M

Use `dqn-minatarFork/MODELS/runs_paper_<game>/minatar_<game>_<algo>_s<seed>/` for seeds 0–5, 60 runs. Read `config.json`, `final.json` last, `eval.csv` and `eval_greedy.json`. The paper network used full actions, ramping, sticky probability 0.1, replay 100,000, learning after 5,000 steps, batch 32, learning rate 0.00025, update every 4 steps, target copy every 4,000 and ε from 1 to 0.1 over 100,000 steps. Training and evaluation caps were 10,000 and 5,000 steps. The extension uses the same nominal settings and centered RMSprop. The historical baseline source revision is unknown.

The following table uses 100 fresh last-network episodes at ε = 0.05 for score and bias. SD uses 20 periodic ten-episode means from 4.00M through 4.95M, spaced 50,000 steps apart. Each row has six pairs.

<!-- base -->
| Game | Series | Metric | DQN | Double | Δ [95% interval] | Δ > 0 pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| asterix | last | score | 23.277 | 18.643 | -4.633 [-18.368, 9.101] | 2 |
| asterix | last | bias | 2.744 | 0.762 | -1.982 [-3.429, -0.535] | 0 |
| asterix | window | SD | 7.841 | 6.492 | -1.349 [-2.308, -0.390] | 1 |
| breakout | last | score | 18.548 | 13.908 | -4.640 [-9.763, 0.483] | 2 |
| breakout | last | bias | 4.952 | 4.549 | -0.404 [-1.313, 0.505] | 1 |
| breakout | window | SD | 4.982 | 4.527 | -0.454 [-1.367, 0.458] | 3 |
| freeway | last | score | 55.225 | 54.580 | -0.645 [-6.046, 4.756] | 5 |
| freeway | last | bias | 0.332 | 0.258 | -0.074 [-0.173, 0.025] | 1 |
| freeway | window | SD | 2.056 | 3.170 | 1.114 [-2.716, 4.945] | 3 |
| seaquest | last | score | 22.228 | 18.888 | -3.340 [-10.903, 4.223] | 2 |
| seaquest | last | bias | 1.692 | 0.828 | -0.864 [-1.823, 0.094] | 2 |
| seaquest | window | SD | 8.481 | 7.660 | -0.821 [-3.712, 2.069] | 3 |
| space invaders | last | score | 62.035 | 52.283 | -9.752 [-50.176, 30.672] | 2 |
| space invaders | last | bias | 6.222 | 4.507 | -1.715 [-4.224, 0.794] | 3 |
| space invaders | window | SD | 23.314 | 23.787 | 0.473 [-3.965, 4.911] | 3 |
<!-- end base -->

All five game means show lower final signed bias and lower final score. Bias fell in 23/30 pairs, score fell in 17/30, and every final score interval spans zero. Freeway has five positive paired score differences despite a negative mean. Temporal SD decreased on three games. The same late windows show lower mean bias in 27/30 pairs and lower score in 21/30. Greedy last-network checks (100 episodes, ε = 0) show lower bias in 24/30. The table below distinguishes those checks from the primary endpoint.

<!-- sensitivity -->
| Game | Series | Metric | DQN | Double | Δ [95% interval] | Δ > 0 pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| asterix | greedy | score | 28.968 | 25.052 | -3.917 [-20.946, 13.112] | 2 |
| asterix | greedy | bias | 2.360 | 0.398 | -1.962 [-3.465, -0.460] | 0 |
| asterix | window | score | 21.227 | 16.671 | -4.556 [-8.929, -0.183] | 1 |
| asterix | window | bias | 2.688 | 0.918 | -1.770 [-2.132, -1.409] | 0 |
| breakout | greedy | score | 29.960 | 24.193 | -5.767 [-12.868, 1.335] | 1 |
| breakout | greedy | bias | 4.045 | 3.322 | -0.723 [-1.348, -0.097] | 1 |
| breakout | window | score | 16.841 | 15.127 | -1.714 [-4.746, 1.318] | 1 |
| breakout | window | bias | 5.596 | 4.727 | -0.868 [-1.804, 0.067] | 1 |
| freeway | greedy | score | 57.918 | 57.092 | -0.827 [-6.408, 4.755] | 3 |
| freeway | greedy | bias | 0.232 | 0.164 | -0.068 [-0.188, 0.052] | 1 |
| freeway | window | score | 54.843 | 51.791 | -3.052 [-10.882, 4.779] | 2 |
| freeway | window | bias | 0.293 | 0.243 | -0.050 [-0.142, 0.042] | 2 |
| seaquest | greedy | score | 29.495 | 23.645 | -5.850 [-22.791, 11.091] | 2 |
| seaquest | greedy | bias | 1.361 | 0.561 | -0.799 [-1.883, 0.284] | 1 |
| seaquest | window | score | 15.529 | 14.223 | -1.306 [-5.856, 3.244] | 2 |
| seaquest | window | bias | 1.111 | 0.282 | -0.829 [-1.224, -0.433] | 0 |
| space invaders | greedy | score | 114.790 | 72.945 | -41.845 [-114.092, 30.402] | 2 |
| space invaders | greedy | bias | 4.800 | 3.605 | -1.195 [-3.800, 1.409] | 3 |
| space invaders | window | score | 69.300 | 65.916 | -3.384 [-16.875, 10.107] | 3 |
| space invaders | window | bias | 6.163 | 3.785 | -2.378 [-2.955, -1.800] | 0 |
<!-- end sensitivity -->

## Extended MinAtar Asterix

The six 25M runs are separate training trajectories. Seeds 0 and 1 come from `claim4_backups/minatar_final_25m/claim4_extended_20261216/production_renku`, seed 2 from `claim4_extended_20261216/production_windows`. The original six-pair baseline is not their 5M starting measurement. The extension used CUDA. See `claim4_extended_20261216/src/dqn_minatar.py` for the evaluation loop and each run’s `config.json`.

**Primary duration series.** For each milestone T, use the 20 evaluations from T−1M through T−0.05M. Each has ten episodes at ε = 0.05, seed 10,000 + training seed. Average checkpoints equally. This avoids including the 100-episode terminal measurement only at 25M. The evaluator drops the final 500 states of time-capped episodes from the value estimate. Each contrast has three pairs.

<!-- window -->
| M | Series | Metric | DQN | Double | Δ [95% interval] | Δ > 0 pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | window | score | 20.278 | 17.028 | -3.250 [-8.017, 1.517] | 0 |
| 5 | window | bias | 2.738 | 0.819 | -1.918 [-2.728, -1.109] | 0 |
| 5 | window | SD | 7.877 | 8.898 | 1.021 [-0.805, 2.848] | 3 |
| 10 | window | score | 19.105 | 16.008 | -3.097 [-8.688, 2.495] | 0 |
| 10 | window | bias | 3.278 | 1.317 | -1.962 [-3.143, -0.780] | 0 |
| 10 | window | SD | 7.826 | 6.600 | -1.227 [-6.679, 4.226] | 1 |
| 15 | window | score | 16.608 | 13.673 | -2.935 [-6.148, 0.278] | 0 |
| 15 | window | bias | 3.280 | 1.463 | -1.817 [-2.162, -1.472] | 0 |
| 15 | window | SD | 6.718 | 5.471 | -1.247 [-4.936, 2.442] | 1 |
| 20 | window | score | 16.002 | 12.712 | -3.290 [-7.979, 1.399] | 0 |
| 20 | window | bias | 3.447 | 1.443 | -2.004 [-2.563, -1.446] | 0 |
| 20 | window | SD | 6.284 | 4.722 | -1.562 [-6.635, 3.511] | 0 |
| 25 | window | score | 15.945 | 13.372 | -2.573 [-8.727, 3.581] | 0 |
| 25 | window | bias | 3.343 | 1.365 | -1.979 [-2.811, -1.147] | 0 |
| 25 | window | SD | 6.781 | 4.176 | -2.605 [-7.029, 1.820] | 0 |
<!-- end window -->

In all 15 seed-by-window comparisons, DQN scored higher and Double DQN had lower signed bias. At 25M the score differences for seeds 0, 1 and 2 are −0.780, −5.400 and −1.540. The paired change in Δscore from 5M is +0.677 [−9.358, 10.712]. Δbias changes by −0.060 [−1.621, 1.500] and ΔSD by −3.626 [−7.482, 0.230]. The later SD reduction is a possible stability benefit, with wide uncertainty. Both methods lose score. DQN bias grows from 2.738 to 3.343 as Q rises from 6.558 to 6.848 and G falls from 3.820 to 3.504. The discrepancy can grow partly because returns fall.

**Exact milestone checks.** At 5–20M use the ten-episode periodic row at the indicated step. At 25M use the independent 100-episode `final.json:last` (20,000 + seed). Treat this last row separately. The 25M `eval.csv` terminal stream also used 100 episodes and averaged 13.9533 versus 8.9367 (Δ −5.0167). Neither 100-episode stream enters the window analysis.

<!-- point -->
| M | Series | Metric | DQN | Double | Δ [95% interval] | Δ > 0 pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | point | score | 34.067 | 22.400 | -11.667 [-30.622, 7.288] | 0 |
| 5 | point | bias | 1.990 | 0.555 | -1.435 [-4.279, 1.409] | 0 |
| 10 | point | score | 18.333 | 10.133 | -8.200 [-34.217, 17.817] | 1 |
| 10 | point | bias | 3.484 | 2.053 | -1.431 [-4.009, 1.146] | 0 |
| 15 | point | score | 21.833 | 16.733 | -5.100 [-49.671, 39.471] | 1 |
| 15 | point | bias | 2.948 | 0.711 | -2.237 [-7.543, 3.070] | 0 |
| 20 | point | score | 15.200 | 9.700 | -5.500 [-7.221, -3.779] | 0 |
| 20 | point | bias | 3.610 | 1.599 | -2.012 [-2.774, -1.249] | 0 |
| 25 | last | score | 13.973 | 9.847 | -4.127 [-6.396, -1.857] | 0 |
| 25 | last | bias | 3.441 | 1.824 | -1.617 [-2.360, -0.873] | 0 |
<!-- end point -->

![Matched contrasts by training duration](figures/duration.png)

*Thin paths show individual MinAtar pairs, with the thick line showing their mean. Atari’s bottom row combines final paper-policy bias and score with periodic block SD. Different units and temporal resolutions preclude comparing slopes across rows.*

## New Full Atari Asterix experiment

Use `claim4_backups/recovered_20261217/claim4_atari_h1/production_15m/Asterix_<algo>_paper_s0/{config.json,status.json,eval.csv,eval_episodes.csv}`. One pair resumed through 5M, 10M and 15M decisions. At 15M DQN and Double DQN logged 60,260,966 and 60,264,018 emulator frames and 3,737,500 updates each. ALE/Asterix-v5 used four 84×84 frames, repeat 4, minimal actions, up to 30 initial no-ops, no stickiness, clipped rewards for learning and life-loss terminals. Replay capacity 1M, warm-up 50,000, update every 4, target copy every 10,000, batch 32, centered RMSprop at 0.00025, ε from 1 to 0.1 over 1M. Frame caps were 108,000 training and 18,000 evaluation.

**Primary endpoint.** Select phase final, policy paper, ε = 0.05, checkpoint equal to the milestone. Score uses 100 episodes. Bias uses clipped returns through life loss over the final evaluation states. The game variant continues across lives. Match scored episodes by episode index and environment seed, checking all means against the log. Score intervals use the paired t formula with 99 df and quantify evaluation variability for these fixed networks only. Reused final seed 3144531634 couples stages. No training-seed interval is estimable. State aggregates alone cannot give a reliable episode-clustered bias interval.

<!-- atari -->
| M | Series | Score D / B | Δscore [95% interval] | Life bias D / B | Δlife bias | Δgame bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | final paper | 4849.0 / 5013.5 | 164.5 [-304.9, 633.9] | 4.079 / 1.509 | -2.570 | -2.643 |
| 10 | final paper | 4578.5 / 5687.5 | 1109.0 [531.5, 1686.5] | 6.176 / 2.841 | -3.335 | -3.322 |
| 15 | final paper | 4248.5 / 3826.5 | -422.0 [-906.5, 62.5] | 7.569 / 3.869 | -3.700 | -3.437 |
<!-- end atari -->

At 5M and 10M the paper-policy advantages are positive. At 15M the difference is −422.0 and the interval includes zero. DQN’s Q rises by 3.592 between 5M and 15M while its life return rises by only 0.101. Double DQN’s bias also rises. The larger bias separation fails to predict the endpoint score reversal. Greedy final scores and periodic paper scores below show sensitivity to evaluation choice.

<!-- alternate -->
| M | Series | Score D / B | Δscore [95% interval] | Life bias D / B | Δlife bias | Δgame bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | final greedy | 6871.0 / 5893.0 | -978.0 [-1369.6, -586.4] | 3.569 / 1.172 | -2.397 | -2.676 |
| 5 | periodic paper | 4900.5 / 5284.5 | 384.0 [-102.1, 870.1] | 4.150 / 1.507 | -2.643 | -2.631 |
| 10 | final greedy | 5014.5 / 6953.0 | 1938.5 [1476.9, 2400.1] | 5.542 / 2.613 | -2.929 | -3.182 |
| 10 | periodic paper | 4452.5 / 5679.0 | 1226.5 [649.1, 1803.9] | 6.120 / 2.831 | -3.289 | -3.319 |
| 15 | final greedy | 5175.0 / 4798.0 | -377.0 [-851.0, 97.0] | 7.389 / 3.708 | -3.681 | -3.590 |
| 15 | periodic paper | 4434.0 / 3830.5 | -603.5 [-1179.4, -27.6] | 6.998 / 3.873 | -3.126 | -2.963 |
<!-- end alternate -->

**Stability and sustained performance.** Use five periodic paper evaluations per nonoverlapping block, one per million decisions, with 100 scored episodes per checkpoint. Periodic Q diagnostics use the first 125,000 states, sometimes requiring more rollouts. Never include final or selected-best rows in SD.

<!-- blocks -->
| M | Score D / B | Δscore | SD D / B | ΔSD |
| --- | ---: | ---: | ---: | ---: |
| 1–5 | 2681.0 / 2847.2 | 166.2 | 1526.074 / 1695.912 | 169.838 |
| 6–10 | 4082.7 / 5186.0 | 1103.3 | 674.608 / 525.242 | -149.366 |
| 11–15 | 4519.8 / 5241.1 | 721.3 | 678.767 / 840.846 | 162.078 |
<!-- end blocks -->

At 11–15M the mean advantage remains +721.3 despite the negative endpoint. Double DQN periodic score falls from 5,895.0 at 14M to 3,830.5 at 15M while DQN moves from 4,411.5 to 4,434.0. A single decline cannot establish persistent collapse. The SD advantage changes sign twice. Early SD includes rapid initial learning.

## Historical 25M Atari record · separate transcription only

The following values are attributed to actual terminal observations by `dqn-minatarFork/claim_c_recovery/output/DATA_PROVENANCE.md` and `AGENT_TASK.md`. Original logs were lost. The two `*_recovered.csv` transcriptions cannot be independently authenticated. They provide historical context only and carry no weight in the primary verdict. Seed 0, paper preset, 100 episodes per final policy, ε = 0.05 or greedy. Score_std is reported within-evaluation episode spread. The last three blocks summarize periodic scores at 1M intervals with sample temporal SD. Only 18–25M has shared scores and only 22–25M has shared periodic biases.

<!-- history -->
| Historical series | Metric | DQN | Double | Δ |
| --- | ---: | ---: | ---: | ---: |
| paper | mean_score | 1671.0000 | 6191.5000 | 4520.5000 |
| paper | score_std | 1055.6557 | 1881.3300 | 825.6743 |
| paper | bias_life | 11.2593 | 2.0762 | -9.1831 |
| paper | bias_game | 10.4073 | 1.3950 | -9.0123 |
| greedy | mean_score | 1882.0000 | 7408.5000 | 5526.5000 |
| greedy | score_std | 1066.0563 | 1772.0335 | 705.9772 |
| greedy | bias_life | 10.5230 | 1.5792 | -8.9439 |
| greedy | bias_game | 9.7902 | 1.0923 | -8.6979 |
| 18–25M | score | 4189.9375 | 4714.3750 | 524.4375 |
| 18–25M | SD | 1218.5207 | 1054.8221 | -163.6985 |
| 19–25M | score | 4043.3571 | 5007.7143 | 964.3571 |
| 19–25M | SD | 1237.6283 | 703.5462 | -534.0821 |
| 21–25M | score | 3959.5000 | 4935.0000 | 975.5000 |
| 21–25M | SD | 1493.9346 | 814.2810 | -679.6536 |
<!-- end history -->

The large recorded final advantage is compatible with a late DQN decline. The shared-window difference is much smaller and sensitive to the starting checkpoint. Without paired episodes the covariance is unknown, and no across-training uncertainty is available. The new DQN 1M score is 617.5 versus 649.5 historically. Joining the runs or filling Double DQN’s missing 1–17M history would generate a false trajectory.

**Verdict.** More training coincided with larger absolute optimism in several series. The proposed systematic performance rescue is unsupported over the observed horizons. These records contain no linked successor-target errors traced through repeated updates. They measure possible consequences of propagation. They do not test the propagation mechanism directly.

Full precision is retained in [MinAtar runs](tables/minatar_runs.csv), [paired contrasts](tables/minatar_pairs.csv), [intervals](tables/minatar_summary.csv), [changes from 5M](tables/change_from_5M.csv), [Atari evaluations](tables/atari_evaluations.csv), [Atari contrasts](tables/atari_differences.csv) and [historical summaries](tables/historical_transcriptions_only.csv).

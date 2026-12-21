# Data provenance — Claim 4

## MinAtar (primary evidence)

Source: `MODELS/<set>/minatar_<game>_<algo>_s<seed>/` in this repository (branch `claim-c-full-atari`, identical
run files on `claim-c`). Files read: `config.json` (all settings), `eval.csv` (periodic evaluations), `final.json`
(final and best-checkpoint 100-episode evaluations, env seed 20000+seed), `eval_greedy.json` (greedy final
evaluation, available for the 72 runs with σ=0).

Who produced them (git history): MinAtar trainer, the 72 baseline/12k runs, the greedy re-evaluation and the
reward-noise and pilot runs were committed by `Caldas00`; Claim B (= report Claim 3) figures by `jagodajakuczun`;
Claim C analysis, audit and the Atari trainer by `MateiCiobanu`.

| Set | Runs | Steps | τ | σ | Device | Greedy eval |
|---|---|---|---|---|---|---|
| runs_paper_{asterix,breakout,freeway,seaquest,space_invaders} | 5×12 | 5M | 4000 | 0 | MPS (Asterix, Seaquest), CPU (others) | yes |
| runs_tuned_asterix | 12 | 5M | 12000 | 0 | MPS | yes |
| runs_noise1_asterix | 12 | 5M | 4000 | 1.0 | CUDA | no |
| runs_noise025_breakout / runs_noise05_breakout | 12 / 12 | 5M | 4000 | 0.25 / 0.5 | CUDA | no |
| runs_pilot_g999_breakout / runs_pilot_lr1e3_breakout | 4 / 4 | 1M | 4000 | 0 | CUDA | no (no weights, no train logs) |

Periodic curves use only the 10-episode checkpoints (99 per 5M run). `runs_paper_breakout/minatar_breakout_double_s4`
lacks the 100-episode 5M row in `eval.csv`; that row is not used (its `final.json` is complete).
Reward noise: `src/dqn_minatar.py:314` adds N(0,σ²) to `r_learn` (replay only, separate RNG stream `[seed,1]`);
`evaluate()` uses the true environment reward for scores and returns.

Verification: `scripts/verify.py` shows our per-run values are identical to `claim_c/results/data/runs.csv`,
`claim_c/results/tables/c3_per_run_metrics.csv` (raw curves), `claim_c/results/tables/c4_diagnostics_per_run.csv`,
and `audit/seed_metrics.csv`.

## Atari Asterix (descriptive evidence)

**The original RenkuLab storage (run directories, CSV logs, checkpoints, weights) is inaccessible.**
Inputs are `claim_c_recovery/periodic_recovered.csv` and `claim_c_recovery/final_recovered.csv`. According to
`claim_c_recovery/AGENT_TASK.md` these are *manual transcriptions of genuine terminal output, pasted into ChatGPT*,
not original log files. They must never be described as raw logs.

Recovered coverage (exact):

| Quantity | DQN | Double DQN |
|---|---|---|
| Periodic score, mean max Q | 1M–25M (25 points; max Q rounded to 3 decimals for 1–21M) | 18M–25M (8 points) |
| Periodic life/game returns and bias | 22M–25M (4 points) | 18M–25M |
| Final evaluations (last network) | ε=0.05 and greedy | ε=0.05 and greedy |
| Best-checkpoint evaluations | 17M, ε=0.05 and greedy | best = last (25M), no separate row |

**Missing and never imputed:** Double DQN 1M–17M (all fields); DQN returns/bias 1M–21M; episode-level data;
training logs (loss, ε, throughput); wall-clock time; device model. Figures leave these gaps empty.

Logical bound (not data): checkpoint selection keeps the first maximum and Double DQN's best is 25M (6015), so every
unrecovered Double DQN periodic score was < 6015. Not plotted, not used in any metric.

Run facts from the recovered record (`AGENT_TASK.md`): seed 0, `--preset paper`, 25,000,000 decisions,
6,237,500 updates (= (25M − 50k)/4, consistent with the trainer), emulator frames DQN 100,417,217 and
Double DQN 100,407,383; both completed; DQN resumed from an exact snapshot with zero resets.

Integrity checks (`analysis/atari_integrity_checks.csv`): the values quoted in the task brief (1671.0/1882.0/
11.2593/10.4073; 6191.5/7408.5/2.0762/1.3950) match the recovered file; bias = maxQ − return holds on all final and
periodic rows to float32 precision (|residual| ≤ 8e-6). Transcription artefacts noted: Double DQN 25M periodic max Q
is given as 7.2162675 (fewer digits than neighbouring rows).

Evaluation seeds verified from `src/dqn.py` (`run_eval`): periodic `SeedSequence([seed,0,19])` = 2283809948,
final `SeedSequence([seed,1,19])` = 3144531634 for seed 0 — shared by both algorithms, distinct from periodic.
Hence DQN periodic 25M (1671.5) and final (1671.0) are separate measurements.

## Original paper numbers

From `../p42.pdf` (arXiv:1509.06461v3): Table 3 no-op Asterix DQN 6011.67 (from Mnih et al. 2015) and Double DQN
15150.00; appendix hyperparameters (γ=0.99, lr 0.00025, τ=10,000, 50M steps/200M frames, eval every 1M, 1M
replay, ε 1→0.1 over 1M); Figure 3 qualitative Asterix pattern. These are the paper's results, not ours.

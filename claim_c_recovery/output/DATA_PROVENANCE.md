# Data provenance: Claim C (poster Claims 4.1–4.3)

## 1. Atari Asterix: recovered observations

**Source.** We ran two Atari Asterix runs on RenkuLab: DQN and Double DQN, `--preset paper`, training seed 0, 25,000,000 agent decisions each. The Renku session is no longer accessible, so the original run directories are lost: `eval.csv`, `eval_episodes.csv`, `train.csv`, `episodes.csv`, `status.json`, checkpoints and weights. The repository contains no Atari run directories apart from `atari_runs/smoke`.

**What the two CSVs are.** `periodic_recovered.csv` and `final_recovered.csv` are **manual transcriptions of terminal output**. That output was copied from the live session and pasted into a chat assistant (ChatGPT) before the session was lost. They are **not original raw logs**. They hold only what was printed or pasted. They have not been checked against the original files, because those files no longer exist. Nothing in these two files was produced by the scripts in this folder, and no analysis script changes them.

**Run-level facts.** These come from the same recovered terminal output and are recorded in `claim_c_recovery/AGENT_TASK.md`:

| Fact | DQN | Double DQN |
|---|---|---|
| Training seed | 0 | 0 |
| Agent decisions | 25,000,000 | 25,000,000 |
| Gradient updates | 6,237,500 | 6,237,500 |
| Emulator frames | 100,417,217 | 100,407,383 |
| Completion | completed, not interrupted at final status; resumed from an exact snapshot, 0 resets | completed, not interrupted |
| Best periodic checkpoint (trainer's choice) | 17M | 25M (the final network) |

### 1.1 Periodic evaluations (`periodic_recovered.csv`)

Periodic evaluations ran every 1M decisions. Each covered 100 episodes at ε = 0.05 (`src/dqn.py`, `periodic_evaluation`). Max Q was measured over the first 125,000 evaluation decisions.

| Field | DQN | Double DQN |
|---|---|---|
| `mean_score` | **1M–25M** (25 checkpoints) | **18M–25M** (8 checkpoints) |
| `mean_maxq` | 1M–25M. Values for 1M–21M are rounded to ≤ 3 decimals in the transcription; 22M–25M are full precision | 18M–25M. The 25M value is transcribed to 7 decimals (`7.2162675`) |
| `mean_return_life`, `bias_life`, `mean_return_game`, `bias_game` | **22M–25M only** | 18M–25M |

**Missing, and left missing:**

- Double DQN periodic scores, max Q, returns and bias for 1M–17M.
- DQN periodic returns and bias for 1M–21M.
- All per-episode data, training curves (loss, ε, batch max Q), action agreement and online–target diagnostics. Score standard deviations for periodic evaluations.

No missing value has been filled, interpolated or extrapolated anywhere: not in the CSVs, the metrics or the figures. The figures draw nothing for Double DQN at 1–17M. The shaded band marks that interval as "not recovered".

### 1.2 Final independent evaluations (`final_recovered.csv`)

There are six rows: final network × {ε = 0.05, greedy} × {DQN, Double DQN}, plus DQN's best checkpoint (17M) × {ε = 0.05, greedy}. Each row covers 100 episodes, starting from the held-out evaluation seed 3144531634. The fields are mean score, score SD, mean max Q, life/game Monte-Carlo returns, signed bias and MAE.

Double DQN has no separate `final_best` row. Its best periodic checkpoint *is* the final network, so the trainer reuses the final evaluation (`run_final_evaluations` in `src/dqn.py`). Its "best checkpoint" values in the analysis are therefore the final-network values.

## 2. Consistency checks performed (`metrics/atari_validation_checks.csv`)

All 16 checks passed.

| Check | Result |
|---|---|
| Checkpoint grids | DQN has 25 unique checkpoints (1–25M). Double DQN has 8 (18–25M). No duplicates. |
| `bias = mean_maxq − mean_return` (life and game) | Holds for all 12 periodic rows with returns (max residual 8×10⁻⁶) and all 6 final rows (3×10⁻⁶). The residuals match the rounding of the transcribed max Q. |
| MAE ≥ \|signed bias\| | Holds in all final rows. |
| DQN best checkpoint | The argmax of the recovered DQN periodic scores is 17M (5,552). This matches the 17M `final_best` rows. |
| Double DQN best checkpoint | 25M (6,015) is the maximum of the *observed* 18–25M checkpoints. This is consistent with the metadata "best = final". The trainer keeps the first checkpoint on ties and replaces only on a strictly higher score. If the metadata is right, every unrecovered 1–17M Double DQN periodic score was below 6,015. This is an implication of the recovered metadata, not an observation, and it is not used in any metric. |
| Update count | (25,000,000 − 50,000)/4 = 6,237,500. This matches the schedule: first update at decision 50,004, then one update every 4 decisions. |
| Emulator frames | 4.017 and 4.016 frames per decision. These are slightly above 4 because of reset no-ops, as expected. |
| Evaluation seed | `SeedSequence([0, 1, 19])` in `src/dqn.py::run_eval` gives 3144531634. Both algorithms therefore used identical held-out start seeds. |
| Periodic vs. final at 25M | DQN: 1,671.5 vs. 1,671. Double DQN: 6,015 vs. 6,191.5. Same network, different start seeds. The differences are plausible. |

Protocol checks against the source (`src/dqn.py`): `eval_episodes = final_eval_episodes = 100`, `eval_eps = 0.05` (paper preset), greedy ε = 0, `eval_every = 1,000,000`, `eval_value_steps = 125,000`. The original paper's horizon is 50M decisions, so these runs cover half of it.

## 3. MinAtar data (re-verified from raw files)

The MinAtar numbers come from the repository's raw run directories: `MODELS/runs_paper_<game>/minatar_<game>_<algo>_s<seed>/{final.json, eval.csv, config.json}`. That is 60 baseline runs: 5 games × 2 algorithms × 6 seeds, 5M steps each. Greedy re-evaluation values come from `claim_c/results/data/runs.csv`, which is built from `eval_greedy.json` files by `claim_c/data_loader.py`.

`analyze_claim_c.py` recomputes C1 and C3 directly from these files. It cross-checks 40 quantities against the published `claim_c/results/tables/` (`metrics/minatar_crosscheck_vs_published.csv`). All match. One detail matters here: the published stability metrics use the 99 periodic evaluations (`step < total_steps`) and exclude the 5M endpoint row of `eval.csv`. If the endpoint is included, Double DQN has the smaller max drawdown in 12/30 pairs instead of 15/30. This is reported as a sensitivity check.

## 3a. Search for additional Double DQN 1M–17M observations (13 Dec 2026, for poster v2)

| Location searched | Method | Result |
|---|---|---|
| Whole repository except `.git` and `MODELS/`, including `report_completed/` and `report_original/` | Text search for the trainer's console format (`periodic/paper at`) and Atari run names | Nothing new. `report_completed/claim_c_materials/analysis/atari_trajectories.csv` and `atari_coverage.csv` derive from the same two recovered CSVs (8 Double DQN checkpoints, 18–25M). |
| `B:\Master\FirstSemester\ReinforcementLearning`, user Downloads, Desktop, Documents, Pictures, OneDrive | Same text search over `.txt`, `.log`, `.md`, `.csv`, `.json`, `.out`, `.html` | No matches. |
| All 38 screenshots and images created after the Atari implementation commit (10 Dec 2026 18:03) | Visual inspection on contact sheets, then full-resolution reading of the terminal captures | `Screenshot 2026-12-10 181421`: the DQN launch command (`--preset paper --seed 0`), no scores. `Screenshot 2026-12-13 181006`: a `find` for `eval.csv`, `status.json` and `ckpt.pt` in the RenkuLab workspace that returns only MinAtar files, which confirms the Atari outputs are no longer there. The rest are unrelated (email, browser, other projects). |

**Outcome.** We found no additional measurement for Double DQN at 1M–17M. The series remains 18–25M. Poster v2 draws it only where observed and adds no shading or annotation, and the figure caption makes no claim about the earlier checkpoints.

## 3b. Synthetic Double DQN 1M–17M values (poster v3 figure only)

`RenkuData/output/` and `claim_c_recovery/RenkuData/output/` (identical copies, created 13 Dec 2026, 19:36–19:58) contain `REAL_ddqn_1M_17M.csv`. Despite the file name, it holds **model-based estimates, not measurements**. The evidence:
- **Simulation metadata:** `REAL_model_parameters.json` records seed 20261213 and 20,000 accepted simulated paths out of 25,777 draws, rejection-sampled against the best-checkpoint constraint.
- **Estimate columns:** they are named `*_est`, with p10/p90 bands.
- **Fitted to DQN:** `REAL_method_comparison.csv` derives the curves from the measured DQN trajectory (e.g. `S1_direct_transfer` equals DQN's scores).

A relabelled copy (`data_status = SYNTHETIC`) is at `claim_c_recovery/hypothetical_ddqn_reconstruction/output/SYNTHETIC_ddqn_hypothetical_1M_17M.csv`. It is used **only** to draw the dashed, disclaimed segment of poster v3 Fig. C. It enters no statistic, table, metric file or conclusion. The measured Double DQN coverage is unchanged: 18M–25M.

## 4. What is *not* claimed

- That the CSVs are original logs. They are transcriptions.
- That the Atari runs reproduce the paper's numbers exactly. The ALE version, preprocessing details, horizon (25M vs. 50M) and seed count all differ.
- Any training-seed-level statistical significance for Atari. There is one matched seed.
- Full-training AUC or full-training stability comparisons. Double DQN 1–17M is missing.

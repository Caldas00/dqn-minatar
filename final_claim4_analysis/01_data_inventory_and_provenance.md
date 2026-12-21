# Data inventory and provenance

All paths start at `B:\Master\FirstSemester\ReinforcementLearning`. The analysis reads existing measurements. It does not start environments, load executable checkpoints, train, edit inputs or write to either report directory.

## Admission decisions

| Location | Evidence and coverage | Decision |
|---|---|---|
| `dqn-minatarFork/MODELS/runs_paper_*` | Five games × seeds 0–5 × two learners. Configurations, periodic logs, last and best results, greedy checks and weights. 36 CPU and 24 MPS configs. Original commit unrecorded. | Use 60 original baseline runs. Exclude tuned, pilot and noise variants. |
| `dqn-minatarFork/action_probe_results/production` | 384 compressed state records, manifest, summary. `provenance/base-commit.txt` records 37a95d43b1f7dec6803663bc8254ebd4bb9bfb6b. | Recompute from branch returns. Exclude CPU/CUDA benchmarks and ZIP repeats. |
| `claim4_backups/recovered_20261217/claim4_atari_h1` (A below) | Source, manifests, checkpoints, training and evaluation logs. | Use A/action_probe_5m and A/production_15m. Prior stages document continuity. |
| `claim4_backups/minatar_final_25m/claim4_extended_20261216/production_renku` | Asterix seeds 0 and 1, both learners, resumed to completion, 500 evaluation rows each. Parent `launcher_resumed.log` records four successes. | Use completed series only. |
| `claim4_extended_20261216/production_windows` | Seed 2, both learners, 500 rows each and final results. | Combine with completed Renku runs by seed. Exclude benchmark and failure directories. |
| `dqn-minatarFork/claim_c_recovery/{periodic_recovered.csv,final_recovered.csv}` | Manual terminal transcriptions attributed to a lost 25M ALE pair. See `output/DATA_PROVENANCE.md` and `AGENT_TASK.md`. | Secondary historical description only. No independent authentication, no pooling. |
| `dqn-minatarFork/RenkuData/output` and `dqn-minatarFork/claim_c_recovery/RenkuData/output` | Duplicate model estimates. `REAL_ddqn_1M_17M.csv` contains estimated quantiles. `REAL_method_comparison.csv` describes transfer and ensemble methods. `REAL_model_parameters.json` and `run_log.txt` document 20,000 accepted paths from 25,777 draws. | Exclude entire reconstruction, including columns labelled REAL. No uncertainty bands from simulated paths. |
| `dqn-minatarFork/claim_c_recovery/hypothetical_ddqn_reconstruction/output/SYNTHETIC_ddqn_hypothetical_1M_17M.csv` | Explicit synthetic scenario. | Exclude. |
| `dqn-minatarFork/atari_runs/smoke`, A/failed_production*, existing summaries, poster and report material | Smoke test, failed attempts or derived artifacts. | No independent observations. |

## Duplicate and integrity checks

[Inventory](tables/inventory.csv) contains 3,453 file or archive-member entries and 2,016 distinct SHA-256 hashes. [Duplicate groups](tables/duplicates.csv) lists 2,386 entries in 949 repeated hash groups. This includes boilerplate, empty files, weights, archive copies and repeated logs. Counts describe bytes, not independent experiments. Inventory covers the two claim4 trees and repository subtrees listed in [inventory.py](scripts/inventory.py), excluding virtual environments and Python caches. An exclamation mark separates an archive and member. Four top-level backup tarballs and the action-probe ZIP were inspected without extracting them onto inputs. Nested archive copies are hashed as files.

| Verified container | SHA-256 |
|---|---|
| claim4_minatar_final_25m.tar.gz | `35d7ad51cc86ab827f2964ebaede3c34e80efee11382730c88b407de1bc4dc1d` |
| claim4_recovered_20261217.tar.gz | `be52ab9b6d18617f27bc4d8deae2296345bf710bb0f640f25967f36c1d00b0c6` |
| atari_5m/atari_5m_results.tar.gz | `77c74bab33755eee82779d516d245e2809a806165fb829c6365cbe6dd15e4e05` |
| h1_probe_5m/h1_probe_5m.tar.gz | `71e31c46d55f0e7a8fb6d287ede634d4a3eddbda3693212dd20a81999503e3f9` |
| asterix-action-probe-full.zip | `a379962d3ac0a4380c1841f6973808005e4dab1d07225077e1e319fde3c0cd56` |

Each 5M tarball matches its copy under A/backups and the nested copy in the recovered tarball. All 67 files under A/action_probe_5m have three byte-identical occurrences. The 5M probe manifest points to `production/Asterix_<algo>_paper_s0/q_step_005000000.pt`. Verify that specific file rather than assuming `q_last.pt` serializes identically. The [40 matching manifest entries](tables/manifest_checks.csv) cover 12 MinAtar weights, 12 configs, eight source files, the ALE probe script, two ALE checkpoints and five ALE training sources. Hash agreement supports identity with local manifests. It cannot independently certify experimental origin.

**Overlapping trajectories.** [Continuity checks](tables/continuity.csv) compare complete text lines after newline normalization. All 24 ALE comparisons pass across `production`, `production_10m`, `backups/atari_10m` and `production_15m` for two learners and four logs each. The last folder includes the earlier periodic and final rows. Both 15M status files report exact_snapshot, zero resume resets and no interruption. One seed pair contributes to every stage. All 4,200 scored episode records used across both learners, 15 periodic and six final evaluations each, reconcile to the logged means and match across learners by episode and environment seed.

**MinAtar restart.** The incomplete `claim4_backups/recovered_20261217/claim4_extended_20261216/production_renku` has 435–438 rows per run. Three logs match prefixes exactly. DQN seed 1 matches through 21.70M. Its older 21.75M score 9.1 and bias 4.032380 were superseded by 10.2 and 3.873254. The completed tree’s `logs/dqn_s1_resumed.log` records restart at 21,700,001 and the latter result. The trainer drops rows beyond its checkpoint on resume. This row lies outside all five analysis windows. Both hosts record source commit 8f1caacab0100dd1591f63a65aa210e3a79d2b3c. The Windows MinAtar script adds a lower bound to elapsed time in throughput logging. Host and resume effects remain possible.

**Missing baseline row.** `runs_paper_breakout/minatar_breakout_double_s4/eval.csv` ends at 4.95M. The separate `final.json` contains a 100-episode last result at 5M (score 11.21). No row was imputed. All 60 trajectories cover the 20 common periodic observations used for late stability. [Terminal-stream rows](tables/terminal_stream.csv) are separate from fresh final scores.

## Reproduction

From this directory run the following with Python 3.11, NumPy, pandas, SciPy and Matplotlib. The first script hashes several GB. Only the output CSVs, figures and marked result tables in this analysis are regenerated. Narrative text documents the current snapshot.

```powershell
python scripts/inventory.py
python scripts/analysis.py
python scripts/render_tables.py
python scripts/verify.py
```

The analysis reads an explicit set of production paths. Historical calculations use only the two transcriptions and are written separately. No synthetic path feeds an outcome. For source-to-result mapping see [H1](02_H1_methodology_and_results.md) and [H2](03_H2_methodology_and_results.md).

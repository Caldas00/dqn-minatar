# Hypothetical Double DQN reconstruction, 1M–17M (SYNTHETIC: not experimental data)

`output/SYNTHETIC_ddqn_hypothetical_1M_17M.csv` is a value-for-value copy of
`RenkuData/output/REAL_ddqn_1M_17M.csv` (created 13 Dec 2026, 19:58). The only change is that the
`data_status` column has been relabelled from `REAL` to `SYNTHETIC`.

The values are **model-based estimates**, not measurements. According to `RenkuData/output/REAL_model_parameters.json`
and `REAL_method_comparison.csv`, they are ensemble medians (with p10/p90) of 20,000 simulated paths (random seed
20261213). Each path uses a learning-curve shape fitted to the measured **DQN** curve, rescaled to the measured
Double DQN 18–25M level, and rejection-sampled so that no checkpoint exceeds Double DQN's best periodic score.
They contain no information about how Double DQN actually learned between 1M and 17M.

Use: **illustration only** (dashed segment in poster v3 Fig. C, with an on-poster disclaimer). These values are
excluded from all statistics, tables, metrics and conclusions (`output/scripts/analyze_claim_c.py` never reads
this file).

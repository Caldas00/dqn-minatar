# DQN vs Double DQN on MinAtar

    src/       training and watching (dqn_minatar.py, dqn.py, watch_minatar.py)
    MODELS/    the trained runs
    claim_b/   analysis for Claim B and its results

## Setup (once)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

In every new terminal: `source .venv/bin/activate`. Run all commands from the repository root.

For Full Atari, see the [Atari implementation report](ATARI_IMPLEMENTATION_REPORT.md) for the Asterix protocol, separate environment setup, tests, and commands for training and resuming.

## Train

    python3 src/dqn_minatar.py --game asterix --algo dqn --seed 0 --device mps --out runs_paper

| Flag | Values |
|---|---|
| `--game` | `asterix`, `breakout`, `freeway`, `seaquest`, `space_invaders` |
| `--algo` | `dqn`, `double` |
| `--seed` | any integer (we use 0–5) |
| `--device` | `cpu`, `mps` (Mac), `cuda` (NVIDIA) |
| `--out` | folder for the results |

All other settings have the defaults used in the project; `python3 src/dqn_minatar.py --help` lists them.
If a run stops, run the same command again: it continues from its last checkpoint. A finished run is never retrained.

## Watch an agent play

    python3 src/watch_minatar.py MODELS/runs_paper_asterix/minatar_asterix_dqn_s0

## Trained models

`MODELS/<set>/minatar_<game>_<algo>_s<seed>/` holds one finished run each (DQN and Double DQN):
`q_last.pt` and `q_best.pt` (networks), `eval.csv` (score, max Q, true return and bias over training),
`final.json` (final evaluation), `train.csv`, `episodes.csv` and `config.json` (the exact settings).

| Set | Settings | Seeds |
|---|---|---|
| `runs_paper_<game>` (asterix, breakout, freeway, seaquest, space_invaders) | defaults (target update every 4000 steps) | 0–5 |
| `runs_tuned_asterix` | `--target_update 12000` | 0–5 |
| `runs_noise1_asterix` | `--reward_noise 1.0` | 0–5 |
| `runs_noise025_breakout`, `runs_noise05_breakout` | `--reward_noise 0.25` / `0.5` | 0–5 |
| `runs_pilot_g999_breakout`, `runs_pilot_lr1e3_breakout` | `--gamma 0.999` / `--lr 0.001`, 1M steps (eval files only) | 0–1 |

`--reward_noise σ` adds zero-mean Gaussian noise (std σ) to the rewards the agent learns from;
scores and evaluations always use the true rewards.

## Claim B: overestimation

    python3 claim_b/reeval_greedy.py --workers 6    # once: evaluates every run with epsilon 0 (about 1 h)
    python3 claim_b/analyze_claim_b.py             # tables and figures in claim_b/results/

`claim_b/results/summary.md` measures the bias three ways (final network, last 1M steps, greedy policy);
`bias_over_training.png` and `claim_b_summary.png` are the figures.

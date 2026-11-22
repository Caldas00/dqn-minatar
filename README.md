# DQN vs Double DQN on MinAtar

## Setup (once)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

In every new terminal: `source .venv/bin/activate`

## Run

    python3 dqn_minatar.py --game asterix --algo dqn --seed 0 --device mps --out runs_paper

| Flag | Values |
|---|---|
| `--game` | `asterix`, `breakout`, `freeway`, `seaquest`, `space_invaders` |
| `--algo` | `dqn`, `double` |
| `--seed` | any integer (we use 0–5) |
| `--device` | `cpu`, `mps` (Mac), `cuda` (NVIDIA) |
| `--out` | folder for the results |

All other settings have the defaults used in the project; `python3 dqn_minatar.py --help` lists them.

If a run stops, run the same command again: it continues from its last checkpoint.
A finished run is never retrained.

## Watch an agent play

    python3 watch_minatar.py runs_paper/minatar_asterix_dqn_s0

## Trained models

`MODELS/<set>/minatar_<game>_<algo>_s<seed>/` holds one finished run each (DQN and Double DQN):
`q_last.pt` and `q_best.pt` (networks), `eval.csv` (score, max Q, true return and bias over training),
`final.json` (final evaluation), `train.csv`, `episodes.csv` and `config.json` (the exact settings).

| Set | Settings | Seeds |
|---|---|---|
| `runs_paper_<game>` (asterix, breakout, freeway, seaquest, space_invaders) | defaults (target update every 4000 steps) | 0–5 |
| `runs_tuned_asterix` | `--target_update 12000` | 0–5 |

## Analysis

    python3 analyze.py

Reads `MODELS/` and writes `results/`: `summary.md` (per-game table, Double-minus-DQN differences per seed,
pooled sign tests for Claims B and C), `per_run.csv`, and three figures: bias over training,
score over training, and final bias against final score.

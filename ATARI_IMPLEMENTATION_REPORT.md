# Full Atari DQN and Double DQN implementation report

The Asterix trainer now retains the successor observed before every replay boundary, records policy and value diagnostics, and can resume from a full checkpoint. Use `--preset paper` for the matched DQN and Double DQN experiments. `--total-steps` sets the cumulative number of **training agent decisions**. Set it explicitly for every stage.

## Verified issues and changes

| Verified issue in the previous Atari trainer | Change |
| --- | --- |
| At time-limit truncation replay discarded the pre-reset successor and bootstrapped from the next game's initial stack. The audit probe reproduced this with final frame 7 and reset frame 99. | Store one `uint8` current frame per decision, keep the pending newest successor, and store sparse successor frames at boundaries. Reserve three preceding frames in the ring so the oldest live transition remains sampleable. |
| One bootstrap flag covered natural terminals and life loss, while stack history crossed life loss. `LifeFire` could also advance the emulator and merge rewards behind an agent decision. | Natural ends and life loss mask the target. A pure time cap preserves the actual successor and allows bootstrapping. A cap coinciding with life loss still masks the target. A lost life clears stack history for the next decision and play continues in the current game. The emulator advances only for the chosen action repeats and reset no-ops. |
| The previous preprocessing used grayscale-before-max and could stop a repeat before refreshing its pooling buffers. | Pool the last two available RGB frames in the repeat, extract luminance, and resize. Use the actual final frame on a one-frame repeat. Start a new game or life with three zero history frames. |
| Atari used an approximate centered RMSProp, a 250k-decision epsilon schedule, and mixed zero-based training labels with decision counts. | Use the historical denominator, a 1M-decision anneal after warm-up, and explicit cumulative counters. The algorithms share all settings and code outside the target calculation. |
| Online weights were the only checkpoint, and opening the run again could overwrite its logs. | Save complete state atomically, require explicit resume, lock concurrent writers out, and recover logs to checkpoint offsets. Select the best periodic checkpoint by raw mean score, retaining the first on ties. |
| Evaluation left truncation counts out of the data, used a fixed 500-step cutoff for censored returns, and lacked target-network diagnostics. | Report per-episode outcomes, retain counts for value and return samples, compute calibration on observed life or game endings, and measure action agreement and Q differences between the networks. |

The historical MinAtar trainer stores its successor explicitly before reset. The Atari replay bug therefore cannot explain the archived MinAtar performance. MinAtar also uses 10×10 object planes, a single observation, one action per simulation step, unclipped reward and distinct game dynamics and action sets. Its effective discount horizon, reward scale and inputs to the maximization are different from Full Atari even when both use γ=.99. The registered Asterix ROM has 9 minimal actions on the tested ALE build. Full Atari can test whether the value and policy results extend to that setting. The experiment cannot assign causal responsibility to one MinAtar design choice. [Repository audit](REPRODUCIBILITY_AUDIT.md) · [ALE Asterix](https://ale.farama.org/environments/asterix/)

## Protocol for the standard comparison

| Setting | Paper and released implementation | `--preset paper` |
| --- | --- | --- |
| Emulator and actions | Atari 2600 with deterministic ALE dynamics and game-specific actions. | Modern ALE 0.12.1 and the minimal action set. Base frameskip 1, explicit repeat 4, sticky probability 0.0, and no forced FIRE. |
| Preprocessing | Max over the two latest RGB frames, Y luminance, 84×84, then four observations. Released replay zeroes history across episode boundaries. | RGB max, OpenCV Y and area resize, four zero-padded `uint8` frames. PyTorch scales inputs by 255. The emulator, resize implementation, rounding and weight initialization differ from Xitari and Torch7. |
| Starts and endings | Released training uses random starts and signals loss of life. Standard no-op evaluation plays whole games up to 18,000 frames. | 1–30 single-frame starting no-ops at standard caps. Life loss ends a learning segment and clears observation history in both training and evaluation. Only game over or a cap resets ALE. A life loss within an action repeat is attributed to that decision. Training has an explicit 108,000-frame cap, a project choice. Both caps include starting no-ops. |
| Rewards and discount | Learning reward clipped to [−1, 1], discount .99 per decision, raw game scores. | Same. Clip the sum of rewards from the repeated action. Monte Carlo diagnostics use clipped learning rewards. |
| Network | 32 filters at 8×8/4, 64 at 4×4/2, 64 at 3×3/1, ReLU, dense 512, one linear output per action. | Same architecture with separate output biases. PyTorch layer defaults initialize weights. Policy action ties are randomly broken and Double's target argmax uses PyTorch's first-index rule. |
| Replay and updates | 1M experience tuples, released warm-up of 50k learner steps, batch of 32 every four steps. | 1M transitions, first update at decision 50,004, batch of 32 sampled uniformly with replacement, one update every four completed decisions after warm-up. Implements summed unit-threshold Huber gradients for the selected action, as in the released direct backpropagation of clipped TD errors. `train.csv` reports mean loss per sample. |
| Target copies | Double DQN appendix says 10k steps. The Nature table describes the interval in parameter updates. The released code keys it to its learner counter. | Hard copy every 10,000 completed decisions, including during warm-up. At steady state this is 2,500 optimizer updates. The exact boundary is defined by a completed decision count. The old Lua loop also counts terminal observations in its learner counter. |
| Training epsilon | Double DQN appendix gives 1.0 to 0.1 over 1M steps. The released learner starts annealing after warm-up. | ε=1 for the first 50k decisions, linear anneal over the next 1M, then ε=.1. |
| Optimizer | The appendix labels .95 as momentum. The released learner applies .95 decay to the first and second gradient moments and puts .01 inside the square root. | Centered RMSProp with .95 moment decay, no velocity momentum, stabilizer .01 inside the square root, fixed LR .00025, no weight decay. Clamp negative centered variance from rounding to zero before adding .01. |
| Periodic evaluation | Double DQN appendix says every 1M steps and retains the best policy. Figure 3 value phases use 125k steps. The released Nature launcher uses a 250k frequency. | Every 1M decisions in a separate ALE environment. Average raw score over the first 100 episodes. The value estimate uses the first 125,000 evaluation decisions. Finish games as needed to score 100 episodes and obtain returns for sampled states. Fixed per-seed periodic starts make repeated score comparisons less noisy. |
| Final evaluation | Standard no-op results use 100 ε=.05 episodes, up to 18,000 frames each. Figure 3 references empirical returns from selected policies after learning. | At each requested horizon, evaluate the last and selected-best models for 100 episodes each at ε=.05 and ε=0, using starts held out from periodic selection. Reuse the last-model result when it is also the best. `--final-policies paper` and `--final-policies greedy` select one protocol. Human-start evaluation is outside this implementation. |
| Horizon and seeds | 50M agent steps or approximately 200M emulator frames. Figure 3 uses six seeds per algorithm. | Start with three matched seed pairs. Stage the budget at 2M and 10M before committing to 50M. |

Protocol sources. [Double DQN paper, empirical results, Figure 3 and appendix](https://arxiv.org/pdf/1509.06461) · [Nature DQN methods](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=6) · [Released launcher](https://github.com/google-deepmind/dqn/blob/master/run_gpu) · [Replay stack code](https://github.com/google-deepmind/dqn/blob/master/dqn/TransitionTable.lua#L161) · [Released learner](https://github.com/google-deepmind/dqn/blob/master/dqn/NeuralQLearner.lua) · [ALE stepping and metadata](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.12.1/src/ale/python/env.py)

The paper's human-start results use 100 expert trajectory states per game and a 108,000-frame limit including the trajectory prefix. The score counts rewards earned after the starting state. Compare this implementation's endpoint scores with the paper's no-op condition. [Double DQN paper, quality of the learned policies](https://arxiv.org/pdf/1509.06461#page=6)

For gradient `g`, the update is `w ← w − lr × g / sqrt(E[g²] − E[g]² + 0.01)` with exponentially weighted moments. PyTorch's built-in centered RMSProp adds its epsilon after the square root. At centered variance .0001 and epsilon .01, the two denominators are about .1005 and .0200. The historical formula is implemented directly and tested against independent two-step arithmetic. [Released optimizer](https://github.com/google-deepmind/dqn/blob/master/dqn/NeuralQLearner.lua#L224-L258) · [PyTorch RMSProp](https://docs.pytorch.org/docs/2.8/generated/torch.optim.RMSprop.html)

One decision chooses one action. One gradient update processes one minibatch. Logged emulator frames count actual single-frame ALE actions, including reset no-ops, excluding internal work done by ALE's reset operation. A repeat can stop before four frames at game over or the time cap. Evaluation counters are separate. The standard schedule yields 12,500 updates at 100k decisions, 237,500 at 1M, 487,500 at 2M, 2,487,500 at 10M and 12,487,500 at 50M. The nominal `4 × decisions` frame count omits reset no-ops and shortened repeats.

## Outputs and analysis

| File | Use |
| --- | --- |
| `config.json` and checkpoint launch metadata | Effective settings, seed, ROM hash, action mapping, Python and installed distributions, PyTorch and CUDA versions, CUDA device/driver information, UTC launch time, Git commit and dirty status, and training-source hashes. The hashes identify the source files used when working from uncommitted changes. |
| `train.csv` | Training counters, epsilon, time since target copy, loss, batch max Q, cumulative natural ends, caps and life-loss decisions, and windowed decisions/frames/updates per second. Training duration excludes evaluation and checkpoint writes. |
| `episodes.csv` | Raw training game scores and lengths, including natural end, truncation and discarded partial game flags. |
| `eval.csv` and `eval_episodes.csv` | Periodic, final and selected-best evaluations, policy epsilon, raw scores, Monte Carlo values, signed bias, absolute error, action agreement, online–target Q differences, cap and life-loss counts, and evaluation wall time. The episode log marks which rollouts contributed to the fixed-episode score. |
| `q_last.pt`, `q_best.pt`, `ckpt.pt`, `status.json` | Last and selected weights, full resume state, and latest horizon/counters and duration summary. Exported weights are written at invocation shutdown. |

For Figure 3-style curves, compare `phase=periodic, policy=paper` at matched decision milestones and use exact `emulator_frames` if plotting in emulator units. Plot `mean_score` and `mean_maxq` and summarize across training seeds with the median and individual seed trajectories. For horizontal references use the held-out greedy `mean_return_life` of the best checkpoint at the chosen final horizon. When the last checkpoint is also best, use `phase=final` at that horizon. With three seeds the interpolated 10th and 90th percentiles have little resolution. Use raw Asterix scores and paired differences to show each seed's contribution. [Figure 3](https://arxiv.org/pdf/1509.06461#page=5)

`bias_life` and `bias_game` average the signed per-state difference between maximum online Q and the corresponding sampled return. `mae_*` averages its absolute magnitude. `bias_taken_*` uses Q of the action actually taken, which helps interpret ε-greedy evaluation. Life returns stop at the loss of life or game over. Game returns end at game over. A capped game contributes no whole-game calibration states and contributes life calibration only up to the last observed lost life. Read `n_states`, `n_life_states` and `n_game_states` alongside these values. A missing field means no eligible observations. State weights favor longer trajectories, whereas score weights are equal across games. Censoring can change the state mix. The empirical return measures the evaluated policy, and each state contributes one realized return.

For policy stability, inspect each seed's score trajectory, drops from its previous peak, and changes in score alongside Q estimates and online–target action agreement. Read `mean_abs_online_target_q_diff` as the state-and-action mean absolute gap and `mean_maxq_online_minus_target` as the signed gap between the network maxima. Agreement uses first-index argmax in both networks on the sampled states. Paired comparisons use common starting seeds and hardware. The policies can still take different actions and visit different states. A stable Q estimate or a high agreement rate alone does not establish a stable policy score.

## Resume and disk budget

- The checkpoint includes online and target parameters, optimizer moments, replay and pending successors, counters, schedule configuration, Python/NumPy/Torch and selected-device RNG state, serialized ALE with its RNG, game and stack state, evaluation history, best checkpoint and launch metadata. Restore on the same hardware and software for the closest match. Exact refers to the environment snapshot. Cross-hardware or cross-library bitwise reproducibility is unverified.
- `--resume` reuses the existing run directory. Change `--total-steps` to extend a run and repeat its protocol arguments. `--resume-mode exact` requires a compatible snapshot. Default `auto` uses it when present and starts a new game when absent. `--resume-mode reset` explicitly abandons the partial game and keeps the last real successor in replay. It logs the cut as `resume_reset`, keeps the correct bootstrap mask and restarts with a deterministic derived seed. Use it if the emulator snapshot cannot be restored and record the interruption in the experiment notes.
- The rolling replacement is written in the same directory, flushed, and atomically promoted. CSV logs are synced before the checkpoint is published. Resume discards any CSV suffix written after that checkpoint. One Ctrl+C or SIGTERM requests a checkpoint at the next decision boundary. A periodic evaluation interrupted this way is retried at the same decision on resume. A forced shutdown can require replaying training since the last checkpoint, up to a nominal 250k decisions between periodic saves. The output filesystem must support file locking and same-directory atomic replacement.
- The full frame ring uses 7.056 GB (6.57 GiB), plus 14 MB for the transition arrays. Add about 40.5 MB for weights and optimizer state with a selected best model, plus about 7 KB for each stored boundary successor. At 10,000 live boundary frames the checkpoint is about 7.18 GB (6.69 GiB), before small checkpoint and log overheads. A pathological cap of one decision per game could roughly double the frame bytes. Early checkpoints serialize only populated frames. Full checkpoints use PyTorch's native ZIP64 writer. Replay lives in host RAM. [PyTorch serialization format](https://docs.pytorch.org/docs/2.8/notes/serialization.html#serialized-file-format-for-torch-save)
- Budget about **7.2 GB per filled Asterix run** and **at least 16 GB free for one run writing its replacement**. Each host retains only its assigned runs. Two Windows runs take roughly 14.4 GB steady state. Four RenkuLab runs take roughly 28.8 GB steady state and one replacement raises that to roughly 36 GB. Logs, the Python environment and other files need additional space. Measure actual file size and save time with the 1M-decision benchmark. No full-size checkpoint was generated in validation.

## Validation

Local validation used Windows, Python 3.11.9, NumPy 2.3.3, Gymnasium 1.4.0, ale-py 0.12.1, OpenCV 4.13.0.92 and PyTorch 2.8.0+cu126. CUDA ran on the RTX 4070 Ti SUPER with driver 621.47. RenkuLab execution and its headless environment were outside this local validation.

| Check | Result |
| --- | --- |
| `python -m pytest -q tests/test_atari.py` | 20 passed. Both algorithms matched uninterrupted training after checkpoint resume on CPU and CUDA. Online and target weights, optimizer, replay and RNG state matched exactly. Also covered bootstrap masks, replay wrap and reset, natural game over and life loss, a partial action repeat at the cap, interrupt recovery, exported weights, and calibration. |
| `python audit/check_boundaries.py` | 5 passed, including the formerly failing truncation probe and the MinAtar successor probe. |
| Asterix CLI validation on CUDA | 128 decisions, 600 actual emulator frames, 30 gradient updates, six periodic/endpoint evaluation rows, and a 41.1 MB checkpoint with a 64-transition replay. A new process resumed the same run to 160 decisions, 737 frames and 38 total updates. Used short frame limits and a reduced warm-up. |
| MinAtar compatibility | The existing MinAtar entry point completed an eight-decision CPU run in temporary storage, including learning, discounted-return evaluation and Git provenance. Its shared helpers retain their prior behavior. |
| Command examples | PowerShell and Bash examples passed syntax checks. |

## Installation and exact commands

Use a separate Python 3.11 environment for Atari. The CUDA examples use the PyTorch 2.8.0 CUDA 12.6 wheel on both machines. For a CPU-only install, change its wheel index to `https://download.pytorch.org/whl/cpu`. RenkuLab uses headless OpenCV. The existing repository `requirements.txt` is for the broader project and installs desktop OpenCV, so use the package lists below for the separate Atari environment. If retaining an existing CUDA-validated Renku environment, compare its package versions and run the same preflight and tests before launching the matched experiments. [PyTorch wheel commands](https://pytorch.org/get-started/previous-versions/#v280) · [Headless OpenCV](https://pypi.org/project/opencv-python-headless/4.13.0.92/)

### Windows PowerShell

```powershell
Set-Location 'B:\Master\FirstSemester\ReinforcementLearning\dqn-minatarFork'
python -m venv .venv-atari
$atariPy = '.\.venv-atari\Scripts\python.exe'
& $atariPy -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
& $atariPy -m pip install gymnasium==1.4.0 ale-py==0.12.1 numpy==2.3.3 opencv-python==4.13.0.92 pytest==9.2.0

# CPU correctness and audit probes
& $atariPy -m pytest -q tests/test_atari.py -k 'not cuda'
& $atariPy audit/check_boundaries.py

# GPU preflight and short GPU continuation tests
nvidia-smi
& $atariPy -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
& $atariPy -m pytest -q tests/test_atari.py -k cuda

function Invoke-AtariRun {
    & $atariPy src/dqn.py --env ALE/Asterix-v5 --preset paper --device cuda @args
    if ($LASTEXITCODE -ne 0) { throw "Atari trainer exited with code $LASTEXITCODE" }
}

# 100,000-decision smoke test with training after standard replay warm-up
Invoke-AtariRun --algo dqn --seed 0 --total-steps 100000 --checkpoint-every 50000 --eval-every 0 --final-eval-episodes 2 --out atari_runs/smoke

# 1,000,000-decision throughput benchmark with full replay and no evaluation
Invoke-AtariRun --algo dqn --seed 0 --total-steps 1000000 --checkpoint-every 0 --eval-every 0 --final-eval-episodes 0 --out atari_runs/throughput

# Run this pair serially on Windows. Use RenkuLab below for seeds 1 and 2.
foreach ($algorithm in 'dqn', 'double') {
    Invoke-AtariRun --algo $algorithm --seed 0 --total-steps 2000000 --out atari_runs/asterix
}

# Later, extend the local pair to 10M decisions
foreach ($algorithm in 'dqn', 'double') {
    Invoke-AtariRun --algo $algorithm --seed 0 --total-steps 10000000 --out atari_runs/asterix --resume --resume-mode exact
}

# Later, extend the same pair to the paper horizon
foreach ($algorithm in 'dqn', 'double') {
    Invoke-AtariRun --algo $algorithm --seed 0 --total-steps 50000000 --out atari_runs/asterix --resume --resume-mode exact
}
```

### RenkuLab Bash

Run from the repository root on persistent storage. Each command uses the MIG device exposed by the RenkuLab session.

```bash
python3.11 -m venv .venv-atari
atari_py=.venv-atari/bin/python
"$atari_py" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
"$atari_py" -m pip install gymnasium==1.4.0 ale-py==0.12.1 numpy==2.3.3 opencv-python-headless==4.13.0.92 pytest==9.2.0

# CPU correctness and audit probes
"$atari_py" -m pytest -q tests/test_atari.py -k 'not cuda'
"$atari_py" audit/check_boundaries.py

# GPU preflight and short GPU continuation tests
nvidia-smi -L
"$atari_py" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
"$atari_py" -m pytest -q tests/test_atari.py -k cuda

atari_run() {
    "$atari_py" src/dqn.py --env ALE/Asterix-v5 --preset paper --device cuda "$@"
}

# 100,000-decision smoke test
atari_run --algo dqn --seed 0 --total-steps 100000 --checkpoint-every 50000 --eval-every 0 --final-eval-episodes 2 --out atari_runs/smoke

# 1,000,000-decision throughput benchmark
atari_run --algo dqn --seed 0 --total-steps 1000000 --checkpoint-every 0 --eval-every 0 --final-eval-episodes 0 --out atari_runs/throughput

# Run each pair serially on the same MIG device
for seed in 1 2; do
    for algorithm in dqn double; do
        atari_run --algo "$algorithm" --seed "$seed" --total-steps 2000000 --out atari_runs/asterix || break 2
    done
done

# Later, extend the RenkuLab pairs to 10M decisions
for seed in 1 2; do
    for algorithm in dqn double; do
        atari_run --algo "$algorithm" --seed "$seed" --total-steps 10000000 --out atari_runs/asterix --resume --resume-mode exact || break 2
    done
done

# Later, extend the same pairs to the paper horizon
for seed in 1 2; do
    for algorithm in dqn double; do
        atari_run --algo "$algorithm" --seed "$seed" --total-steps 50000000 --out atari_runs/asterix --resume --resume-mode exact || break 2
    done
done
```

### Execution order

1. Run the CPU and CUDA checks, then the 100k smoke test on each host. Confirm 12,500 updates, usable eval output and a readable checkpoint. Benchmark 1M on both hosts and compare steady-state throughput after the 50k warm-up. The benchmark disables periodic saves and still writes a final full-size checkpoint. Time the invocation separately to include output I/O.
2. Launch the 2M paired runs. Keep seed 0 DQN and Double DQN on the RTX 4070 Ti SUPER, and seeds 1 and 2 DQN and Double DQN on the A100 MIG instance. Run one trainer per device. Keep each pair on its assigned host through every stage. Compare per-seed algorithm differences before pooling and retain host identity in the analysis. This layout blocks the algorithm comparison by seed and hardware. Three pairs cannot independently estimate a hardware-by-algorithm interaction.
3. Check resumed counters, checkpoint space, and the 1M and 2M score/value series. Extend all three pairs to 10M. Use the measured throughput and evaluation overhead to budget a matched extension to 50M. Treat the 2M and 10M endpoints as shorter studies. None of the 100k, 1M, 2M, 10M or 50M commands were launched during implementation validation.

"""Train standard DQN and Double DQN on full Atari using a shared protocol."""

import argparse
import os
import random
import signal
import sys
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.atari_env import ACTION_REPEAT, FRAME_SHAPE, NOOP_MAX, STACK_SIZE, AtariEnv
from src.atari_eval import EVAL_FIELDS, EvaluationInterrupted, clipped_reward, evaluate, greedy_action
from src.atari_eval import discounted_returns as discounted_returns  # Used by dqn_minatar.py.
from src.atari_logging import CsvLog, metadata, run_lock, save_json, save_torch
from src.atari_logging import git_commit as git_commit  # Used by dqn_minatar.py.
from src.atari_replay import FrameReplay

CHECKPOINT_VERSION = 1
RMS_DECAY = 0.95
RMS_MIN_VARIANCE = 0.01
PRESETS = {
    "paper": dict(target_update=10_000, eps_end=0.1, eval_eps=0.05, shared_bias=False),
    "tuned": dict(target_update=30_000, eps_end=0.01, eval_eps=0.001, shared_bias=True),
}

COUNTER_FIELDS = ("decisions", "emulator_frames", "gradient_updates")
EVAL_KEYS = (*COUNTER_FIELDS, "phase", "policy", "checkpoint_decisions", "epsilon", "seed")
LOG_FIELDS = {
    "train": (*COUNTER_FIELDS, "noop_frames", "epsilon", "decisions_since_target_copy", "loss",
              "mean_batch_maxq", "terminated_games", "truncated_games", "life_losses", "resume_resets",
              "decisions_per_second", "frames_per_second", "updates_per_second", "train_seconds"),
    "episodes": (*COUNTER_FIELDS, "score", "length", "game_emulator_frames", "game_noop_frames",
                 "game_life_losses", "terminated", "truncated", "resume_reset"),
    "eval": (*EVAL_KEYS, *EVAL_FIELDS),
    "eval_episodes": (*EVAL_KEYS, "episode", "env_seed", "score", "scored", "decisions_in_episode",
                      "emulator_frames_in_episode", "noop_frames", "terminated", "truncated", "life_losses"),
}


class QNet(nn.Module):
    """Nature DQN network accepting four grayscale uint8 frames."""

    def __init__(self, n_actions, shared_bias=False):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(STACK_SIZE, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(3136, 512), nn.ReLU(),
        )
        self.out = nn.Linear(512, n_actions, bias=not shared_bias)
        self.shared_bias = nn.Parameter(torch.zeros(1)) if shared_bias else None

    def forward(self, x):
        q = self.out(self.body(x.float() / 255.0))
        return q + self.shared_bias if self.shared_bias is not None else q


def td_target(algo, q_online_next, q_target_next, rewards, dones, gamma):
    """Only the TD target differs between DQN and Double DQN."""
    if algo == "dqn":
        nxt = q_target_next.max(dim=1).values
    elif algo == "double":
        best = q_online_next.argmax(dim=1, keepdim=True)
        nxt = q_target_next.gather(1, best).squeeze(1)
    else:
        raise ValueError(algo)
    if dones.dtype == torch.bool:
        return rewards + gamma * nxt.masked_fill(dones, 0)
    # Preserve the original numeric-mask calculation used by MinAtar.
    return rewards + gamma * (1.0 - dones) * nxt


class HistoricalRMSprop(torch.optim.Optimizer):
    """Centered RMSProp with the released DQN denominator sqrt(E[g²] - E[g]² + .01)."""

    def __init__(self, parameters, lr):
        super().__init__(parameters, dict(lr=lr, decay=RMS_DECAY, min_variance=RMS_MIN_VARIANCE))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            decay = group["decay"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state["mean"] = torch.zeros_like(parameter)
                    state["mean_square"] = torch.zeros_like(parameter)
                mean, mean_square = state["mean"], state["mean_square"]
                mean.mul_(decay).add_(gradient, alpha=1 - decay)
                mean_square.mul_(decay).addcmul_(gradient, gradient, value=1 - decay)
                denominator = mean_square.addcmul(mean, mean, value=-1).clamp_min_(0)
                denominator.add_(group["min_variance"]).sqrt_()
                parameter.addcdiv_(gradient, denominator, value=-group["lr"])


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=["dqn", "double"], required=True)
    parser.add_argument("--env", default="ALE/Breakout-v5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preset", choices=PRESETS, default="paper")
    parser.add_argument("--out", type=Path, default=Path("atari_runs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true", help="resume only from an existing run's checkpoint")
    parser.add_argument("--resume-mode", choices=("auto", "exact", "reset"), default="auto")
    parser.add_argument("--shared-bias", "--shared_bias", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--final-policies", choices=("both", "greedy", "paper"), default="both")
    integers = {
        "total_steps": 50_000_000, "buffer_size": 1_000_000, "learning_starts": 50_000,
        "train_freq": 4, "batch_size": 32, "target_update": None, "eps_decay_steps": 1_000_000,
        "train_max_frames": 108_000, "eval_max_frames": 18_000, "eval_every": 1_000_000,
        "eval_episodes": 100, "eval_value_steps": 125_000, "final_eval_episodes": 100,
        "log_every": 1_000, "checkpoint_every": 250_000, "cpu_threads": 1,
    }
    for name, default in integers.items():
        flags = ["--" + name.replace("_", "-"), "--" + name]
        label = name.replace("_", " ")
        if name.endswith("max_frames"):
            label += " (emulator frames)"
        elif name not in ("batch_size", "eval_episodes", "final_eval_episodes", "cpu_threads"):
            label += " (agent decisions)"
        parser.add_argument(*flags, type=int, default=default, help=label)
    for name, default in dict(lr=0.00025, gamma=0.99, eps_start=1.0, eps_end=None, eval_eps=None,
                              sticky_probability=0.0).items():
        parser.add_argument("--" + name.replace("_", "-"), "--" + name, type=float, default=default)
    args = parser.parse_args(argv)
    for name, value in PRESETS[args.preset].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    allow_zero = {"learning_starts", "eval_every", "eval_value_steps", "final_eval_episodes", "checkpoint_every"}
    for name in integers:
        if getattr(args, name) < int(name not in allow_zero):
            parser.error(f"--{name.replace('_', '-')} is out of range")
    if min(args.train_max_frames, args.eval_max_frames) < 2:
        parser.error("episode frame limits must allow a no-op and at least one action frame")
    if not 0 <= args.seed < 2**32 or not 0 < args.lr < float("inf"):
        parser.error("seed must be a uint32 and learning rate must be finite and positive")
    if not (0 <= args.eps_end <= args.eps_start <= 1 and 0 <= args.eval_eps <= 1
            and 0 <= args.sticky_probability <= 1 and 0 <= args.gamma < 1):
        parser.error("epsilon, gamma, or sticky probability is out of range")
    if args.resume_mode != "auto" and not args.resume:
        parser.error("--resume-mode requires --resume")
    return args


def experiment_config(args):
    runtime = {"out", "device", "total_steps", "resume", "resume_mode"}
    return dict(
        **{name: value for name, value in vars(args).items() if name not in runtime},
        action_repeat=ACTION_REPEAT, frame_shape=list(FRAME_SHAPE), stack=STACK_SIZE, noop_max=NOOP_MAX,
        observation="rgb_max_then_y_area_zero_stack", action_set="minimal", reward_clip=[-1, 1],
        life_loss_terminal=True, rms_decay=RMS_DECAY, rms_min_variance=RMS_MIN_VARIANCE,
        optimizer="historical_centered_rmsprop", loss="summed_huber_beta_1", deterministic=True,
    )


def linear_eps(args, decisions):
    fraction = min(max(decisions - args.learning_starts, 0) / args.eps_decay_steps, 1.0)
    return args.eps_start + fraction * (args.eps_end - args.eps_start)


def optimize(online, target, optimizer, replay, args, device, rng):
    states, actions, rewards, successors, terminals = (
        torch.as_tensor(values, device=device) for values in replay.sample(args.batch_size, rng)
    )
    with torch.no_grad():
        y = td_target(args.algo, online(successors), target(successors), rewards, terminals, args.gamma)
    q = online(states)
    loss = F.smooth_l1_loss(q.gather(1, actions[:, None]).squeeze(1), y, reduction="sum")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach()) / args.batch_size, float(q.detach().max(1).values.mean())


def setup_device(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    requested = args.device
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but unavailable. Check the PyTorch wheel and NVIDIA driver.")
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    return device


def rng_state(action_rng, replay_rng, device):
    return dict(
        python=random.getstate(), numpy=np.random.get_state(), action=action_rng.bit_generator.state,
        replay=replay_rng.bit_generator.state, torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        mps=torch.mps.get_rng_state() if device.type == "mps" else None,
    )


def restore_rng(saved, action_rng, replay_rng, device):
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    action_rng.bit_generator.state = saved["action"]
    replay_rng.bit_generator.state = saved["replay"]
    torch.set_rng_state(saved["torch"])
    if device.type == "cuda" and saved["cuda"] is not None:
        torch.cuda.set_rng_state(saved["cuda"], device)
    if device.type == "mps" and saved["mps"] is not None:
        torch.mps.set_rng_state(saved["mps"])


@dataclass
class Progress:
    decisions: int = 0
    emulator_frames: int = 0
    gradient_updates: int = 0
    noop_frames: int = 0
    last_copy: int = 0
    terminated_games: int = 0
    truncated_games: int = 0
    life_losses: int = 0
    resume_resets: int = 0
    game_score: float = 0.0
    game_length: int = 0
    game_frames: int = 0
    game_noops: int = 0
    game_life_losses: int = 0
    loss: float | None = None
    batch_maxq: float | None = None
    train_seconds: float = 0.0
    eval_seconds: float = 0.0

    def counters(self):
        return {field: getattr(self, field) for field in COUNTER_FIELDS}

    def begin_game(self, noops):
        self.game_score = 0.0
        self.game_length = self.game_life_losses = 0
        self.game_frames = self.game_noops = noops
        self.emulator_frames += noops
        self.noop_frames += noops

    def log_game(self, logs, terminated=False, truncated=False, resume_reset=False):
        logs.write("episodes", dict(
            **self.counters(), score=self.game_score, length=self.game_length,
            game_emulator_frames=self.game_frames, game_noop_frames=self.game_noops,
            game_life_losses=self.game_life_losses, terminated=int(terminated),
            truncated=int(truncated), resume_reset=int(resume_reset),
        ))


@contextmanager
def stop_on_signal():
    stop = []

    def request_stop(signum, frame):
        if stop:
            raise KeyboardInterrupt
        stop.append(signum)

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def cpu_weights(model):
    return {key: value.detach().to(device="cpu", copy=True) for key, value in model.state_dict().items()}


def run_directory(args):
    game = args.env.rsplit("/", 1)[-1].split("NoFrameskip")[0].removesuffix("-v5")
    return args.out / f"{game}_{args.algo}_{args.preset}_s{args.seed}"


def train(args):
    directory = run_directory(args)
    if not args.resume:
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"Run already exists: {directory}. Use --resume or choose a different --out.") from exc
    with run_lock(directory), stop_on_signal() as stop:
        return run_training(args, directory, stop)


def run_training(args, directory, stop):
    device = setup_device(args)
    checkpoint_path = directory / "ckpt.pt"
    config = experiment_config(args)
    saved = None
    if args.resume:
        if not checkpoint_path.is_file():
            raise ValueError(f"No checkpoint at {checkpoint_path}")
        # Load only checkpoints from this run directory that you trust.
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved["version"] != CHECKPOINT_VERSION:
            raise ValueError("Unsupported checkpoint format")
        differences = [key for key, value in config.items() if saved["config"].get(key) != value]
        if differences:
            raise ValueError(f"Resume configuration differs for: {', '.join(differences)}")
        if args.total_steps < saved["progress"]["decisions"]:
            raise ValueError("New horizon is below the number of decisions already completed")

    launch = dict(metadata(device), launched_at=datetime.now(timezone.utc).isoformat(),
                  requested_horizon=args.total_steps, requested_resume_mode=args.resume_mode,
                  argv=sys.argv)
    env = AtariEnv(args.env, args.train_max_frames, args.sticky_probability)
    try:
        launch.update(action_meanings=env.env.get_action_meanings(), env_id=env.env.spec.id, rom_sha256=env.rom_sha256)
        if saved and saved["launches"][0]["rom_sha256"] != env.rom_sha256:
            raise ValueError("ROM checksum differs from the original run")
        if not args.resume:
            save_json(directory / "config.json", dict(config=config, initial_launch=launch))
        with CsvLog.open(directory, LOG_FIELDS, saved["log_offsets"] if saved else None) as logs:
            return train_agent(args, directory, checkpoint_path, config, launch, saved, device, env, logs, stop)
    finally:
        env.close()


def train_agent(args, directory, checkpoint_path, config, launch, saved, device, env, logs, stop):
    action_seed, replay_seed = np.random.SeedSequence(args.seed).spawn(2)
    action_rng, replay_rng = np.random.default_rng(action_seed), np.random.default_rng(replay_seed)
    actions = env.action_space.n
    online = QNet(actions, args.shared_bias).to(device)
    target = QNet(actions, args.shared_bias).to(device).eval()
    target.load_state_dict(online.state_dict())
    optimizer = HistoricalRMSprop(online.parameters(), args.lr)

    if saved is None:
        stats, replay = Progress(), FrameReplay(args.buffer_size)
        history, launches, best = [], [], None
        obs, noops = env.reset(seed=args.seed)
        stats.begin_game(noops)
        launch["environment_resume"] = "initial"
    else:
        online.load_state_dict(saved["online"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        replay = FrameReplay.from_state_dict(saved["replay"])
        stats = Progress(**saved["progress"])
        history, launches, best = saved["evaluation_history"], saved["launches"], saved["best"]
        restore_rng(saved["rng"], action_rng, replay_rng, device)
        if saved["environment"] is not None and args.resume_mode != "reset":
            obs = env.restore(saved["environment"])
            launch["environment_resume"] = "exact_snapshot"
        else:
            if args.resume_mode == "exact":
                raise ValueError("Checkpoint has no exact environment snapshot")
            replay.end_trajectory()
            stats.resume_resets += 1
            if stats.game_length:
                stats.log_game(logs, resume_reset=True)
            seed = int(np.random.SeedSequence([args.seed, stats.resume_resets, 28]).generate_state(1)[0])
            obs, noops = env.reset(seed=seed)
            stats.begin_game(noops)
            launch["environment_resume"] = "new_game"
        print(f"Resuming at {stats.decisions:,} decisions ({launch['environment_resume']})", flush=True)
        saved.clear()

    launch["start_decisions"] = stats.decisions
    launches.append(launch)

    def checkpoint():
        state = dict(
            version=CHECKPOINT_VERSION, config=config, launches=launches, progress=asdict(stats),
            online=online.state_dict(), target=target.state_dict(), optimizer=optimizer.state_dict(),
            replay=replay.state_dict(), environment=env.snapshot(), best=best,
            rng=rng_state(action_rng, replay_rng, device), evaluation_history=history, log_offsets=logs.sync(),
        )
        save_torch(checkpoint_path, state, pickle_protocol=5)

    def run_eval(q, tq, phase, policy, selected_at, episodes, value_steps):
        seed = int(np.random.SeedSequence([args.seed, int(phase != "periodic"), 19]).generate_state(1)[0])
        epsilon = 0.0 if policy == "greedy" else args.eval_eps
        key = dict(**stats.counters(), phase=phase, policy=policy, checkpoint_decisions=selected_at,
                   epsilon=epsilon, seed=seed)

        try:
            result, episode_rows = evaluate(q, tq, args, device, episodes, value_steps, epsilon, seed, stop)
        except EvaluationInterrupted:
            return None
        for episode in episode_rows:
            logs.write("eval_episodes", dict(key, **episode))
        stats.eval_seconds += result["eval_seconds"]
        row = dict(key, **result)
        logs.write("eval", row)
        history.append(row)
        print(f"{phase}/{policy} at {stats.decisions:,}: score {row['mean_score']:.2f}, "
              f"max Q {row['mean_maxq']:.3f} ({row['n_truncated']} capped games)", flush=True)
        return row["mean_score"]

    def periodic_evaluation():
        nonlocal best
        score = run_eval(online, target, "periodic", "paper", stats.decisions, args.eval_episodes, args.eval_value_steps)
        if score is not None and (best is None or score > best["score"]):
            best = dict(score=score, decisions=stats.decisions, online=cpu_weights(online), target=cpu_weights(target))

    if saved is None:
        checkpoint()
    elif args.eval_every and stats.decisions and stats.decisions % args.eval_every == 0:
        if not any(row["phase"] == "periodic" and row["decisions"] == stats.decisions for row in history):
            periodic_evaluation()
    previous_counts = stats.counters()
    previous_seconds = stats.train_seconds
    while stats.decisions < args.total_steps and not stop:
        start = perf_counter()
        epsilon = linear_eps(args, stats.decisions)
        if action_rng.random() < epsilon:
            action = int(action_rng.integers(actions))
        else:
            with torch.no_grad():
                q = online(torch.as_tensor(obs, device=device).unsqueeze(0))[0].cpu().numpy()
            action = greedy_action(q, action_rng)

        successor, reward, terminated, truncated, life_lost, frames = env.step(action)
        replay.add(obs[-1], action, clipped_reward(reward), successor[-1], terminated=terminated,
                   truncated=truncated, life_lost=life_lost)
        stats.decisions += 1
        stats.emulator_frames += frames
        stats.game_frames += frames
        stats.game_score += reward
        stats.game_length += 1
        stats.life_losses += life_lost
        stats.game_life_losses += life_lost

        if stats.decisions > args.learning_starts and stats.decisions % args.train_freq == 0:
            stats.loss, stats.batch_maxq = optimize(online, target, optimizer, replay, args, device, replay_rng)
            stats.gradient_updates += 1
        if stats.decisions % args.target_update == 0:
            target.load_state_dict(online.state_dict())
            stats.last_copy = stats.decisions

        obs = successor
        if terminated or truncated:
            stats.terminated_games += terminated
            stats.truncated_games += truncated
            stats.log_game(logs, terminated, truncated)
            obs, noops = env.reset()
            stats.begin_game(noops)
        elif life_lost:
            obs = env.restart_history()

        stats.train_seconds += perf_counter() - start
        if stats.decisions % args.log_every == 0 or stats.decisions == args.total_steps:
            interval = max(stats.train_seconds - previous_seconds, 1e-9)
            counts = stats.counters()
            rates = {name: (counts[field] - previous_counts[field]) / interval for name, field in zip(
                ("decisions_per_second", "frames_per_second", "updates_per_second"), COUNTER_FIELDS)}
            logs.write("train", dict(
                **counts, **rates, noop_frames=stats.noop_frames, epsilon=epsilon,
                decisions_since_target_copy=stats.decisions - stats.last_copy, loss=stats.loss,
                mean_batch_maxq=stats.batch_maxq, terminated_games=stats.terminated_games,
                truncated_games=stats.truncated_games, life_losses=stats.life_losses,
                resume_resets=stats.resume_resets, train_seconds=stats.train_seconds,
            ))
            previous_counts, previous_seconds = counts, stats.train_seconds

        if not stop and args.eval_every and stats.decisions % args.eval_every == 0:
            periodic_evaluation()
        if (not stop and args.checkpoint_every and stats.decisions % args.checkpoint_every == 0
                and stats.decisions < args.total_steps):
            checkpoint()

    # Publish a recoverable training state before running endpoint evaluations.
    checkpoint()
    if not stop and args.final_eval_episodes:
        before = len(history)
        run_final_evaluations(args, stats, online, target, best, history, run_eval, stop)
        if len(history) != before:
            checkpoint()

    save_torch(directory / "q_last.pt", online.state_dict())
    if best is not None:
        save_torch(directory / "q_best.pt", best["online"])
    save_json(directory / "status.json", dict(
        **stats.counters(), requested_horizon=args.total_steps, train_seconds=stats.train_seconds,
        eval_seconds=stats.eval_seconds, train_noop_frames=stats.noop_frames, resume_resets=stats.resume_resets,
        environment_resume=launch["environment_resume"], interrupted=bool(stop),
        best_periodic_decisions=best["decisions"] if best else None,
    ))
    print(f"{stats.decisions:,} decisions, {stats.emulator_frames:,} emulator frames, "
          f"{stats.gradient_updates:,} updates -> {directory}", flush=True)
    return 128 + stop[0] if stop else 0


def run_final_evaluations(args, stats, online, target, best, history, run_eval, stop):
    complete = {(row["phase"], row["policy"]) for row in history if row["decisions"] == stats.decisions}
    candidates = [("final", online, target, stats.decisions)]
    if best is not None and best["decisions"] != stats.decisions:
        q_best, tq_best = deepcopy(online), deepcopy(target)
        q_best.load_state_dict(best["online"])
        tq_best.load_state_dict(best["target"])
        candidates.append(("final_best", q_best, tq_best, best["decisions"]))
    policies = ("paper", "greedy") if args.final_policies == "both" else (args.final_policies,)
    for phase, q, tq, selected_at in candidates:
        for policy in policies:
            if not stop and (phase, policy) not in complete:
                run_eval(q, tq, phase, policy, selected_at, args.final_eval_episodes, 0)


if __name__ == "__main__":
    try:
        sys.exit(train(get_args()))
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"Atari run failed: {error}")

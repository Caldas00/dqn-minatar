"""Frozen-checkpoint Asterix first-action probe. All CLI commands run from the checkout."""
import argparse
import base64
import gzip
import hashlib
import itertools
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dqn_minatar import MinAtarQ, make_env, obs_of
from atari_logging import atomic_write, run_lock, save_json

ALGOS = ("dqn", "double")
BUDGETS = {"full": (32, 16), "reduced": (16, 8)}
CAP = 1000
GAMMA = 0.99
RUN_ROOT = 20261215
BENCH_ROOT = 20261216


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_dir(seed, algo):
    return ROOT / "MODELS/runs_paper_asterix" / f"minatar_asterix_{algo}_s{seed}"


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")


def manifest(device, budget, benchmark):
    hashes = {}
    reference = None
    for seed, algo in itertools.product(range(6), ALGOS):
        folder = model_dir(seed, algo)
        cfg = json.loads((folder / "config.json").read_text())["args"]
        expected = dict(seed=seed, algo=algo, game="asterix", net="paper", total_steps=5_000_000,
                        gamma=GAMMA, sticky=0.1, no_ramping=False, full_actions=True,
                        eval_max_steps=5000, target_update=4000, lr=0.00025, train_freq=4, batch_size=32)
        if any(cfg[k] != v for k, v in expected.items()) or cfg.get("reward_noise", 0) != 0:
            raise ValueError(f"Unexpected config in {folder}")
        shared = {k: v for k, v in cfg.items() if k not in ("seed", "algo")}
        if reference is not None and shared != reference:
            raise ValueError(f"Configs differ in {folder}")
        reference = shared
        for name in ("q_last.pt", "config.json"):
            path = folder / name
            hashes[str(path.relative_to(ROOT).as_posix())] = sha(path)
    for path in [Path(__file__), *(ROOT / "src").glob("*.py")]:
        hashes[str(path.relative_to(ROOT).as_posix())] = sha(path)
    return dict(device=device, budget=budget, benchmark=benchmark, root=BENCH_ROOT if benchmark else RUN_ROOT,
                states_per_source=BUDGETS[budget][0], replicates=BUDGETS[budget][1], cap=CAP, gamma=GAMMA,
                hashes=hashes, python=sys.version, platform=platform.platform(), machine=platform.node(),
                packages={k: version(k) for k in ("torch", "numpy", "minatar", "scipy", "gymnasium", "ale-py")},
                gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def models(seed, device):
    nets = []
    for algo in ALGOS:
        net = MinAtarQ(4, 6, "paper").eval()
        net.load_state_dict(torch.load(model_dir(seed, algo) / "q_last.pt", weights_only=True, map_location="cpu"))
        nets.append(net.to(device))
    return nets


def stream(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def scores(net, envs, device):
    batch = np.stack([obs_of(env) for env in envs])
    return net(torch.from_numpy(batch).to(device)).cpu().numpy()


def sample_state(net, key, device):
    episode_seed, sampling_seed = (stream(*key, i) for i in (0, 1))
    env, _ = make_env("asterix", episode_seed, SimpleNamespace(sticky=0.1, no_ramping=False, full_actions=True))
    rng = np.random.default_rng(sampling_seed)
    actions, rewards = [], []
    for t in range(5000):
        # Reservoir sampling gives each pre-action state in this episode equal probability.
        if rng.integers(t + 1) == 0:
            snapshot = pickle.dumps(env, protocol=5)
            selected = t
        action = int(scores(net, [env], device)[0].argmax())
        reward, done = env.act(action)
        actions.append(action)
        rewards.append(int(reward))
        if done:
            break
    return snapshot, dict(t=selected, actions=actions, rewards=rewards, terminal=bool(done),
                          episode_seed=episode_seed, sampling_seed=sampling_seed)


def restore(snapshot, future_seed):
    env = pickle.loads(snapshot)  # Only locally produced, trusted snapshots.
    env.seed(future_seed)
    return env


def branches(snapshot, proposed, future_seeds, net, device, cap=CAP):
    # One trajectory per unique forced action and replicate under this continuation.
    envs, records = [], []
    for action, rs in itertools.product(dict.fromkeys(proposed), future_seeds):
        envs.append(restore(snapshot, rs))
        records.append(dict(first=action, seed=rs, actions=[], rewards=[], discounted=0., terminal=False))
    active = list(range(len(envs)))
    for t in range(cap):
        if not active:
            break
        choices = ([records[i]["first"] for i in active] if t == 0 else
                   scores(net, [envs[i] for i in active], device).argmax(axis=1))
        remaining = []
        for i, a in zip(active, choices):
            r, terminal = envs[i].act(int(a))
            row = records[i]
            row["actions"].append(int(a))
            row["rewards"].append(int(r))
            row["discounted"] += GAMMA ** t * r
            row["terminal"] = bool(terminal)
            if not terminal:
                remaining.append(i)
        active = remaining
    return records


def measure(nets, key, reps, device):
    root, seed, source, episode = key
    snapshot, trajectory = sample_state(nets[source], key, device)
    q = [scores(net, [pickle.loads(snapshot)], device)[0].tolist() for net in nets]
    proposed = [int(np.argmax(v)) for v in q]
    futures = [stream(*key, 2, r) for r in range(reps)]
    return dict(key=key, snapshot=base64.b64encode(snapshot).decode(), source_episode=trajectory, q=q,
                proposed=proposed, futures=futures, branches=[
                    branches(snapshot, proposed, futures, net, device) for net in nets])


def read_record(path, key, reps):
    row = json.loads(gzip.decompress(path.read_bytes()))
    if row["key"] != list(key) or len(set(row["futures"])) != reps:
        raise ValueError(f"Wrong record identity: {path}")
    expected = set(itertools.product(row["proposed"], row["futures"]))
    if len(row["branches"]) != 2 or any(
        len(group) != len(expected) or {(r["first"], r["seed"]) for r in group} != expected
        for group in row["branches"]
    ):
        raise ValueError(f"Incomplete branches: {path}")
    return row


def record_path(directory, seed, source, episode):
    return directory / f"s{seed}_{ALGOS[source]}_{episode:03}.json.gz"


@torch.inference_mode()
def worker(job):
    directory, seed, device, root, n, reps = job
    configure(device)
    nets = models(seed, device)
    count = capped = total = 0
    memory = psutil.Process()
    peak = 0
    for episode, source in itertools.product(range(n), range(2)):
        key = (root, seed, source, episode)
        path = record_path(directory, seed, source, episode)
        if path.exists():
            row = read_record(path, key, reps)
        else:
            row = measure(nets, key, reps, device)
            data = gzip.compress(json.dumps(row, separators=(",", ":")).encode(), compresslevel=3, mtime=0)
            atomic_write(path, lambda tmp: tmp.write_bytes(data))
        for group in row["branches"]:
            capped += sum(not r["terminal"] for r in group)
            total += len(group)
        count += 1
        mem = memory.memory_info()
        peak = max(peak, getattr(mem, "peak_wset", mem.rss))
    return dict(states=count, caps=capped, trajectories=total, worker_peak_bytes=peak)


def evaluate(args):
    benchmark = args.command == "benchmark"
    directory = args.out / (f"benchmark-{args.device}-{args.budget}" if benchmark else "production")
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        settings = manifest(args.device, args.budget, benchmark)
        path = directory / "manifest.json"
        if path.exists():
            if not args.resume or json.loads(path.read_text()) != settings:
                raise ValueError("Existing output requires --resume and identical manifest")
        else:
            if any(directory.glob("*.json.gz")):
                raise ValueError("Orphaned records without manifest")
            save_json(path, settings)
        n, reps = BUDGETS[args.budget]
        seeds = range(2 if benchmark else 6)
        jobs = [(directory, s, args.device, settings["root"], 4 if benchmark else n, reps) for s in seeds]
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(worker, jobs))
        elapsed = time.perf_counter() - started
        result = dict(elapsed_seconds=elapsed, workers=args.workers, jobs=results,
                      states_per_hour=3600 * sum(r["states"] for r in results) / elapsed,
                      resumed=args.resume)
        # Keep prior timing evidence even when resuming.
        save_json(directory / f"timing-{time.time_ns()}.json", result)
        print(json.dumps(result), flush=True)


@torch.inference_mode()
def verify(device):
    configure(device)
    manifest(device, "full", False)
    for seed in range(6):
        nets = models(seed, device)
        env, _ = make_env("asterix", 901 + seed, SimpleNamespace(sticky=.1, no_ramping=False, full_actions=True))
        states = []
        for i in range(18):
            states.append(pickle.loads(pickle.dumps(env)))
            if env.act(i % 6)[1]:
                env.reset()
        for net in nets:
            single = np.concatenate([scores(net, [e], device) for e in states])
            batch = scores(net, states, device)
            np.testing.assert_allclose(single, batch, rtol=2e-5, atol=1e-5)
            np.testing.assert_array_equal(single.argmax(1), batch.argmax(1))
    print(f"Verified 12 configs/weights and batched greedy inference on {device}.", flush=True)


def summarize(args):
    from scipy import stats
    directory = args.out / "production"
    meta = json.loads((directory / "manifest.json").read_text())
    n, reps = BUDGETS[meta["budget"]]
    result = []
    for seed in range(6):
        values = []
        for episode, source in itertools.product(range(n), range(2)):
            row = read_record(record_path(directory, seed, source, episode), (RUN_ROOT, seed, source, episode), reps)
            a, b = row["proposed"]
            gap, bias = [], []
            for c, group in enumerate(row["branches"]):
                returns = {act: np.mean([r["discounted"] for r in group if r["first"] == act])
                           for act in (a, b)}
                gap.append(returns[b] - returns[a])
                own = row["proposed"][c]
                bias.append(row["q"][c][own] - returns[own])
            values.append([source, a != b, {a,b} == {0,5}, *gap, *bias])
        sources, disagree, noop, g0, g1, b0, b1 = np.array(values).T
        gap = (g0 + g1) / 2
        result.append(dict(seed=seed, advantage=gap.mean(), by_continuation=[g0.mean(),g1.mean()],
                           by_state_source=[gap[sources == s].mean() for s in range(2)],
                           disagreement=disagree.mean(), noop_fire_only=noop.mean(),
                           advantage_on_disagreement=gap[disagree > 0].mean() if disagree.any() else None,
                           signed_bias=[b0.mean(), b1.mean()]))
    x = np.array([r["advantage"] for r in result])
    delta = stats.t.ppf(.975, 5) * stats.sem(x)
    permutations = np.array(list(itertools.product([-1, 1], repeat=6))) @ x / 6
    summary = dict(pairs=result, primary_mean=x.mean(), ci95=[x.mean()-delta,x.mean()+delta],
                   exact_signflip_p=float(np.mean(abs(permutations) >= abs(x.mean())-1e-12)))
    save_json(directory / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "benchmark", "run", "summarize"))
    parser.add_argument("--budget", choices=BUDGETS, default="full")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=2, choices=range(1,7))
    parser.add_argument("--out", type=Path, default=ROOT / "action_probe_results")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.device)
    elif args.command == "summarize":
        summarize(args)
    else:
        evaluate(args)

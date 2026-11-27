"""DQN and Double DQN on MinAtar (E2 of the group plan).

Same algorithm code as dqn.py (td_target, bias measurement): --algo dqn and --algo double
differ ONLY in the TD target. What changes is the environment and the network.

Network (--net paper, default): same size as the Double DQN paper's (~1.67M parameters, 3 conv layers
32/64/64 + 512 units). --net minatar gives the small MinAtar-paper network (~0.13M).
Defaults = MinAtar's official DQN (examples/dqn.py: all 6 actions, buffer 100k, target copy every
1,000 updates, epsilon 1 -> 0.1 over 100k frames, replay start 5,000, 5M frames, sticky actions 0.1,
RMSProp lr 2.5e-4), except: one update every 4 steps (as in the Double DQN paper; target copy every
4,000 steps keeps 1,000 updates between copies) and the paper-sized network.

Output (<out>/minatar_<game>_<algo>_s<seed>/): config.json, train.csv, episodes.csv, eval.csv
(eval.csv: score, mean max_a Q over visited states, true discounted return from the same states,
and bias = Q estimate - true return), q_last.pt, q_best.pt (network with the best periodic evaluation
score, as the paper keeps), final.json (last and best network, each on 100 new episodes).

    python3 src/dqn_minatar.py --game asterix --algo double --seed 0 --device mps --out runs_paper
"""
import argparse
import collections
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minatar import Environment

import dqn  # td_target, discounted_returns, CsvLog, git_commit

GAMES = ["asterix", "breakout", "freeway", "seaquest", "space_invaders"]


# ----------------------------------------------------------------------------- env
def make_env(game, seed, args):
    env = Environment(game, sticky_action_prob=args.sticky, difficulty_ramping=not args.no_ramping)
    env.seed(seed)
    env.reset()
    actions = list(range(env.num_actions())) if args.full_actions else list(env.minimal_action_set())
    return env, actions


def obs_of(env):
    """(10,10,C) bool grid -> (C,10,10) uint8"""
    return np.ascontiguousarray(env.state().transpose(2, 0, 1)).astype(np.uint8)


# ----------------------------------------------------------------------------- network
class MinAtarQ(nn.Module):
    """net="paper" (default): same size as the Double DQN paper's network (~1.67M params vs 1.69M).
    Same 3 conv layers with 32/64/64 filters and the same 3136 -> 512 -> actions head as the Nature CNN;
    only the kernels differ, because the input is 10x10 instead of 84x84 (4x4 stride 1 gives 7x7, the
    two 3x3 convs keep 7x7 with padding, so the flatten size is 7*7*64 = 3136, as in the paper).
    net="minatar": the tiny network of the MinAtar paper (conv 16 3x3 -> 128 units, ~0.13M params)."""

    def __init__(self, in_channels, n_actions, net="paper"):
        super().__init__()
        if net == "paper":
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, 32, 4, stride=1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=1, padding=1), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.ReLU(),
                nn.Flatten(),
                nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
                nn.Linear(512, n_actions),
            )
        else:
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, 16, 3, stride=1), nn.ReLU(),
                nn.Flatten(),
                nn.Linear(16 * 8 * 8, 128), nn.ReLU(),
                nn.Linear(128, n_actions),
            )

    def forward(self, x):
        return self.net(x.float())


# ----------------------------------------------------------------------------- replay
class Replay:
    """Plain buffer: a MinAtar state is only C*100 bytes, so no frame trick is needed."""

    def __init__(self, capacity, shape):
        self.N, self.n = capacity, 0
        self.s = np.zeros((capacity, *shape), np.uint8)
        self.s2 = np.zeros((capacity, *shape), np.uint8)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.d = np.zeros(capacity, np.float32)

    def add(self, s, a, r, s2, d):
        i = self.n % self.N
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.n += 1

    def sample(self, batch, rng):
        idx = rng.integers(0, min(self.n, self.N), size=batch)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(q, args, device, n_episodes, seed):
    """Full episodes with eps=eval_eps. bias = mean max_a Q(s,a) - mean discounted return from s.
    The last 500 steps of time-capped episodes are dropped (gamma^500 ~ 0.007)."""
    env, actions = make_env(args.game, seed, args)
    rng = np.random.default_rng(seed)
    scores, all_q, all_g = [], [], []
    for _ in range(n_episodes):
        env.reset()
        qs, rews, score, term = [], [], 0.0, False
        for _t in range(args.eval_max_steps):
            qv = q(torch.as_tensor(obs_of(env), device=device).unsqueeze(0))[0]
            qs.append(qv.max().item())
            a = int(rng.integers(len(actions))) if rng.random() < args.eval_eps else int(qv.argmax())
            r, term = env.act(actions[a])
            rews.append(float(r))
            score += r
            if term:
                break
        keep = len(qs) if term else max(len(qs) - 500, 0)
        g = dqn.discounted_returns(rews, [False] * len(rews), args.gamma, False)
        all_q += qs[:keep]
        all_g += list(g[:keep])
        scores.append(score)
    mq = float(np.mean(all_q)) if all_q else float("nan")
    mg = float(np.mean(all_g)) if all_g else float("nan")
    return dict(n_episodes=n_episodes, mean_score=float(np.mean(scores)), mean_maxq=mq,
                mean_return=mg, bias=mq - mg, n_states=len(all_q))


# ----------------------------------------------------------------------------- training
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", choices=GAMES, required=True)
    p.add_argument("--algo", choices=["dqn", "double"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total_steps", type=int, default=5_000_000, help="MinAtar has no frame skip: steps = frames")
    p.add_argument("--buffer_size", type=int, default=100_000)
    p.add_argument("--learning_starts", type=int, default=5_000)
    p.add_argument("--train_freq", type=int, default=4, help="update every 4 steps, as in the Double DQN paper")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--target_update", type=int, default=4_000,
                   help="in steps; 4,000 steps = 1,000 updates, as in MinAtar's DQN")
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.1)
    p.add_argument("--eps_decay_steps", type=int, default=100_000)
    p.add_argument("--net", choices=["paper", "minatar"], default="paper",
                   help="paper: ~1.67M params like the Double DQN paper; minatar: the small MinAtar-paper net")
    p.add_argument("--sticky", type=float, default=0.1)
    p.add_argument("--reward_noise", type=float, default=0.0,
                   help="std of zero-mean Gaussian noise added to the rewards the agent LEARNS from (scores and "
                        "evaluations use the true rewards); more noise -> more overestimation")
    p.add_argument("--no_ramping", action="store_true", help="turn difficulty ramping off")
    p.add_argument("--full_actions", dest="full_actions", action="store_true", help="all 6 actions (default, as MinAtar's DQN)")
    p.add_argument("--minimal_actions", dest="full_actions", action="store_false",
                   help="only the game's minimal action set (used by the first Breakout pilot)")
    p.set_defaults(full_actions=True)
    p.add_argument("--train_max_steps", type=int, default=10_000, help="time cap per training episode")
    p.add_argument("--eval_every", type=int, default=50_000)
    p.add_argument("--eval_episodes", type=int, default=10)
    p.add_argument("--final_eval_episodes", type=int, default=100)
    p.add_argument("--eval_eps", type=float, default=0.05)
    p.add_argument("--eval_max_steps", type=int, default=5_000)
    p.add_argument("--ckpt_every", type=int, default=100_000, help="save a checkpoint (to resume) every N steps")
    p.add_argument("--print_every", type=int, default=25_000, help="progress line every N steps")
    p.add_argument("--log_every", type=int, default=1_000)
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cpu", help="the network is tiny: cpu is usually fastest")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads (1 lets you run many runs in parallel)")
    return p.parse_args(argv)


class Csv:
    """CSV log that can resume: rows from steps after the checkpoint are dropped, then new rows are appended."""

    def __init__(self, path, fields, keep_upto=None):
        rows = []
        if keep_upto is not None and os.path.exists(path):
            with open(path, newline="") as f:
                rows = [r for r in csv.DictReader(f) if int(float(r["step"])) <= keep_upto]
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields)
        self.w.writeheader()
        self.w.writerows(rows)
        self.f.flush()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()


# keys that may differ between the original run and a resumed one
_FREE_KEYS = {"total_steps", "device", "threads", "out", "ckpt_every", "log_every", "print_every", "eval_every",
              "eval_episodes", "final_eval_episodes"}


def save_ckpt(path, state):
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)  # a crash while saving never corrupts the previous checkpoint


def train(args):
    torch.set_num_threads(args.threads)
    device = args.device
    name = f"minatar_{args.game}_{args.algo}_s{args.seed}"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    ckpt_path, done_path = os.path.join(out, "ckpt.pt"), os.path.join(out, "done")
    if os.path.exists(done_path):
        print(f"{name}: already finished ({out}). Nothing to do.")
        return

    env, actions = make_env(args.game, args.seed, args)
    shape = obs_of(env).shape
    cfg_path = os.path.join(out, "config.json")
    resume = os.path.exists(ckpt_path)
    if resume:
        old = json.load(open(cfg_path))["args"]
        old.setdefault("reward_noise", 0.0)  # runs started before this option existed had no noise
        diff = {k: (old.get(k), v) for k, v in vars(args).items() if k not in _FREE_KEYS and old.get(k) != v}
        if diff:
            raise SystemExit(f"{name}: settings differ from the run being resumed (old, new): {diff}\n"
                             f"Use the original settings, or delete {out} to start over.")
    else:
        torch.manual_seed(args.seed)  # same seed => same initial network for dqn and double
    rng = np.random.default_rng(args.seed)
    noise_rng = np.random.default_rng([args.seed, 1])  # separate stream: with reward_noise 0 nothing changes

    q = MinAtarQ(shape[0], len(actions), args.net).to(device)
    tq = MinAtarQ(shape[0], len(actions), args.net).to(device)
    tq.load_state_dict(q.state_dict())
    opt = torch.optim.RMSprop(q.parameters(), lr=args.lr, alpha=0.95, eps=0.01, centered=True)
    rb = Replay(args.buffer_size, shape)
    start, elapsed = 0, 0.0
    env.reset()
    s = obs_of(env)
    ep_ret, ep_len, last_copy, loss_val, bq = 0.0, 0, 0, float("nan"), float("nan")
    best_path = os.path.join(out, "q_best.pt")
    best = dict(score=-float("inf"), step=None, q=None)  # best periodic evaluation (the paper keeps the best policy)

    if resume:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        q.load_state_dict(ck["q"])
        tq.load_state_dict(ck["tq"])
        opt.load_state_dict(ck["opt"])
        for k in ("s", "s2", "a", "r", "d"):
            getattr(rb, k)[: len(ck["rb"][k])] = ck["rb"][k]
        rb.n = ck["rb"]["n"]
        rng.bit_generator.state = ck["rng"]
        if "noise_rng" in ck:
            noise_rng.bit_generator.state = ck["noise_rng"]
        env = pickle.loads(ck["env"])
        s, ep_ret, ep_len = ck["s"], ck["ep_ret"], ck["ep_len"]
        last_copy, loss_val, bq = ck["last_copy"], ck["loss_val"], ck["bq"]
        start, elapsed = ck["step"] + 1, ck["elapsed"]
        if ck.get("best_q") is not None:
            best.update(score=ck["best_score"], step=ck["best_step"], q=ck["best_q"])
            torch.save(best["q"], best_path)  # undo any q_best.pt saved after this checkpoint
        print(f"{name}: resuming from step {start}", flush=True)
    else:
        with open(cfg_path, "w") as f:
            json.dump(dict(args=vars(args), device=device, git_commit=dqn.git_commit(), python=sys.version,
                           torch=torch.__version__), f, indent=2)

    keep = start - 1 if resume else None
    train_log = Csv(os.path.join(out, "train.csv"),
                    ["step", "epsilon", "steps_since_copy", "mean_batch_maxq", "loss", "sps"], keep)
    ep_log = Csv(os.path.join(out, "episodes.csv"), ["step", "score", "length"], keep)
    eval_log = Csv(os.path.join(out, "eval.csv"),
                   ["step", "n_episodes", "mean_score", "mean_maxq", "mean_return", "bias", "n_states"], keep)

    def run_eval(step, n, periodic=True):
        res = evaluate(q, args, device, n, seed=10_000 + args.seed)
        eval_log.write(dict(step=step, **res))
        print(f"[{name} eval @ {step}] score {res['mean_score']:.1f}  maxQ {res['mean_maxq']:.3f}  "
              f"return {res['mean_return']:.3f}  bias {res['bias']:+.3f}", flush=True)
        if periodic and res["mean_score"] > best["score"]:
            best.update(score=res["mean_score"], step=step,
                        q={k: v.detach().cpu().clone() for k, v in q.state_dict().items()})
            torch.save(best["q"], best_path)

    def checkpoint(step):
        n = min(rb.n, rb.N)
        save_ckpt(ckpt_path, dict(
            step=step, q=q.state_dict(), tq=tq.state_dict(), opt=opt.state_dict(),
            rb=dict(n=rb.n, **{k: getattr(rb, k)[:n] for k in ("s", "s2", "a", "r", "d")}),
            rng=rng.bit_generator.state, noise_rng=noise_rng.bit_generator.state, env=pickle.dumps(env), s=s, ep_ret=ep_ret, ep_len=ep_len,
            last_copy=last_copy, loss_val=loss_val, bq=bq, elapsed=elapsed + time.time() - t0,
            best_score=best["score"], best_step=best["step"], best_q=best["q"]))

    recent = collections.deque(maxlen=20)  # scores of the last 20 training episodes
    n_params = sum(p.numel() for p in q.parameters())
    print(f"[{name}] START  device={device}  net={args.net} ({n_params / 1e6:.2f}M params)  "
          f"steps {start:,} -> {args.total_steps:,}  actions={len(actions)}  checkpoint every {args.ckpt_every:,}", flush=True)
    t0 = time.time()
    for step in range(start, args.total_steps):
        eps = args.eps_start + min(step / args.eps_decay_steps, 1.0) * (args.eps_end - args.eps_start)
        if rng.random() < eps:
            a = int(rng.integers(len(actions)))
        else:
            with torch.no_grad():
                a = int(q(torch.as_tensor(s, device=device).unsqueeze(0)).argmax())
        r, term = env.act(actions[a])
        s2 = obs_of(env)
        r_learn = float(r) + (noise_rng.normal(0.0, args.reward_noise) if args.reward_noise > 0 else 0.0)
        rb.add(s, a, r_learn, s2, float(term))  # a time-capped episode is not terminal
        ep_ret, ep_len = ep_ret + r, ep_len + 1
        if term or ep_len >= args.train_max_steps:
            ep_log.write(dict(step=step, score=ep_ret, length=ep_len))
            recent.append(ep_ret)
            env.reset()
            s2 = obs_of(env)
            ep_ret, ep_len = 0.0, 0
        s = s2

        if step >= args.learning_starts and step % args.train_freq == 0:
            bs, ba, br, bs2, bd = rb.sample(args.batch_size, rng)
            bs, bs2 = (torch.as_tensor(x, device=device) for x in (bs, bs2))
            ba, br, bd = (torch.as_tensor(x, device=device) for x in (ba, br, bd))
            with torch.no_grad():
                y = dqn.td_target(args.algo, q(bs2), tq(bs2), br, bd, args.gamma)
            qs = q(bs)
            loss = F.smooth_l1_loss(qs.gather(1, ba[:, None]).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val, bq = loss.item(), qs.max(1).values.mean().item()

        if step >= args.learning_starts and step % args.target_update == 0:
            tq.load_state_dict(q.state_dict())
            last_copy = step

        if step % args.log_every == 0:
            train_log.write(dict(step=step, epsilon=round(eps, 4), steps_since_copy=step - last_copy,
                                 mean_batch_maxq=bq, loss=loss_val,
                                 sps=round((step + 1 - start) / (time.time() - t0), 1)))
        if step == args.learning_starts:
            print(f"[{name}] replay buffer filled, learning starts", flush=True)
        if step > start and step % args.print_every == 0:
            sps = (step - start) / (time.time() - t0)
            eta_h = (args.total_steps - step) / sps / 3600
            print(f"[{name}] {step:>9,}/{args.total_steps:,} ({100 * step / args.total_steps:4.1f}%)  {sps:5.0f} sps  "
                  f"ETA {eta_h:4.1f} h  eps {eps:.2f}  last-20 train score "
                  f"{np.mean(recent) if recent else float('nan'):.1f}  batch maxQ {bq:.2f}", flush=True)
        if step > 0 and step % args.eval_every == 0:
            run_eval(step, args.eval_episodes)
        if step > 0 and step % args.ckpt_every == 0:
            checkpoint(step)  # last thing in the iteration: everything up to `step` is logged

    run_eval(args.total_steps, args.final_eval_episodes, periodic=False)
    torch.save(q.state_dict(), os.path.join(out, "q_last.pt"))

    # final.json: last and best network, each scored on 100 NEW episodes (another env seed), so the best one
    # is not judged on the same episodes it was selected on
    fresh = 20_000 + args.seed
    final = dict(last=dict(step=args.total_steps, **evaluate(q, args, device, args.final_eval_episodes, fresh)))
    if best["q"] is not None:
        qb = MinAtarQ(shape[0], len(actions), args.net).to(device)
        qb.load_state_dict(best["q"])
        final["best"] = dict(step=best["step"], selection_score=best["score"],
                             **evaluate(qb, args, device, args.final_eval_episodes, fresh))
    with open(os.path.join(out, "final.json"), "w") as f:
        json.dump(final, f, indent=2)
    for k, r in final.items():
        print(f"[{name} final {k} (step {r['step']})] score {r['mean_score']:.1f}  maxQ {r['mean_maxq']:.3f}  "
              f"return {r['mean_return']:.3f}  bias {r['bias']:+.3f}", flush=True)
    open(done_path, "w").write(f"finished in {elapsed + time.time() - t0:.0f}s of training\n")
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)  # big (replay buffer) and no longer needed
    print(f"done -> {out}")


if __name__ == "__main__":
    train(get_args())

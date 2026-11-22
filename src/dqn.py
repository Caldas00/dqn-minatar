"""DQN and Double DQN on Atari (Breakout by default).

Code base for our reproducibility study of van Hasselt, Guez & Silver (2016),
"Deep Reinforcement Learning with Double Q-learning".

The ONLY difference between --algo dqn and --algo double is the TD target
(see `td_target`). Everything else is shared so that comparisons are fair.

Defaults follow the group plan (Mnih et al. 2015 settings), not CleanRL's:
RMSProp, lr 2.5e-4, gamma 0.99, batch 32, update every 4 steps, target copy every
10,000 agent steps, Huber loss, reward clipping, 1M replay buffer.

Besides training it logs what the project needs:
  * eval.csv    : mean max_a Q over visited states vs the discounted true return
                  from the same states (= the overestimation bias), per evaluation
  * train.csv   : batch max-Q together with steps_since_last_target_copy
  * episodes.csv: training episode scores
  * config.json : all arguments, library versions, git commit
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

gym.register_envs(ale_py)

PRESETS = {
    # the paper's "tuned" Double DQN (Table 2): target every 30k steps, smaller epsilon,
    # one shared output bias. Used to give DQN the same tuning (claim C).
    "tuned": dict(target_update=30_000, eps_end=0.01, eval_eps=0.001, shared_bias=True),
}


# ----------------------------------------------------------------------------- env
class LifeFire(gym.Wrapper):
    """Press FIRE after reset and after every lost life (Breakout needs it to launch the ball).

    Adds info["life_lost"] = True on the step where a life was lost (includes game over).
    The wrapped env is NOT reset on life loss; only on real game over.
    """

    def __init__(self, env):
        super().__init__(env)
        meanings = env.unwrapped.get_action_meanings()
        self.fire = meanings.index("FIRE") if "FIRE" in meanings else None
        self.lives = 0

    def _lives(self):
        return self.env.unwrapped.ale.lives()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.fire is not None:
            obs, _, term, trunc, info = self.env.step(self.fire)
            if term or trunc:
                obs, info = self.env.reset()
        self.lives = self._lives()
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        lives = self._lives()
        life_lost = lives < self.lives
        self.lives = lives
        if life_lost and not (term or trunc) and self.fire is not None:
            obs, r2, term, trunc, info = self.env.step(self.fire)
            reward += r2
            self.lives = self._lives()
        info["life_lost"] = life_lost
        return obs, reward, term, trunc, info


def make_env(env_id, seed, max_frames, stack=4):
    env = gym.make(env_id, max_episode_steps=max_frames)
    env = gym.wrappers.AtariPreprocessing(
        env, noop_max=30, frame_skip=4, screen_size=84, terminal_on_life_loss=False, grayscale_obs=True
    )
    env = LifeFire(env)
    env = gym.wrappers.FrameStackObservation(env, stack)
    env.action_space.seed(seed)
    return env


# ----------------------------------------------------------------------------- network
class QNet(nn.Module):
    """Nature-DQN network (~1.7M parameters for 4 actions). Input: 4x84x84 uint8."""

    def __init__(self, n_actions, shared_bias=False):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512), nn.ReLU(),
        )
        self.out = nn.Linear(512, n_actions, bias=not shared_bias)
        # "one shared output bias" (paper's tuned variant): a single scalar added to all actions
        self.shared_bias = nn.Parameter(torch.zeros(1)) if shared_bias else None

    def forward(self, x):
        q = self.out(self.body(x.float() / 255.0))
        return q + self.shared_bias if self.shared_bias is not None else q


# ----------------------------------------------------------------------------- the algorithms
def td_target(algo, q_online_next, q_target_next, rewards, dones, gamma):
    """The single place where DQN and Double DQN differ.

    dqn   : y = r + gamma * max_a' Q_target(s', a')
    double: y = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))
    """
    if algo == "dqn":
        nxt = q_target_next.max(dim=1).values
    elif algo == "double":
        best = q_online_next.argmax(dim=1, keepdim=True)
        nxt = q_target_next.gather(1, best).squeeze(1)
    else:
        raise ValueError(algo)
    return rewards + gamma * (1.0 - dones) * nxt


# ----------------------------------------------------------------------------- replay buffer
class FrameReplay:
    """Replay buffer that stores every 84x84 frame once (~7 GB for 1M steps) instead of
    stacked observations (28 GB). States are rebuilt from the last 4 frames; at the start
    of a real episode the first frame is repeated, exactly like FrameStackObservation."""

    def __init__(self, capacity, stack=4):
        self.N, self.S = capacity, stack
        self.frames = np.zeros((capacity, 84, 84), np.uint8)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.dones = np.zeros(capacity, np.float32)
        self.ep_start = np.zeros(capacity, np.int64)  # absolute index of the episode's first step
        self.n = 0  # absolute number of steps stored
        self._cur_start = 0

    def add(self, frame, action, reward, done, new_episode):
        """Store step t: newest frame of s_t, a_t, r_t, done_t. s_{t+1} arrives with the next add."""
        i = self.n % self.N
        if new_episode:
            self._cur_start = self.n
        self.frames[i], self.actions[i], self.rewards[i], self.dones[i] = frame, action, reward, done
        self.ep_start[i] = self._cur_start
        self.n += 1

    def _stack(self, idx):
        offs = np.arange(-(self.S - 1), 1)
        ids = idx[:, None] + offs[None, :]
        ids = np.maximum(ids, self.ep_start[idx % self.N][:, None])
        return self.frames[ids % self.N]

    def sample(self, batch, rng):
        lo = max(0, self.n - self.N) + (self.S - 1 if self.n > self.N else 0)
        hi = self.n - 2  # need s_{t+1} stored too
        idx = rng.integers(lo, hi + 1, size=batch)
        j = idx % self.N
        return self._stack(idx), self.actions[j], self.rewards[j], self._stack(idx + 1), self.dones[j]

    def __len__(self):
        return min(self.n, self.N)


# ----------------------------------------------------------------------------- evaluation
def discounted_returns(rewards, life_lost, gamma, cut_at_life):
    """Discounted return-to-go for each step. If cut_at_life, the return stops at the end of the
    current life (what Q is trained on, since life loss is terminal in training)."""
    G, out = 0.0, np.zeros(len(rewards))
    for t in reversed(range(len(rewards))):
        if cut_at_life and life_lost[t]:
            G = 0.0
        G = rewards[t] + gamma * G
        out[t] = G
    return out


@torch.no_grad()
def evaluate(qnet, args, device, n_episodes, seed):
    """Run full games (all lives, no-op starts, eps=eval_eps). Returns score and bias statistics.

    bias = mean over visited states of max_a Q(s,a) minus the true discounted return from that state
    (clipped rewards, gamma per agent step). Last 500 steps of time-capped episodes are dropped so
    truncation does not bias the true return (gamma^500 ~ 0.007).
    """
    env = make_env(args.env, seed, args.eval_max_frames)
    rng = np.random.default_rng(seed)
    scores, all_q, all_g_life, all_g_game = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        qs, rews, lost, score = [], [], [], 0.0
        while True:
            q = qnet(torch.as_tensor(np.asarray(obs), device=device).unsqueeze(0))[0]
            qs.append(q.max().item())
            a = int(rng.integers(env.action_space.n)) if rng.random() < args.eval_eps else int(q.argmax())
            obs, r, term, trunc, info = env.step(a)
            score += r
            rews.append(float(np.sign(r)))
            lost.append(bool(info["life_lost"]))
            if term or trunc:
                break
        keep = len(qs) - 500 if (trunc and not term) else len(qs)
        keep = max(keep, 0)
        all_q += qs[:keep]
        all_g_life += list(discounted_returns(rews, lost, args.gamma, True)[:keep])
        all_g_game += list(discounted_returns(rews, lost, args.gamma, False)[:keep])
        scores.append(score)
    env.close()
    mq = float(np.mean(all_q)) if all_q else float("nan")
    gl = float(np.mean(all_g_life)) if all_g_life else float("nan")
    gg = float(np.mean(all_g_game)) if all_g_game else float("nan")
    return dict(n_episodes=n_episodes, mean_score=float(np.mean(scores)), mean_maxq=mq,
                mean_return_life=gl, mean_return_game=gg, bias_life=mq - gl, bias_game=mq - gg,
                n_states=len(all_q))


# ----------------------------------------------------------------------------- training
def linear_eps(args, t):
    frac = min(t / args.eps_decay_steps, 1.0)
    return args.eps_start + frac * (args.eps_end - args.eps_start)


class CsvLog:
    def __init__(self, path, fields):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields)
        self.w.writeheader()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
    except Exception:
        return None


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["dqn", "double"], required=True)
    p.add_argument("--env", default="BreakoutNoFrameskip-v4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--preset", choices=list(PRESETS), default=None, help="override with the paper's tuned settings")
    p.add_argument("--total_steps", type=int, default=2_500_000, help="agent steps (4 frames each); 2.5M = 10M frames")
    p.add_argument("--buffer_size", type=int, default=1_000_000)
    p.add_argument("--learning_starts", type=int, default=50_000)
    p.add_argument("--train_freq", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--target_update", type=int, default=10_000, help="agent steps between target copies")
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.1)
    p.add_argument("--eps_decay_steps", type=int, default=250_000)
    p.add_argument("--shared_bias", action="store_true")
    p.add_argument("--train_max_frames", type=int, default=108_000)
    p.add_argument("--eval_every", type=int, default=250_000)
    p.add_argument("--eval_episodes", type=int, default=10)
    p.add_argument("--final_eval_episodes", type=int, default=100)
    p.add_argument("--eval_eps", type=float, default=0.05)
    p.add_argument("--eval_max_frames", type=int, default=18_000)
    p.add_argument("--log_every", type=int, default=1_000)
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    if args.preset:  # the preset wins over the individual defaults
        for k, v in PRESETS[args.preset].items():
            setattr(args, k, v)
    return args


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device

    name = f"{args.env.split('NoFrameskip')[0]}_{args.algo}{'_' + args.preset if args.preset else ''}_s{args.seed}"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(args=vars(args), device=device, git_commit=git_commit(), python=sys.version,
                       torch=torch.__version__, gymnasium=gym.__version__, ale_py=ale_py.__version__), f, indent=2)

    env = make_env(args.env, args.seed, args.train_max_frames)
    n_actions = env.action_space.n
    q, tq = QNet(n_actions, args.shared_bias).to(device), QNet(n_actions, args.shared_bias).to(device)
    tq.load_state_dict(q.state_dict())
    # RMSProp as in Mnih et al. (2015); PyTorch has no exact equivalent of DeepMind's variant, so
    # this is an approximation (centered, eps=0.01). To be checked against the paper line by line.
    opt = torch.optim.RMSprop(q.parameters(), lr=args.lr, alpha=0.95, eps=0.01, centered=True)
    rb = FrameReplay(args.buffer_size)

    train_log = CsvLog(os.path.join(out, "train.csv"),
                       ["step", "epsilon", "steps_since_copy", "mean_batch_maxq", "loss", "sps"])
    ep_log = CsvLog(os.path.join(out, "episodes.csv"), ["step", "score", "length"])
    eval_log = CsvLog(os.path.join(out, "eval.csv"),
                      ["step", "n_episodes", "mean_score", "mean_maxq", "mean_return_life",
                       "mean_return_game", "bias_life", "bias_game", "n_states"])

    def run_eval(step, n):
        res = evaluate(q, args, device, n, seed=10_000 + args.seed)
        eval_log.write(dict(step=step, **res))
        print(f"[eval @ {step}] score {res['mean_score']:.1f}  maxQ {res['mean_maxq']:.3f}  "
              f"return {res['mean_return_life']:.3f}  bias {res['bias_life']:+.3f}", flush=True)

    obs, _ = env.reset(seed=args.seed)
    new_ep, ep_ret, ep_len = True, 0.0, 0
    last_copy, loss_val, bq = 0, float("nan"), float("nan")
    t0 = time.time()
    for step in range(args.total_steps):
        eps = linear_eps(args, step)
        if rng.random() < eps:
            a = int(rng.integers(n_actions))
        else:
            with torch.no_grad():
                a = int(q(torch.as_tensor(np.asarray(obs), device=device).unsqueeze(0)).argmax())
        nobs, r, term, trunc, info = env.step(a)
        # life loss counts as terminal for learning (as in DQN); truncation does not
        rb.add(obs[-1], a, float(np.sign(r)), float(term or info["life_lost"]), new_ep)
        new_ep = False
        ep_ret, ep_len = ep_ret + r, ep_len + 1
        if term or trunc:
            ep_log.write(dict(step=step, score=ep_ret, length=ep_len))
            nobs, _ = env.reset()
            new_ep, ep_ret, ep_len = True, 0.0, 0
        obs = nobs

        if step >= args.learning_starts and step % args.train_freq == 0:
            s, act, rew, s2, d = rb.sample(args.batch_size, rng)
            s, s2 = (torch.as_tensor(x, device=device) for x in (s, s2))
            act, rew, d = (torch.as_tensor(x, device=device) for x in (act, rew, d))
            with torch.no_grad():
                y = td_target(args.algo, q(s2), tq(s2), rew, d, args.gamma)
            qs = q(s)
            loss = F.smooth_l1_loss(qs.gather(1, act[:, None]).squeeze(1), y)  # Huber = error clipping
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
                                 sps=round((step + 1) / (time.time() - t0), 1)))
        if step > 0 and step % args.eval_every == 0:
            run_eval(step, args.eval_episodes)
            torch.save(q.state_dict(), os.path.join(out, "q_last.pt"))

    run_eval(args.total_steps, args.final_eval_episodes)
    torch.save(q.state_dict(), os.path.join(out, "q_last.pt"))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    train(get_args())

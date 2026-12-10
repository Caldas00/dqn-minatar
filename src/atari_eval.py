"""Atari game scores and Monte Carlo calibration on observed trajectories."""

from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from .atari_env import AtariEnv


def clipped_reward(reward):
    return max(-1.0, min(1.0, reward))


def discounted_returns(rewards, life_lost, gamma, cut_at_life):
    value = 0.0
    returns = np.empty(len(rewards))
    for t in reversed(range(len(rewards))):
        if cut_at_life and life_lost[t]:
            value = 0.0
        value = rewards[t] + gamma * value
        returns[t] = value
    return returns


def greedy_action(q, rng):
    return int(rng.choice(np.flatnonzero(q == q.max())))


def calibration(values, rewards, life_lost, terminated, gamma, sums, counts):
    values = np.asarray(values).reshape(-1, 5)
    q_max, q_taken, agreement, q_diff, q_gap = values.T
    sums["mean_maxq"] += q_max.sum()
    sums["mean_taken_q"] += q_taken.sum()
    sums["action_agreement"] += agreement.sum()
    sums["mean_abs_online_target_q_diff"] += q_diff.sum()
    sums["mean_maxq_online_minus_target"] += q_gap.sum()
    counts["n_states"] += len(values)
    for name in ("life", "game"):
        cut_at_life = name == "life"
        # At a cap, only life segments with an observed endpoint have known MC returns.
        keep = len(values) if terminated else 0
        if not terminated and cut_at_life:
            lost = np.flatnonzero(life_lost)
            if lost.size:
                keep = min(len(values), int(lost[-1]) + 1)
        returns = discounted_returns(rewards, life_lost, gamma, cut_at_life)[:keep] if keep else np.empty(0)
        error = q_max[:keep] - returns
        sums[f"mean_return_{name}"] += returns.sum()
        sums[f"bias_{name}"] += error.sum()
        sums[f"mae_{name}"] += np.abs(error).sum()
        sums[f"bias_taken_{name}"] += (q_taken[:keep] - returns).sum()
        counts[f"n_{name}_states"] += keep


VALUE_FIELDS = ("mean_maxq", "mean_taken_q", "action_agreement", "mean_abs_online_target_q_diff",
                "mean_maxq_online_minus_target")
RETURN_FIELDS = ("mean_return", "bias", "mae", "bias_taken")
EVAL_FIELDS = ("n_episodes", "n_rollouts", "mean_score", "score_std", "n_score_truncated",
               "n_truncated", "n_terminated", "life_losses", "eval_decisions", "eval_emulator_frames",
               "eval_noop_frames", "n_states", "n_life_states", "n_game_states", *VALUE_FIELDS,
               *(f"{field}_{kind}" for kind in ("life", "game") for field in RETURN_FIELDS), "eval_seconds")


class EvaluationInterrupted(Exception):
    """An evaluation was stopped before it could produce a complete result."""


@torch.inference_mode()
def evaluate(online, target, args, device, episodes, value_steps, epsilon, seed, stop):
    """Score the first N games and sample Q on the first T decisions (all scored games if T=0)."""
    start = perf_counter()
    env = AtariEnv(args.env, args.eval_max_frames, args.sticky_probability)
    sums, counts = defaultdict(float), defaultdict(int)
    scores = []
    total_decisions = emulator_frames = noop_frames = 0
    terminated_games = truncated_games = score_truncations = life_losses = episode = 0
    episode_rows = []
    try:
        while episode < episodes or total_decisions < value_steps:
            rng = np.random.default_rng(np.random.SeedSequence([seed, episode, 1]))
            env_seed = int(np.random.SeedSequence([seed, episode, 0]).generate_state(1)[0])
            obs, noops = env.reset(seed=env_seed)
            values, rewards, lost = [], [], []
            score = 0.0
            frames = noops
            while True:
                if stop:
                    raise EvaluationInterrupted
                tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
                collect = total_decisions < value_steps if value_steps else True
                if collect:
                    q, tq = torch.cat((online(tensor), target(tensor))).cpu().numpy()
                else:
                    q = online(tensor)[0].cpu().numpy()
                action = int(rng.integers(env.action_space.n)) if rng.random() < epsilon else greedy_action(q, rng)
                if collect:
                    values.append((q.max(), q[action], q.argmax() == tq.argmax(),
                                   np.abs(q - tq).mean(), q.max() - tq.max()))
                obs, reward, terminated, truncated, life_lost, advanced = env.step(action)
                score += reward
                rewards.append(clipped_reward(reward))
                lost.append(life_lost)
                frames += advanced
                total_decisions += 1
                if terminated or truncated:
                    break
                if life_lost:
                    obs = env.restart_history()
            calibration(values, rewards, lost, terminated, args.gamma, sums, counts)
            emulator_frames += frames
            noop_frames += noops
            terminated_games += terminated
            truncated_games += truncated
            life_losses += sum(lost)
            scored = episode < episodes
            if scored:
                scores.append(score)
                score_truncations += truncated
            episode_rows.append(dict(
                episode=episode, env_seed=env_seed, score=score, scored=int(scored), noop_frames=noops,
                decisions_in_episode=len(rewards), emulator_frames_in_episode=frames,
                terminated=int(terminated), truncated=int(truncated), life_losses=sum(lost),
            ))
            episode += 1
    finally:
        env.close()

    def average(name, count):
        return float(sums[name] / counts[count]) if counts[count] else None

    result = {name: average(name, "n_states") for name in VALUE_FIELDS}
    for kind in ("life", "game"):
        for field in RETURN_FIELDS:
            name = f"{field}_{kind}"
            result[name] = average(name, f"n_{kind}_states")
    summary = dict(
        n_episodes=episodes, n_rollouts=episode, mean_score=float(np.mean(scores)), score_std=float(np.std(scores)),
        n_score_truncated=score_truncations, n_truncated=truncated_games, n_terminated=terminated_games,
        life_losses=life_losses, eval_decisions=total_decisions, eval_emulator_frames=emulator_frames,
        eval_noop_frames=noop_frames, n_states=counts["n_states"], n_life_states=counts["n_life_states"],
        n_game_states=counts["n_game_states"], **result, eval_seconds=perf_counter() - start,
    )
    return summary, episode_rows

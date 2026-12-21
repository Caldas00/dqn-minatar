"""Atari action repeat, preprocessed observations, and emulator snapshots."""

import hashlib
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np

FRAME_SHAPE = (84, 84)
STACK_SIZE = 4
ACTION_REPEAT = 4
NOOP_MAX = 30


def preprocess(frame, previous=None):
    import cv2

    if previous is not None:
        frame = np.maximum(frame, previous)
    luminance = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV)[:, :, 0]
    return cv2.resize(luminance, FRAME_SHAPE, interpolation=cv2.INTER_AREA)


class AtariEnv:
    def __init__(self, env_id, max_frames, sticky_probability):
        gym.register_envs(ale_py)
        # Accept the legacy spelling for existing Atari invocations.
        if env_id.endswith("NoFrameskip-v4"):
            env_id = "ALE/" + env_id.removesuffix("NoFrameskip-v4") + "-v5"
        self.env = gym.make(
            env_id, frameskip=1, obs_type="rgb", full_action_space=False,
            repeat_action_probability=sticky_probability, max_episode_steps=-1,
            max_num_frames_per_episode=max_frames,
        ).unwrapped
        self.max_frames = max_frames
        self.action_space = self.env.action_space
        self.noop = self.env.get_action_meanings().index("NOOP")
        rom = Path(ale_py.roms.get_rom_path(self.env.spec.kwargs["game"]))
        self.rom_sha256 = hashlib.sha256(rom.read_bytes()).hexdigest()

    def close(self):
        self.env.close()

    def reset(self, seed=None):
        frame, info = self.env.reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        n_noops = int(self.env.np_random.integers(1, min(NOOP_MAX, self.max_frames - 1) + 1))
        self.lives = info["lives"]
        for _ in range(n_noops):
            frame, _, terminated, truncated, info = self.env.step(self.noop)
            if terminated or truncated:
                frame, info = self.env.reset()
            self.lives = info["lives"]
        self.obs = np.zeros((STACK_SIZE, *FRAME_SHAPE), dtype=np.uint8)
        self.obs[-1] = preprocess(frame)
        return self.obs, n_noops

    def restart_history(self):
        """Start a new stack at a lost life while keeping the same game."""
        self.obs = self.obs.copy()
        self.obs[:-1] = 0
        return self.obs

    def step(self, action):
        previous, frame = None, None
        reward = 0.0
        life_lost = False
        for advanced in range(1, ACTION_REPEAT + 1):
            previous = frame
            frame, raw_reward, terminated, truncated, info = self.env.step(action)
            reward += raw_reward
            life_lost |= info["lives"] < self.lives
            self.lives = info["lives"]
            if terminated or truncated:
                break
        obs = np.empty_like(self.obs)
        obs[:-1] = self.obs[1:]
        obs[-1] = preprocess(frame, previous)
        self.obs = obs
        return obs, reward, terminated, truncated, life_lost, advanced

    def snapshot(self):
        clone = getattr(self.env, "clone_state", None)
        restore = getattr(self.env, "restore_state", None)
        if clone is None or restore is None:
            return None
        state = clone(include_rng=True)
        if not hasattr(state, "serialize"):
            return None
        return dict(
            ale_version=ale_py.__version__, ale=state.serialize(), obs=self.obs.copy(),
            lives=self.lives, env_rng=self.env.np_random.bit_generator.state,
            action_rng=self.action_space.np_random.bit_generator.state,
        )

    def restore(self, saved):
        if saved["ale_version"] != ale_py.__version__:
            raise ValueError("ALE version differs from the snapshot. Use --resume-mode reset to start a new game.")
        self.env.restore_state(ale_py.ALEState(saved["ale"]))
        self.env.np_random.bit_generator.state = saved["env_rng"]
        self.action_space.np_random.bit_generator.state = saved["action_rng"]
        self.obs = saved["obs"]
        self.lives = saved["lives"]
        return self.obs

"""A transition ring with shared observation frames and explicit boundary successors."""

import numpy as np
import torch

from .atari_env import FRAME_SHAPE, STACK_SIZE


class FrameReplay:
    def __init__(self, capacity, stack=STACK_SIZE, frame_shape=FRAME_SHAPE):
        if capacity < 1 or stack < 1:
            raise ValueError("Replay capacity and stack size must be positive")
        self.capacity = capacity
        self.stack = stack
        # Keep enough preceding frames to reconstruct even the oldest live transition.
        self.frames = np.empty((capacity + stack - 1, *frame_shape), dtype=np.uint8)
        self.actions = np.empty(capacity, dtype=np.uint8)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminals = np.empty(capacity, dtype=np.bool_)
        self.starts = np.empty(capacity, dtype=np.int64)
        self.finals = {}
        self.pending = None
        self.n = 0
        self.start = 0

    def add(self, frame, action, reward, next_frame, *, terminated=False, truncated=False, life_lost=False):
        slot = self.n % self.capacity
        if self.pending is None:
            self.start = self.n
        self.finals.pop(slot, None)
        self.frames[self.n % len(self.frames)] = frame
        self.actions[slot] = action
        self.rewards[slot] = reward
        self.terminals[slot] = terminated or life_lost
        self.starts[slot] = self.start
        self.n += 1
        self.pending = next_frame.copy()
        if terminated or truncated or life_lost:
            self.end_trajectory()

    def end_trajectory(self):
        """Keep the latest actual successor before an externally forced reset."""
        if self.pending is not None:
            self.finals[(self.n - 1) % self.capacity] = self.pending
            self.pending = None

    def transitions(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if np.any((indices < self.n - len(self)) | (indices >= self.n)):
            raise IndexError("Transition is outside the live replay window")
        slots = indices % self.capacity
        history = indices[:, None] + np.arange(1 - self.stack, 1)
        states = self.frames[history % len(self.frames)]
        states[history < self.starts[slots, None]] = 0
        successors = np.empty_like(states)
        successors[:, :-1] = states[:, 1:]
        successors[:, -1] = self.frames[(indices + 1) % len(self.frames)]
        for row, (index, slot) in enumerate(zip(indices, slots)):
            if slot in self.finals:
                successors[row, -1] = self.finals[slot]
            elif index == self.n - 1:
                successors[row, -1] = self.pending
        return states, self.actions[slots].astype(np.int64), self.rewards[slots], successors, self.terminals[slots]

    def sample(self, batch_size, rng):
        if not len(self):
            raise ValueError("Cannot sample an empty replay buffer")
        return self.transitions(rng.integers(self.n - len(self), self.n, size=batch_size))

    def __len__(self):
        return min(self.n, self.capacity)

    def state_dict(self):
        # Tensor storages stream directly to torch.save, including arrays larger than 4 GB.
        arrays = {name: torch.from_numpy(getattr(self, name)[:self.n])
                  for name in ("frames", "actions", "rewards", "terminals", "starts")}
        return dict(
            capacity=self.capacity, stack=self.stack, n=self.n, start=self.start,
            arrays=arrays, finals=self.finals, pending=self.pending,
        )

    @classmethod
    def from_state_dict(cls, saved):
        frames = saved["arrays"]["frames"]
        replay = cls(saved["capacity"], saved["stack"], frames.shape[1:])
        replay.n = saved["n"]
        replay.start = saved["start"]
        replay.finals = saved["finals"]
        replay.pending = saved["pending"]
        for name, tensor in saved["arrays"].items():
            array = getattr(replay, name)
            if len(array) == len(tensor):
                setattr(replay, name, tensor.numpy())
            else:
                array[:len(tensor)] = tensor.numpy()
        return replay

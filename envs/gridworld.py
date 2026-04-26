"""Tiny dependency-free GridWorld for tests and quick experiments.

The agent starts at (0, 0). The goal is at (size-1, size-1). Each step the
agent picks one of 4 actions (UP, DOWN, LEFT, RIGHT). Reaching the goal gives
+1 reward and ends the episode. Every other step gives a small negative
reward so the agent prefers shorter paths.

This env intentionally has no third-party dependencies so the test suite and
basic experiments can run with just NumPy installed.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # UP, DOWN, LEFT, RIGHT


class GridWorld:
    """Deterministic 5x5 grid by default."""

    def __init__(self, size: int = 5, max_steps: int = 50, seed: int | None = None):
        self.size = size
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self._pos = (0, 0)
        self._steps = 0
        self.n_actions = 4
        # Observation = (row, col) flattened to a single integer index.
        self.n_states = size * size

    def reset(self) -> int:
        self._pos = (0, 0)
        self._steps = 0
        return self._encode(self._pos)

    def step(self, action: int) -> Tuple[int, float, bool, dict]:
        dr, dc = ACTIONS[action]
        r, c = self._pos
        nr = max(0, min(self.size - 1, r + dr))
        nc = max(0, min(self.size - 1, c + dc))
        self._pos = (nr, nc)
        self._steps += 1

        done = self._pos == (self.size - 1, self.size - 1)
        truncated = self._steps >= self.max_steps
        reward = 1.0 if done else -0.04
        return self._encode(self._pos), reward, done or truncated, {"truncated": truncated}

    def _encode(self, pos: tuple[int, int]) -> int:
        r, c = pos
        return r * self.size + c

    def state_to_obs(self, state: int) -> np.ndarray:
        """One-hot vector view of the state, useful for DQN input."""
        v = np.zeros(self.n_states, dtype=np.float32)
        v[state] = 1.0
        return v

    def state_to_features(self, state: int) -> np.ndarray:
        """Continuous (row, col) normalized to [0, 1]. Easier for an MLP."""
        r = state // self.size
        c = state % self.size
        denom = max(1, self.size - 1)
        return np.array([r / denom, c / denom], dtype=np.float32)

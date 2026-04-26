"""Tabular Q-learning agent.

Standard TD(0) update:

    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))

Action selection is epsilon-greedy with a linear epsilon decay schedule.
"""
from __future__ import annotations

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 5000,
        seed: int | None = None,
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = max(1, eps_decay_steps)
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((n_states, n_actions), dtype=np.float64)
        self._step = 0

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self._step / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state: int) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        # Random tie-breaking on greedy choice.
        row = self.q[state]
        max_val = row.max()
        candidates = np.flatnonzero(row == max_val)
        return int(self.rng.choice(candidates))

    def update(self, s: int, a: int, r: float, s_next: int, done: bool) -> float:
        target = r if done else r + self.gamma * self.q[s_next].max()
        td_error = target - self.q[s, a]
        self.q[s, a] += self.alpha * td_error
        self._step += 1
        return float(td_error)

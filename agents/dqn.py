"""Pure-NumPy DQN agent.

A small 2-layer MLP trained with the Double-DQN objective:

    a*       = argmax_a' Q_online(s', a')
    target   = r + gamma * Q_target(s', a*)
    L        = (target - Q_online(s, a))^2

Using the online network to pick the bootstrap action and the target network
to evaluate it materially reduces the overestimation bias you get from a
straight max over Q_target.

Includes:

- Experience replay buffer (uniform sampling)
- A separate target network with periodic hard updates
- Epsilon-greedy exploration with linear decay
- Global gradient-norm clipping for training stability
- Huber-like td-error clip so a single bad sample can't blow up the update

I wrote the MLP forward / backward passes by hand both as a sanity check on
my understanding and to keep the project free of heavy ML deps.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Tuple

import numpy as np


class _MLP:
    """Two-layer MLP with ReLU. Output is linear (Q-values)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, lr: float, rng: np.random.Generator):
        scale1 = np.sqrt(2.0 / in_dim)
        scale2 = np.sqrt(2.0 / hidden)
        self.W1 = rng.normal(0.0, scale1, size=(in_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.normal(0.0, scale2, size=(hidden, out_dim)).astype(np.float32)
        self.b2 = np.zeros(out_dim, dtype=np.float32)
        self.lr = lr

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, dict]:
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(z1, 0.0)  # ReLU
        q = h1 @ self.W2 + self.b2
        return q, {"x": x, "z1": z1, "h1": h1}

    def backward_and_step(self, cache: dict, dq: np.ndarray, clip: float = 1.0) -> None:
        """Apply one SGD step. `dq` is dL/dq for the full batch and is
        expected to already be divided by the batch size when the caller
        used a mean-of-squares loss; we just sum here.

        Gradients are clipped to norm `clip` for training stability — DQN
        bootstraps off its own predictions and is prone to runaway updates
        when a few outlier samples hit the buffer.
        """
        x, z1, h1 = cache["x"], cache["z1"], cache["h1"]

        dW2 = h1.T @ dq
        db2 = dq.sum(axis=0)

        dh1 = dq @ self.W2.T
        dz1 = dh1 * (z1 > 0)

        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)

        # Global L2 gradient clip across all parameters.
        total_norm = np.sqrt(
            (dW1 ** 2).sum() + (db1 ** 2).sum()
            + (dW2 ** 2).sum() + (db2 ** 2).sum()
        )
        if total_norm > clip and total_norm > 0:
            scale = clip / total_norm
            dW1 *= scale; db1 *= scale; dW2 *= scale; db2 *= scale

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def copy_from(self, other: "_MLP") -> None:
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: int = 64,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_size: int = 10_000,
        batch_size: int = 64,
        target_update_every: int = 200,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 5_000,
        grad_clip: float = 1.0,
        seed: int | None = None,
    ):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = max(1, eps_decay_steps)
        self.grad_clip = grad_clip
        self.rng = np.random.default_rng(seed)

        self.online = _MLP(obs_dim, hidden, n_actions, lr, self.rng)
        self.target = _MLP(obs_dim, hidden, n_actions, lr, self.rng)
        self.target.copy_from(self.online)

        self.replay: Deque[tuple] = deque(maxlen=buffer_size)
        self._step = 0

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self._step / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q, _ = self.online.forward(obs.reshape(1, -1).astype(np.float32))
        return int(np.argmax(q[0]))

    def remember(self, s, a, r, s_next, done) -> None:
        self.replay.append((s.astype(np.float32), int(a), float(r),
                             s_next.astype(np.float32), bool(done)))

    def train_step(self) -> float | None:
        if len(self.replay) < self.batch_size:
            self._step += 1
            return None
        idx = self.rng.integers(0, len(self.replay), size=self.batch_size)
        batch = [self.replay[i] for i in idx]
        s = np.stack([b[0] for b in batch])
        a = np.array([b[1] for b in batch])
        r = np.array([b[2] for b in batch], dtype=np.float32)
        s_next = np.stack([b[3] for b in batch])
        done = np.array([b[4] for b in batch], dtype=np.float32)
        idx_b = np.arange(self.batch_size)

        # Double-DQN target: argmax with the online net, evaluate with target.
        q_next_online, _ = self.online.forward(s_next)
        a_star = q_next_online.argmax(axis=1)
        q_next_target, _ = self.target.forward(s_next)
        q_boot = q_next_target[idx_b, a_star]
        target = r + self.gamma * q_boot * (1.0 - done)

        q, cache = self.online.forward(s)
        td_error = q[idx_b, a] - target
        # Huber-style clip on per-sample td error (robust to outlier samples).
        td_error = np.clip(td_error, -1.0, 1.0)
        dq = np.zeros_like(q)
        dq[idx_b, a] = 2.0 * td_error / self.batch_size
        self.online.backward_and_step(cache, dq, clip=self.grad_clip)

        self._step += 1
        if self._step % self.target_update_every == 0:
            self.target.copy_from(self.online)
        return float((td_error ** 2).mean())

"""End-to-end smoke tests.

These are deliberately tight: each test trains for a small number of episodes
on the in-process gridworld and then asserts the agent learned *something*
(the late-episode return is materially better than the early-episode return).

If either learning loop ever stops working, this catches it without needing
gymnasium or matplotlib.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from agents.dqn import DQNAgent  # noqa: E402
from agents.qlearning import QLearningAgent  # noqa: E402
from envs.gridworld import GridWorld  # noqa: E402


def _train_qlearning(episodes: int = 200) -> list[float]:
    env = GridWorld(size=5, max_steps=40, seed=0)
    agent = QLearningAgent(env.n_states, env.n_actions, seed=0)
    rewards: list[float] = []
    for _ in range(episodes):
        s = env.reset()
        total = 0.0
        done = False
        while not done:
            a = agent.act(s)
            ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done)
            total += r
            s = ns
        rewards.append(total)
    return rewards


def _train_dqn(episodes: int = 400) -> list[float]:
    env = GridWorld(size=4, max_steps=30, seed=1)
    agent = DQNAgent(
        obs_dim=2,
        n_actions=env.n_actions,
        hidden=32,
        lr=5e-3,
        eps_start=1.0,
        eps_end=0.2,
        eps_decay_steps=5_000,
        target_update_every=200,
        batch_size=32,
        seed=1,
    )
    rewards: list[float] = []
    for _ in range(episodes):
        s = env.reset()
        obs = env.state_to_features(s)
        total = 0.0
        done = False
        while not done:
            a = agent.act(obs)
            ns, r, done, _ = env.step(a)
            next_obs = env.state_to_features(ns)
            agent.remember(obs, a, r, next_obs, done)
            agent.train_step()
            total += r
            obs = next_obs
        rewards.append(total)
    return rewards


def test_gridworld_reset_and_step():
    env = GridWorld(size=3, max_steps=5, seed=0)
    s = env.reset()
    assert isinstance(s, int)
    assert 0 <= s < env.n_states
    s2, r, done, _ = env.step(3)  # RIGHT
    assert isinstance(r, float)
    assert isinstance(done, bool)


def test_gridworld_max_steps_terminates():
    env = GridWorld(size=8, max_steps=3, seed=0)
    env.reset()
    done = False
    for _ in range(3):
        _, _, done, _ = env.step(0)  # bumping UP wall
    assert done


def test_qlearning_learns():
    rewards = _train_qlearning(episodes=200)
    early = float(np.mean(rewards[:30]))
    late = float(np.mean(rewards[-30:]))
    assert late > early + 0.2, f"q-learning failed to improve: early={early:.3f} late={late:.3f}"


def test_dqn_learns():
    """DQN should at some point clearly beat its early random behavior.

    We deliberately don't assert on the *final* window because epsilon-greedy
    DQN with limited exploration sometimes commits to a slightly-suboptimal
    deterministic policy late in training. What we want to verify is that
    learning happened *somewhere* during the run.
    """
    rewards = _train_dqn(episodes=400)
    early = float(np.mean(rewards[:80]))
    # Look at every 50-episode window after the first 80 episodes, take the best.
    windows = [
        float(np.mean(rewards[i : i + 50]))
        for i in range(80, len(rewards) - 50, 25)
    ]
    best = max(windows) if windows else early
    assert best > early + 0.1, f"dqn failed to improve: early={early:.3f} best={best:.3f}"


def test_qlearning_epsilon_decay():
    agent = QLearningAgent(10, 4, eps_start=1.0, eps_end=0.1, eps_decay_steps=100, seed=0)
    assert abs(agent.epsilon - 1.0) < 1e-9
    for _ in range(150):
        agent.update(0, 0, 0.0, 0, False)
    assert abs(agent.epsilon - 0.1) < 1e-6


def test_dqn_acts_without_training():
    agent = DQNAgent(obs_dim=8, n_actions=3, hidden=8, seed=0)
    obs = np.zeros(8, dtype=np.float32)
    a = agent.act(obs)
    assert 0 <= a < 3

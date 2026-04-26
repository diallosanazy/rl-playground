"""Train an agent on a chosen environment.

Usage:
    python3 train.py --agent qlearning --env gridworld --episodes 500
    python3 train.py --agent dqn       --env cartpole  --episodes 300

Writes per-episode rewards to runs/<run_name>/rewards.csv. If matplotlib is
installed, also writes a learning-curve PNG to runs/<run_name>/curve.png.
"""
from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime, timezone

import numpy as np

from agents.dqn import DQNAgent
from agents.qlearning import QLearningAgent
from envs.gridworld import GridWorld


def make_env(name: str):
    """Returns (env, kind) where kind is 'gridworld' | 'tabular' | 'continuous'."""
    if name == "gridworld":
        return GridWorld(size=5, max_steps=50, seed=0), "gridworld"
    if name == "frozenlake":
        import gymnasium as gym
        return gym.make("FrozenLake-v1", is_slippery=False), "tabular"
    if name == "cartpole":
        import gymnasium as gym
        return gym.make("CartPole-v1"), "continuous"
    raise SystemExit(f"unknown env: {name}")


def make_agent(name: str, env, kind: str, seed: int):
    if name == "qlearning":
        if kind not in {"gridworld", "tabular"}:
            raise SystemExit("qlearning expects a tabular env (gridworld | frozenlake)")
        n_states = env.n_states if hasattr(env, "n_states") else env.observation_space.n
        n_actions = env.n_actions if hasattr(env, "n_actions") else env.action_space.n
        return QLearningAgent(n_states=n_states, n_actions=n_actions, seed=seed)
    if name == "dqn":
        if kind == "gridworld":
            obs_dim = 2  # continuous (row, col) features
        elif kind == "tabular":
            obs_dim = env.observation_space.n  # one-hot
        else:
            obs_dim = int(np.prod(env.observation_space.shape))
        n_actions = env.n_actions if hasattr(env, "n_actions") else env.action_space.n
        return DQNAgent(
            obs_dim=obs_dim,
            n_actions=n_actions,
            lr=5e-3,
            eps_end=0.2,
            eps_decay_steps=5_000,
            target_update_every=200,
            batch_size=32,
            seed=seed,
        )
    raise SystemExit(f"unknown agent: {name}")


def to_obs(env_kind: str, env, state):
    """Convert env state into the input vector the DQN expects."""
    if env_kind == "continuous":
        return np.asarray(state, dtype=np.float32)
    if env_kind == "gridworld":
        return env.state_to_features(int(state))
    # tabular (FrozenLake): one-hot
    n = env.observation_space.n
    v = np.zeros(n, dtype=np.float32)
    v[int(state)] = 1.0
    return v


def run_episode_tabular_q(agent: QLearningAgent, env) -> float:
    state, total = env.reset(), 0.0
    if isinstance(state, tuple):
        state = state[0]
    done = False
    while not done:
        action = agent.act(int(state))
        out = env.step(action)
        if len(out) == 5:
            next_state, reward, term, trunc, _ = out
            done = term or trunc
        else:
            next_state, reward, done, _ = out
        agent.update(int(state), action, reward, int(next_state), done)
        total += reward
        state = next_state
    return total


def run_episode_dqn(agent: DQNAgent, env, env_kind: str) -> float:
    state, total = env.reset(), 0.0
    if isinstance(state, tuple):
        state = state[0]
    obs = to_obs(env_kind, env, state)
    done = False
    while not done:
        action = agent.act(obs)
        out = env.step(action)
        if len(out) == 5:
            next_state, reward, term, trunc, _ = out
            done = term or trunc
        else:
            next_state, reward, done, _ = out
        next_obs = to_obs(env_kind, env, next_state)
        agent.remember(obs, action, reward, next_obs, done)
        agent.train_step()
        total += reward
        obs = next_obs
    return total


def maybe_plot(rewards: list[float], path: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    window = max(1, len(rewards) // 20)
    smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, alpha=0.35, label="episode")
    plt.plot(range(window - 1, len(rewards)), smoothed, label=f"rolling mean (w={window})")
    plt.xlabel("episode")
    plt.ylabel("return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["qlearning", "dqn"], default="qlearning")
    p.add_argument("--env", choices=["gridworld", "frozenlake", "cartpole"], default="gridworld")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    env, env_kind = make_env(args.env)
    agent = make_agent(args.agent, env, env_kind, args.seed)

    run_name = args.run_name or f"{args.agent}_{args.env}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    run_dir = os.path.join("runs", run_name)
    os.makedirs(run_dir, exist_ok=True)

    rewards: list[float] = []
    for ep in range(args.episodes):
        if args.agent == "qlearning":
            r = run_episode_tabular_q(agent, env)
        else:
            r = run_episode_dqn(agent, env, env_kind)
        rewards.append(r)
        if (ep + 1) % max(1, args.episodes // 10) == 0:
            recent = float(np.mean(rewards[-max(1, args.episodes // 20):]))
            print(f"ep {ep + 1:>4}/{args.episodes}  avg(recent)={recent:.3f}  eps={agent.epsilon:.3f}")

    csv_path = os.path.join(run_dir, "rewards.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "return"])
        for i, r in enumerate(rewards):
            w.writerow([i, r])

    maybe_plot(rewards, os.path.join(run_dir, "curve.png"))
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

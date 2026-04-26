# RL Playground

![Training curves](docs/training_curve.svg)

[![CI](https://github.com/diallosanazy/rl-playground/actions/workflows/ci.yml/badge.svg)](https://github.com/diallosanazy/rl-playground/actions/workflows/ci.yml)

A small, dependency-light reinforcement-learning playground I use to keep my
hands on the algorithms I read about. Two agents implemented from scratch in
NumPy — a tabular **Q-learning** agent and a small **DQN** with replay buffer
and target network — pointed at a few classic environments.

I started this after spending a stretch reading Waymax / AlphaSim papers on
sim-based driving research, and realizing I should be writing the algorithms,
not just reading about them.

## What's in here

| Agent             | File                       | Notes                                                         |
|-------------------|----------------------------|---------------------------------------------------------------|
| Tabular Q-learning| `agents/qlearning.py`      | Epsilon-greedy, classic TD(0) update                          |
| DQN (pure NumPy)  | `agents/dqn.py`            | 2-layer MLP, replay buffer, target network, MSE loss          |

| Environment       | File                       | Notes                                                         |
|-------------------|----------------------------|---------------------------------------------------------------|
| GridWorld (tiny)  | `envs/gridworld.py`        | 5x5 deterministic grid, no third-party deps                   |
| CartPole-v1       | gymnasium                  | Optional; only used by `train.py --env cartpole`              |
| FrozenLake-v1     | gymnasium                  | Optional; only used by `train.py --env frozenlake`            |

## Quickstart

```bash
git clone https://github.com/diallosanazy/rl-playground.git
cd rl-playground
python3 -m venv .venv && source .venv/bin/activate

# Minimum: NumPy only - runs gridworld and the tests.
pip install numpy

# Optional: gymnasium + matplotlib for CartPole / FrozenLake / plots.
pip install -r requirements.txt
```

Train tabular Q-learning on the built-in gridworld:

```bash
python3 train.py --agent qlearning --env gridworld --episodes 500
```

Train the NumPy DQN on CartPole (requires gymnasium):

```bash
python3 train.py --agent dqn --env cartpole --episodes 300
```

`train.py` writes per-episode rewards to `runs/<run_name>/rewards.csv` and, if
`matplotlib` is installed, a learning curve PNG to `runs/<run_name>/curve.png`.

## Why this shape

- **Pure NumPy core.** I wanted to make sure I actually understood how the DQN
  loss flows through a network instead of leaning on autograd. The MLP +
  backprop are about 60 lines.
- **No required heavy deps.** `numpy` is enough for the gridworld and the test
  suite. Gymnasium / matplotlib are gated behind their own imports so CI stays
  fast and a fresh clone runs in seconds.
- **Smoke-tested in CI.** A 50-episode training run on gridworld is part of
  the test suite; if either agent regresses, CI catches it.

## File layout

```
rl-playground/
├── train.py                       # CLI entrypoint
├── agents/
│   ├── qlearning.py               # Tabular agent
│   └── dqn.py                     # Pure-NumPy DQN
├── envs/
│   └── gridworld.py               # Dependency-free env for tests
├── tests/
│   └── test_smoke.py              # Trains tiny agents end to end
├── docs/
│   └── training_curve.svg         # Header image
└── runs/                          # Per-run rewards + plots (gitignored)
```

## License

MIT

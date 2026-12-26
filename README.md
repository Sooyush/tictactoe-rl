# Tic-Tac-Toe RL

A reinforcement learning agent that learns tic-tac-toe with MaskablePPO. Play against it in the terminal.

## Features

- Custom Gymnasium environment
- Illegal moves masked during training
- Opponent mixes random and perfect (minimax) moves
- Evaluation against random and perfect players
- Trains on CPU in minutes

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.12

## Setup

```bash
git clone https://github.com/sooyush/tictactoe-rl.git
cd tictactoe-rl
uv sync
```

## Usage

```bash
uv run pytest      # run tests
uv run train.py    # train, save and evaluate
uv run play.py     # play against the agent
```

You are O, the agent is X. Enter 1-9 to choose a cell:

```
1 2 3
4 5 6
7 8 9
```

## How it works

| Part | Details |
|---|---|
| State | 9 cells: agent `1`, opponent `-1`, empty `0` |
| Actions | 9 cells, occupied ones masked |
| Reward | Win `+1`, draw `0`, loss `-1` |
| Opponent | Each move: 50% perfect, 50% random |
| First move | Chosen at random each game |
| Algorithm | MaskablePPO, two hidden layers of 128 |
| Training | 500,000 steps, 8 environments |

## Project structure

```
env.py          Game logic, minimax and environment
train.py        Training and evaluation
play.py         Play in the terminal
test_env.py     Tests
tictactoe.zip   Trained model
```

## Built with

[Gymnasium](https://gymnasium.farama.org/), [Stable-Baselines3](https://stable-baselines3.readthedocs.io/), [SB3-Contrib](https://sb3-contrib.readthedocs.io/), [PyTorch](https://pytorch.org/)
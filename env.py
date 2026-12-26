from functools import lru_cache

import gymnasium as gym
import numpy as np

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for i, j, k in LINES:
        if b[i] != 0 and b[i] == b[j] == b[k]:
            return b[i]
    return 0


def legal(b):
    return [i for i in range(9) if b[i] == 0]


def place(b, m, p):
    return b[:m] + (p,) + b[m + 1 :]


@lru_cache(maxsize=None)
def value(b, p):
    """Minimax value for player p, who moves next."""
    if winner(b):
        return -1
    moves = legal(b)
    if not moves:
        return 0
    return max(-value(place(b, m, p), -p) for m in moves)


def best_moves(b, p):
    scores = {m: -value(place(b, m, p), -p) for m in legal(b)}
    top = max(scores.values())
    return [m for m, s in scores.items() if s == top]


def show(b):
    s = [{1: "X", -1: "O", 0: str(i + 1)}[c] for i, c in enumerate(b)]
    print("\n" + "\n".join(" ".join(s[r : r + 3]) for r in (0, 3, 6)))


class TicTacToeEnv(gym.Env):
    """Agent = 1, opponent = -1, empty = 0."""

    def __init__(self, p_perfect=0.5):
        self.p_perfect = p_perfect
        self.observation_space = gym.spaces.Box(-1, 1, (9,), np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.board = (0,) * 9

    def _obs(self):
        return np.array(self.board, dtype=np.float32)

    def action_masks(self):
        return np.array([c == 0 for c in self.board])

    def _opponent_move(self):
        perfect = self.np_random.random() < self.p_perfect
        moves = best_moves(self.board, -1) if perfect else legal(self.board)
        self.board = place(self.board, int(self.np_random.choice(moves)), -1)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = (0,) * 9
        if self.np_random.random() < 0.5:
            self._opponent_move()
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        if self.board[action] != 0:
            return self._obs(), -1.0, True, False, {"illegal": True}
        self.board = place(self.board, action, 1)
        if not winner(self.board) and legal(self.board):
            self._opponent_move()
        w = winner(self.board)
        done = w != 0 or not legal(self.board)
        return self._obs(), float(w), done, False, {}
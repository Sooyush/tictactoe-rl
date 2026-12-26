from gymnasium.utils.env_checker import check_env

from env import TicTacToeEnv, best_moves, value, winner


def test_api():
    check_env(TicTacToeEnv(), skip_render_check=True)


def test_winner():
    assert winner((1, 1, 1, 0, 0, 0, 0, 0, 0)) == 1
    assert winner((-1, 0, 0, 0, -1, 0, 0, 0, -1)) == -1
    assert winner((0,) * 9) == 0


def test_perfect_play_is_draw():
    assert value((0,) * 9, 1) == 0


def test_blocks():
    assert best_moves((1, 1, 0, 0, -1, 0, 0, 0, 0), -1) == [2]


def test_win_reward():
    env = TicTacToeEnv()
    env.reset(seed=0)
    env.board = (1, 1, 0, -1, -1, 0, 0, 0, 0)
    _, reward, done, _, _ = env.step(2)
    assert reward == 1 and done


def test_draw_reward():
    env = TicTacToeEnv()
    env.reset(seed=0)
    env.board = (1, -1, 1, 1, -1, -1, -1, 1, 0)
    _, reward, done, _, _ = env.step(8)
    assert reward == 0 and done


def test_illegal():
    env = TicTacToeEnv()
    env.reset(seed=0)
    env.board = (1, -1, 0, 0, 0, 0, 0, 0, 0)
    _, reward, done, _, info = env.step(0)
    assert reward == -1 and done and info["illegal"]
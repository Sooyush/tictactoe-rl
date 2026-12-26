from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env

from env import TicTacToeEnv


def evaluate(model, p_perfect, games=500):
    env = TicTacToeEnv(p_perfect)
    results = {1: 0, 0: 0, -1: 0}
    for g in range(games):
        obs, _ = env.reset(seed=g)
        done = False
        while not done:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, reward, done, _, _ = env.step(action)
        results[int(reward)] += 1
    return f"win {results[1]}  draw {results[0]}  loss {results[-1]}"


if __name__ == "__main__":
    model = MaskablePPO(
        "MlpPolicy",
        make_vec_env(TicTacToeEnv, n_envs=8, seed=0),
        policy_kwargs={"net_arch": [128, 128]},
        ent_coef=0.01,
        device="cpu",
        seed=0,
        verbose=1,
    )
    model.learn(total_timesteps=500_000)
    model.save("tictactoe")
    print("vs random: ", evaluate(model, 0.0))
    print("vs perfect:", evaluate(model, 1.0))
"""
RL training utilities for EUREKA.

Trains a PPO agent with an injectable reward function, then evaluates
it on the TRUE task metric (success rate) using the original sparse reward.
This separation ensures fair comparison across different reward functions.
"""

import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from point_mass_env import PointMassEnv


class RewardWrapper(gym.Wrapper):
    """
    Replaces the environment's default reward with a custom function.

    The custom function receives (obs, action, info) where info contains
    all the rich state info computed by PointMassEnv (see point_mass_env.py).
    Falls back to the original reward on any exception.
    """

    def __init__(self, env: gym.Env, reward_fn):
        super().__init__(env)
        self._reward_fn = reward_fn

    def step(self, action):
        obs, orig_reward, terminated, truncated, info = self.env.step(action)
        try:
            reward = float(self._reward_fn(obs, action, info))
        except Exception:
            reward = orig_reward
        return obs, reward, terminated, truncated, info


def train_and_evaluate(
    reward_fn,
    total_timesteps: int = 40_000,
    n_envs: int = 4,
    n_eval_episodes: int = 50,
    seed: int = 42,
) -> dict:
    """
    Train PPO with the given reward function and evaluate on the true task.

    Args:
        reward_fn: callable(obs, action, info) -> float, or None for sparse reward
        total_timesteps: total env steps across all parallel envs
        n_envs: number of parallel training environments
        n_eval_episodes: number of episodes for final evaluation
        seed: random seed

    Returns:
        dict with:
          success_rate  - fraction of eval episodes where goal was reached
          mean_distance - mean final distance to goal at episode end
          mean_steps    - mean number of steps per episode
    """

    def make_train_env():
        env = PointMassEnv()
        if reward_fn is not None:
            env = RewardWrapper(env, reward_fn)
        return env

    train_env = make_vec_env(make_train_env, n_envs=n_envs, seed=seed)

    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=0,
        seed=seed,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
    )
    model.learn(total_timesteps=total_timesteps)
    train_env.close()

    # Evaluate on the TRUE task using the original sparse env (no custom reward)
    eval_env = PointMassEnv()
    obs, _ = eval_env.reset(seed=seed + 9999)

    successes, distances, steps = [], [], []
    for _ in range(n_eval_episodes):
        obs, _ = eval_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
        successes.append(float(info["reached"]))
        distances.append(info["distance"])
        steps.append(info["step"])

    eval_env.close()
    return {
        "success_rate": float(np.mean(successes)),
        "mean_distance": float(np.mean(distances)),
        "mean_steps": float(np.mean(steps)),
    }

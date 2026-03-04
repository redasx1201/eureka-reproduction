"""
2D Point Mass Navigation Environment.

The agent controls a point mass via acceleration and must reach a goal position.

This environment is intentionally designed with a SPARSE reward to showcase
the challenge that EUREKA addresses: designing better dense reward functions.

Observation (shape=(6,)):
  obs[0]: x position       (range: -4 to 4)
  obs[1]: y position       (range: -4 to 4)
  obs[2]: x velocity       (range: -3 to 3)
  obs[3]: y velocity       (range: -3 to 3)
  obs[4]: goal x position  (range: -2 to 2)
  obs[5]: goal y position  (range: -2 to 2)

Action (shape=(2,)):
  action[0]: x acceleration  (range: -1 to 1)
  action[1]: y acceleration  (range: -1 to 1)

Info dict (available to reward functions):
  info['distance']:      current Euclidean distance to goal (float)
  info['prev_distance']: distance at previous step — useful for delta shaping (float)
  info['reached']:       True if within goal_threshold of goal (bool)
  info['speed']:         current speed magnitude (float)
  info['step']:          current step count within episode (int)
  info['pos']:           current position array (shape=(2,))
  info['vel']:           current velocity array (shape=(2,))
  info['goal']:          goal position array (shape=(2,))
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


GOAL_THRESHOLD = 0.15  # success radius


class PointMassEnv(gym.Env):
    """
    2D point mass navigation task with sparse reward.

    Physics:
      velocity += action * dt  (with drag)
      position += velocity * dt
    """

    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 200):
        super().__init__()
        self.max_steps = max_steps
        self.dt = 0.1
        self.drag = 0.1
        self.goal_threshold = GOAL_THRESHOLD

        self.observation_space = spaces.Box(
            low=np.array([-4, -4, -3, -3, -2, -2], dtype=np.float32),
            high=np.array([4, 4, 3, 3, 2, 2], dtype=np.float32),
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self.pos = None
        self.vel = None
        self.goal = None
        self.step_count = 0
        self.prev_distance = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.pos = self.np_random.uniform(-2.0, 2.0, size=(2,)).astype(np.float32)
        self.vel = np.zeros(2, dtype=np.float32)

        # Ensure start and goal are not too close
        while True:
            self.goal = self.np_random.uniform(-2.0, 2.0, size=(2,)).astype(np.float32)
            if np.linalg.norm(self.pos - self.goal) > 0.5:
                break

        self.prev_distance = float(np.linalg.norm(self.pos - self.goal))
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.pos, self.vel, self.goal]).astype(np.float32)

    def step(self, action):
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # Physics update
        self.vel = self.vel * (1.0 - self.drag) + action * self.dt
        self.vel = np.clip(self.vel, -3.0, 3.0)
        self.pos = self.pos + self.vel * self.dt
        self.pos = np.clip(self.pos, -4.0, 4.0)

        distance = float(np.linalg.norm(self.pos - self.goal))
        reached = distance < self.goal_threshold
        speed = float(np.linalg.norm(self.vel))

        # Default sparse reward: +1 only upon reaching goal
        reward = 1.0 if reached else 0.0

        terminated = bool(reached)
        truncated = self.step_count >= self.max_steps

        info = {
            "distance": distance,
            "prev_distance": self.prev_distance,
            "reached": reached,
            "speed": speed,
            "step": self.step_count,
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
            "goal": self.goal.copy(),
        }

        self.prev_distance = distance
        return self._obs(), reward, terminated, truncated, info

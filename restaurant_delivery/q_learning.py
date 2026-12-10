"""Tabular Q-learning for the fixed static restaurant map."""

import numpy as np


class QLearningAgent:
    def __init__(self, alpha=0.2, gamma=0.99, seed=42):
        if not 0 < alpha <= 1 or not 0 <= gamma < 1:
            raise ValueError("Require 0 < alpha <= 1 and 0 <= gamma < 1")
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)
        # Axis order: x, y, action (UP, DOWN, LEFT, RIGHT).
        self.q = np.zeros((16, 16, 4), dtype=np.float64)# 4 action at each position, 256 position

    def select_action(self, state, epsilon=0.0):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        if self.rng.random() < epsilon:
            return int(self.rng.integers(4))
        values = self.q[tuple(state)]
        # Random tie-breaking avoids an artificial preference for UP.
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    def update(self, state, action, reward, next_state, terminated):
        # A time-limit truncation alone does not remove bootstrap value:
        # the cap limits sampling, not the underlying delivery objective.
        target = float(reward)
        if not terminated:
            target += self.gamma * self.q[tuple(next_state)].max()
        key = (*state, action)
        self.q[key] += self.alpha * (target - self.q[key])

    def save(self, path, env):
        np.savez_compressed(
            path, q=self.q, layout=np.asarray(env.layout),
            alpha=self.alpha, gamma=self.gamma,
            actions=np.asarray(["UP", "DOWN", "LEFT", "RIGHT"]),
            rewards=np.asarray([100, -10, -5, -1]),
        )

    @classmethod
    def load(cls, path, env, seed=42):
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["layout"], np.asarray(env.layout)):
                raise ValueError("Model was trained on a different map")
            if not np.array_equal(data["actions"], ["UP", "DOWN", "LEFT", "RIGHT"]) or not np.array_equal(data["rewards"], [100, -10, -5, -1]):
                raise ValueError("Model action/reward configuration does not match")
            q = data["q"]
            if q.shape != (16, 16, 4) or not np.isfinite(q).all():
                raise ValueError("Invalid Q-table")
            agent = cls(float(data["alpha"]), float(data["gamma"]), seed)
            agent.q = q.copy()
        return agent


def evaluate_policy(agent, env, episodes=100, seed=10042):
    """Greedy rollouts; Q-values remain unchanged. RNG is restored afterwards."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    original_rng = agent.rng
    agent.rng = np.random.default_rng(seed)
    rows = []
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            while True:
                action = agent.select_action(state, epsilon=0)
                state, _, term, trunc, info = env.step(action)
                if term or trunc:
                    rows.append({"episode": episode + 1, **info})
                    break
    finally:
        agent.rng = original_rng
    successes = [row for row in rows if row["is_success"]]
    optimal_steps = len(env.shortest_path())
    return {
        "episodes": episodes, "epsilon": 0, "success_rate": len(successes) / episodes,
        "mean_success_steps": float(np.mean([r["steps"] for r in successes])) if successes else None,
        "mean_return": float(np.mean([r["episode_return"] for r in rows])),
        "static_collisions": sum(r["static_collisions"] for r in rows),
        "out_of_bounds": sum(r["out_of_bounds"] for r in rows),
        "timeout_rate": sum(r["end_reason"] == "timeout" for r in rows) / episodes,
        "bfs_shortest_steps": optimal_steps,
        "optimal_success_rate": sum(r["is_success"] and r["steps"] == optimal_steps for r in rows) / episodes,
        "scope": "fixed static map and fixed kitchen/customer; not unseen-map generalization",
    }, rows

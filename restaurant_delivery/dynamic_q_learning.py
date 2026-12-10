"""Sparse Q-learning with full positions or an 8-neighbor observation mask."""

import numpy as np

from .q_learning import QLearningAgent


# Bit order: NW, N, NE, W, E, SW, S, SE. Only dynamic occupancy is encoded.
NEIGHBORS = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


class DynamicQAgent:
    def __init__(self, alpha=0.2, gamma=0.99, seed=42, prior=None, encoding="full"):
        if encoding not in ("full", "local"):
            raise ValueError("encoding must be full or local")
        self.encoding = encoding
        self.base = QLearningAgent(alpha, gamma, seed)
        self.prior = np.zeros((16, 16, 4)) if prior is None else np.array(prior, copy=True)
        self.q = {}

    def state_key(self, state):
        raw = tuple(int(x) for x in state)
        if self.encoding == "full":
            return raw
        x, y = raw[:2]
        occupied = set(zip(raw[2::2], raw[3::2]))
        mask = sum(1 << bit for bit, (dx, dy) in enumerate(NEIGHBORS) if (x + dx, y + dy) in occupied)
        return (x, y, mask)

    def values(self, state):
        # Reading during evaluation never adds entries to the model.
        key = self.state_key(state)
        return self.q.get(key, self.prior[key[0], key[1]])

    def select_action(self, state, epsilon=0):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0,1]")
        if self.base.rng.random() < epsilon:
            return int(self.base.rng.integers(4))
        values = self.values(state)
        return int(self.base.rng.choice(np.flatnonzero(values == values.max())))

    def update(self, state, action, reward, next_state, terminated):
        key = self.state_key(state)
        if key not in self.q:
            self.q[key] = self.prior[key[0], key[1]].copy()
        target = float(reward) if terminated else reward + self.base.gamma * self.values(next_state).max()
        self.q[key][action] += self.base.alpha * (target - self.q[key][action])

    def save(self, path, env):
        dimensions = 3 if self.encoding == "local" else 2 + 2 * env.n_robots
        keys = np.asarray(list(self.q), dtype=np.int16).reshape(-1, dimensions)
        values = np.asarray(list(self.q.values()), dtype=float).reshape(-1, 4)
        np.savez_compressed(path, keys=keys, values=values, prior=self.prior,
                            n_robots=env.n_robots, layout=np.asarray(env.layout),
                            alpha=self.base.alpha, gamma=self.base.gamma,
                            version=2, encoding=self.encoding,
                            rewards=[100, -10, -20, -5, -1])

    @classmethod
    def load(cls, path, env, seed=42):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) not in (1, 2) or int(data["n_robots"]) != env.n_robots or not np.array_equal(data["layout"], env.layout):
                raise ValueError("Dynamic model version/map/robot count does not match")
            if not np.array_equal(data["rewards"], [100, -10, -20, -5, -1]):
                raise ValueError("Model reward configuration does not match")
            keys, values, prior = data["keys"], data["values"], data["prior"]
            encoding = str(data["encoding"]) if "encoding" in data else "full"
            dimensions = 3 if encoding == "local" else 2 + 2 * env.n_robots
            if keys.shape != (len(values), dimensions) or values.shape != (len(keys), 4) or prior.shape != (16, 16, 4):
                raise ValueError("Invalid dynamic Q-table shape")
            upper = np.asarray([15, 15, 255] if encoding == "local" else [15] * dimensions)
            if not np.isfinite(values).all() or not np.isfinite(prior).all() or np.any(keys < 0) or np.any(keys > upper):
                raise ValueError("Invalid dynamic Q-table values")
            agent = cls(float(data["alpha"]), float(data["gamma"]), seed, prior, encoding)
            agent.q = {tuple(int(x) for x in key): value.copy() for key, value in zip(keys, values)}
        return agent

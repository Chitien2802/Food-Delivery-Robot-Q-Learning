"""Goal-conditioned Q-values for four customer destinations."""

import numpy as np

from .replanning import ReplanningQAgent


class CustomerQAgent(ReplanningQAgent):
    def __init__(self, alpha=0.2, gamma=0.99, seed=42, customer_priors=None):
        super().__init__(alpha, gamma, seed, encoding="local")
        self.customer_priors = np.zeros((4, 16, 16, 4)) if customer_priors is None else np.array(customer_priors, copy=True)
        if self.customer_priors.shape != (4, 16, 16, 4) or not np.isfinite(self.customer_priors).all():
            raise ValueError("Invalid customer priors")

    def state_key(self, state):
        # The last observation element is the active destination, not a robot.
        x, y, mask = super().state_key(state[:-1])
        customer = int(state[-1])
        if not 0 <= customer < 4:
            raise ValueError("Customer ID must be 0..3")
        return x, y, customer, mask

    def values(self, state):
        key = self.state_key(state)
        return self.q.get(key, self.customer_priors[key[2], key[0], key[1]])

    def save(self, path, env):
        np.savez_compressed(
            path, keys=np.asarray(list(self.q), dtype=np.int16).reshape(-1, 4),
            values=np.asarray(list(self.q.values()), dtype=float).reshape(-1, 4),
            customer_priors=self.customer_priors, base_layout=np.asarray(env.base_layout),
            customer_positions=np.asarray(env.customer_positions), n_robots=env.n_robots,
            alpha=self.base.alpha, gamma=self.base.gamma,
            controller="four_customers_replanning_v1", state_encoding="x_y_customer_mask8",
            rewards=[100, -10, -20, -5, -1], actions=["UP", "DOWN", "LEFT", "RIGHT"],
        )

    @classmethod
    def load(cls, path, env, seed=42):
        with np.load(path, allow_pickle=False) as data:
            if str(data["controller"]) != "four_customers_replanning_v1" or str(data["state_encoding"]) != "x_y_customer_mask8":
                raise ValueError("Not a four-customer model; retrain for the new destinations")
            if int(data["n_robots"]) != env.n_robots or not np.array_equal(data["base_layout"], env.base_layout) or not np.array_equal(data["customer_positions"], env.customer_positions):
                raise ValueError("Map, customer stops or robot count differs from model")
            if not np.array_equal(data["rewards"], [100, -10, -20, -5, -1]) or not np.array_equal(data["actions"], ["UP", "DOWN", "LEFT", "RIGHT"]):
                raise ValueError("Actions or rewards differ")
            keys, values = data["keys"], data["values"]
            if keys.shape != (len(values), 4) or values.shape != (len(keys), 4) or not np.isfinite(values).all() or np.any(keys < 0) or np.any(keys > [15, 15, 3, 255]):
                raise ValueError("Invalid goal-conditioned Q-table")
            agent = cls(float(data["alpha"]), float(data["gamma"]), seed, data["customer_priors"])
            agent.q = {tuple(map(int, key)): value.copy() for key, value in zip(keys, values)}
        return agent

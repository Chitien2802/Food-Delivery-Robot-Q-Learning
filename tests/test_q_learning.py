import tempfile
import unittest
from pathlib import Path

import numpy as np

from restaurant_delivery.environment import RestaurantDeliveryEnv
from restaurant_delivery.q_learning import QLearningAgent, evaluate_policy


class QLearningTests(unittest.TestCase):
    def test_terminal_target_does_not_bootstrap(self):
        agent = QLearningAgent(alpha=0.5)
        agent.q[2, 1] = 1000
        agent.update((1, 1), 3, 100, (2, 1), terminated=True)
        self.assertEqual(agent.q[1, 1, 3], 50)

    def test_nonterminal_and_time_limit_bootstrap(self):
        agent = QLearningAgent(alpha=0.5, gamma=0.9)
        agent.q[2, 1] = [1, 2, 3, 10]
        agent.update((1, 1), 3, -1, (2, 1), terminated=False)
        self.assertEqual(agent.q[1, 1, 3], 4)

    def test_exploration_exploitation_and_ties(self):
        agent = QLearningAgent(seed=1)
        agent.q[1, 1] = [-10, 5, 0, 1]
        self.assertEqual({agent.select_action((1, 1), 0) for _ in range(100)}, {1})
        self.assertEqual({agent.select_action((1, 1), 1) for _ in range(100)}, {0, 1, 2, 3})
        self.assertEqual({agent.select_action((2, 2), 0) for _ in range(100)}, {0, 1, 2, 3})

    def test_save_load_and_evaluation_do_not_learn(self):
        env = RestaurantDeliveryEnv(max_steps=3)
        agent = QLearningAgent()
        agent.q[1, 1, 3] = 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q.npz"
            agent.save(path, env)
            loaded = QLearningAgent.load(path, env)
            np.testing.assert_array_equal(agent.q, loaded.q)
        before = agent.q.copy()
        summary, rows = evaluate_policy(agent, env, episodes=2)
        np.testing.assert_array_equal(agent.q, before)
        self.assertEqual(len(rows), 2)
        self.assertEqual(summary["epsilon"], 0)


if __name__ == "__main__":
    unittest.main()

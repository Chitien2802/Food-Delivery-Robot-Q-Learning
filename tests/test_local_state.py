import tempfile
import unittest
from pathlib import Path

import numpy as np

from restaurant_delivery.dynamic import evaluate
from restaurant_delivery.dynamic_environment import DynamicRestaurantEnv
from restaurant_delivery.dynamic_q_learning import DynamicQAgent


class LocalStateTests(unittest.TestCase):
    def test_identity_and_far_positions_do_not_change_key(self):
        agent = DynamicQAgent(encoding="local")
        a = (5, 5, 6, 5, 12, 12, 1, 1)
        b = (5, 5, 3, 10, 6, 5, 14, 14)
        self.assertEqual(agent.state_key(a), (5, 5, 16))
        self.assertEqual(agent.state_key(a), agent.state_key(b))

    def test_neighborhood_bit_order_and_agent_position(self):
        agent = DynamicQAgent(encoding="local")
        self.assertEqual(agent.state_key((5, 5, 4, 4, 5, 4, 6, 6)), (5, 5, 131))
        self.assertEqual(agent.state_key((5, 5, 7, 5)), (5, 5, 0))
        self.assertNotEqual(agent.state_key((5, 5, 7, 5)), agent.state_key((4, 5, 7, 5)))

    def test_updates_are_shared_across_equivalent_observations(self):
        agent = DynamicQAgent(alpha=1, encoding="local")
        a, b = (5, 5, 6, 5, 12, 12), (5, 5, 1, 1, 6, 5)
        agent.update(a, 3, -20, (6, 5, 6, 5, 12, 12), True)
        self.assertEqual(agent.values(b)[3], -20)
        self.assertEqual(len(agent.q), 1)

    def test_local_save_roundtrip_and_encoding_metadata(self):
        agent = DynamicQAgent(encoding="local")
        env = DynamicRestaurantEnv(n_robots=3)
        state = (5, 5, 4, 4, 6, 5, 6, 6)
        agent.update(state, 0, -20, state, True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local.npz"
            agent.save(path, env)
            loaded = DynamicQAgent.load(path, env)
            self.assertEqual(loaded.encoding, "local")
            self.assertEqual(loaded.state_key(state), (5, 5, 145))
            np.testing.assert_array_equal(loaded.values(state), agent.values(state))

    def test_same_prior_gives_same_baseline_and_evaluation_does_not_learn(self):
        prior = np.random.default_rng(2).random((16, 16, 4))
        full, local = DynamicQAgent(prior=prior), DynamicQAgent(prior=prior, encoding="local")
        a, rows_a = evaluate(full, 3, 10, 777, 30)
        b, rows_b = evaluate(local, 3, 10, 777, 30)
        self.assertEqual(rows_a, rows_b)
        self.assertEqual(len(local.q), 0)
        self.assertEqual(a["success_rate"], b["success_rate"])


if __name__ == "__main__":
    unittest.main()

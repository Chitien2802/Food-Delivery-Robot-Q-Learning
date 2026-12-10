import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from gymnasium.utils.env_checker import check_env

from restaurant_delivery.dynamic_environment import DynamicRestaurantEnv
from restaurant_delivery.dynamic_q_learning import DynamicQAgent
from restaurant_delivery.dynamic import evaluate


class DynamicTests(unittest.TestCase):
    def transition(self, old_agent, old_robot, action, next_robot):
        env = DynamicRestaurantEnv()
        env.reset(seed=1)
        env.agent_pos = old_agent
        env.robot_positions = [old_robot]
        with patch.object(env, "_propose_robot_moves", return_value=[next_robot]):
            result = env.step(action)
        return env, result

    def test_same_cell_collision(self):
        _, (_, reward, term, trunc, info) = self.transition((1, 1), (3, 1), 3, (2, 1))
        self.assertEqual(reward, -20)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertFalse(info["is_success"])

    def test_edge_swap_collision(self):
        _, (_, reward, term, _, _) = self.transition((1, 1), (2, 1), 3, (1, 1))
        self.assertEqual(reward, -20)
        self.assertTrue(term)

    def test_robot_hits_agent_after_static_block(self):
        _, (_, reward, term, _, info) = self.transition((1, 1), (2, 1), 0, (1, 1))
        self.assertEqual(reward, -20)
        self.assertTrue(term)
        self.assertEqual(info["static_collisions"], 1)

    def test_enter_vacated_cell_is_safe(self):
        env, (_, reward, term, _, _) = self.transition((1, 1), (2, 1), 3, (3, 1))
        self.assertEqual(env.agent_pos, (2, 1))
        self.assertEqual(reward, -1)
        self.assertFalse(term)

    def test_goal_collision_overrides_delivery(self):
        _, (_, reward, term, _, info) = self.transition((13, 14), (14, 13), 3, (14, 14))
        self.assertEqual(reward, -20)
        self.assertTrue(term)
        self.assertFalse(info["is_success"])

    def test_robot_conflicts_cascade_and_swap(self):
        resolve = DynamicRestaurantEnv.resolve_robot_conflicts
        old = [(1, 1), (2, 1), (3, 1)]
        self.assertEqual(resolve(old, [(2, 1), (3, 1), (3, 1)]), old)
        self.assertEqual(resolve(old[:2], [(2, 1), (1, 1)]), old[:2])
        self.assertEqual(resolve([(1, 1), (3, 1)], [(2, 1), (2, 1)]), [(1, 1), (3, 1)])

    def test_gym_contract_and_determinism(self):
        env = DynamicRestaurantEnv(n_robots=4)
        check_env(env, skip_render_check=True)
        other = DynamicRestaurantEnv(n_robots=4)
        np.testing.assert_array_equal(env.reset(seed=123)[0], other.reset(seed=123)[0])
        for action in [3, 1, 2, 0] * 10:
            a, b = env.step(action), other.step(action)
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1:], b[1:])
            self.assertEqual(len(set(env.robot_positions)), 4)
            self.assertTrue(all(env._is_free(pos) for pos in env.robot_positions))
            if a[2] or a[3]:
                break

    def test_sparse_terminal_and_save_roundtrip(self):
        agent = DynamicQAgent(alpha=0.5, prior=np.ones((16, 16, 4)) * 10)
        state, nxt = (1, 1, 2, 1), (2, 1, 1, 1)
        agent.update(state, 3, -20, nxt, True)
        self.assertEqual(agent.values(state)[3], -5)
        self.assertEqual(len(agent.q), 1)
        env = DynamicRestaurantEnv()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            agent.save(path, env)
            loaded = DynamicQAgent.load(path, env)
            np.testing.assert_array_equal(loaded.values(state), agent.values(state))
            with self.assertRaises(ValueError):
                DynamicQAgent.load(path, DynamicRestaurantEnv(n_robots=2))
        before = {k: v.copy() for k, v in agent.q.items()}
        evaluate(agent, 1, 2, 100, 5)
        self.assertEqual(set(before), set(agent.q))
        for k in before:
            np.testing.assert_array_equal(before[k], agent.q[k])

    def test_multiple_robot_rollouts_and_serialization(self):
        for count in (3, 4, 5):
            with self.subTest(robots=count):
                env = DynamicRestaurantEnv(n_robots=count, max_steps=40)
                rng = np.random.default_rng(71)
                agent = DynamicQAgent(seed=71)
                for seed in range(10):
                    state, _ = env.reset(seed=seed)
                    self.assertEqual(state.shape, (2 + 2 * count,))
                    self.assertNotIn(env.start_pos, env.robot_positions)
                    self.assertNotIn(env.goal_pos, env.robot_positions)
                    while True:
                        action = int(rng.integers(4))
                        nxt, reward, term, trunc, _ = env.step(action)
                        agent.update(state, action, reward, nxt, term)
                        self.assertTrue(env.observation_space.contains(nxt))
                        self.assertEqual(len(set(env.robot_positions)), count)
                        self.assertTrue(all(env._is_free(p) for p in env.robot_positions))
                        state = nxt
                        if term or trunc:
                            break
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "dynamic.npz"
                    agent.save(path, env)
                    loaded = DynamicQAgent.load(path, env)
                    self.assertEqual(set(agent.q), set(loaded.q))
                    for key in agent.q:
                        np.testing.assert_array_equal(agent.q[key], loaded.q[key])
                env.close()

    def test_five_robot_api(self):
        env = DynamicRestaurantEnv(n_robots=5)
        check_env(env, skip_render_check=True)
        for invalid in (0, 6, True, 2.5):
            with self.assertRaises(ValueError):
                DynamicRestaurantEnv(n_robots=invalid)


if __name__ == "__main__":
    unittest.main()

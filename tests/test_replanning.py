import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from restaurant_delivery.dynamic_environment import DynamicRestaurantEnv
from restaurant_delivery.environment import DELTAS
from restaurant_delivery.replanning import ReplanningController, ReplanningQAgent


def open_layout(start=(2, 2), goal=(5, 2)):
    rows = [["."] * 16 for _ in range(16)]
    for i in range(16):
        rows[0][i] = rows[15][i] = rows[i][0] = rows[i][15] = "#"
    rows[start[1]][start[0]] = "K"
    rows[goal[1]][goal[0]] = "G"
    return tuple("".join(row) for row in rows)


class ReplanningTests(unittest.TestCase):
    def test_front_robot_forces_a_real_alternative_path(self):
        env = DynamicRestaurantEnv(layout=open_layout())
        planner = ReplanningController(env)
        state = (2, 2, 3, 2)
        decision = planner.decide(state)
        self.assertTrue(decision["blocked_shortest"])
        self.assertNotIn(3, decision["choices"])
        self.assertEqual(set(decision["choices"]), {0, 1})
        for action in decision["choices"]:
            route = planner.route(state, action, decision)
            self.assertEqual(route[-1], (5, 2))
            self.assertNotIn((3, 2), route)
            self.assertEqual(len(route) - 1, 5)  # Shortest snapshot detour.

    def test_safe_choices_survive_all_one_step_robot_proposals(self):
        env = DynamicRestaurantEnv(n_robots=2)
        planner = ReplanningController(env)
        env.reset(seed=42)
        env.agent_pos = (1, 1)
        old = [(3, 1), (4, 2)]
        state = (1, 1, 3, 1, 4, 2)
        decision = planner.decide(state)
        self.assertEqual(decision["tier"], "safe")
        self.assertEqual(decision["choices"], [1])
        options = [[pos] + [p for _, p in planner.neighbors[pos]] for pos in old]
        for proposed in itertools.product(*options):
            env.reset(seed=42)
            env.robot_positions = old.copy()
            resolved = env.resolve_robot_conflicts(old, proposed)
            with patch.object(env, "_propose_robot_moves", return_value=resolved):
                _, reward, term, _, _ = env.step(1)
            self.assertEqual(reward, -1)
            self.assertFalse(term)

    def test_does_not_read_or_advance_future_rng(self):
        env = DynamicRestaurantEnv(n_robots=3)
        state, _ = env.reset(seed=42)
        before = repr(env.np_random.bit_generator.state)
        planner = ReplanningController(env)
        planner.decide(state)
        self.assertEqual(before, repr(env.np_random.bit_generator.state))

    def test_trap_is_reported_without_wait_or_guarantee(self):
        env = DynamicRestaurantEnv(n_robots=4, layout=open_layout())
        planner = ReplanningController(env)
        decision = planner.decide((2, 2, 2, 1, 2, 3, 1, 2, 3, 2))
        self.assertTrue(decision["no_open_neighbor"])
        self.assertEqual(decision["tier"], "minimum_risk")
        self.assertTrue(all(0 <= a < 4 for a in decision["choices"]))

    def test_bootstrap_only_over_next_admissible_actions(self):
        agent = ReplanningQAgent(alpha=1, gamma=0.9, encoding="local")
        state, nxt = (1, 1, 8, 8), (2, 1, 8, 8)
        agent.q[agent.state_key(nxt)] = np.array([1000., 10., 5., 2.])
        agent.update_constrained(state, 3, -1, nxt, False, [1, 2])
        self.assertEqual(agent.values(state)[3], 8)
        agent.update_constrained(state, 3, -20, nxt, True, [])
        self.assertEqual(agent.values(state)[3], -20)

    def test_exploration_stays_inside_choices_and_model_roundtrip(self):
        agent = ReplanningQAgent(encoding="local")
        state = (1, 1, 3, 1)
        self.assertEqual({agent.select_constrained(state, [1, 3], 1) for _ in range(100)}, {1, 3})
        agent.update_constrained(state, 1, 100, state, True, [])
        env = DynamicRestaurantEnv()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hybrid.npz"
            agent.save(path, env)
            loaded = ReplanningQAgent.load(path, env)
            np.testing.assert_array_equal(agent.values(state), loaded.values(state))

    def test_rewards_remain_the_users_exact_values(self):
        # All invalid attempts are still penalized by the environment. The
        # controller may prevent these attempts, but does not rewrite rewards.
        env = DynamicRestaurantEnv(layout=open_layout(start=(0, 2)))
        env.reset(seed=42)
        with patch.object(env, "_propose_robot_moves", return_value=env.robot_positions):
            self.assertEqual(env.step(2)[1], -5)
        env = DynamicRestaurantEnv()
        env.reset(seed=42)
        env.robot_positions = [(10, 10)]
        with patch.object(env, "_propose_robot_moves", return_value=[(10, 10)]):
            self.assertEqual(env.step(0)[1], -10)
            self.assertEqual(env.step(3)[1], -1)
            env.agent_pos = (13, 14)
            self.assertEqual(env.step(3)[1], 100)
        env.reset(seed=42)
        env.robot_positions = [(2, 1)]
        with patch.object(env, "_propose_robot_moves", return_value=[(2, 1)]):
            _, reward, term, _, _ = env.step(3)
            self.assertEqual(reward, -20)
            self.assertTrue(term)

    def test_frozen_front_blocker_detour_reaches_customer(self):
        env = DynamicRestaurantEnv(layout=open_layout())
        planner = ReplanningController(env)
        agent = ReplanningQAgent(encoding="local")
        state, _ = env.reset(seed=42)
        env.robot_positions = [(3, 2)]
        state = env.gen_obs()
        positions = [tuple(state[:2])]
        for _ in range(20):
            decision = planner.decide(state)
            action = agent.select_constrained(state, decision["choices"], 0)
            with patch.object(env, "_propose_robot_moves", return_value=[(3, 2)]):
                state, _, term, trunc, info = env.step(action)
            positions.append(tuple(state[:2]))
            if term or trunc:
                break
        self.assertTrue(info["is_success"])
        self.assertNotIn((3, 2), positions)
        self.assertEqual(info["dynamic_collisions"], 0)

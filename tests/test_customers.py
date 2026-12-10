import contextlib
import csv
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from gymnasium.utils.env_checker import check_env

from restaurant_delivery.customer_agent import CustomerQAgent
from restaurant_delivery.customer_environment import CUSTOMERS, CustomerDeliveryEnv, customer_schedule
from restaurant_delivery.delivery_second import demo
from restaurant_delivery.replanning import ReplanningController


class CustomerTests(unittest.TestCase):
    def test_twenty_random_trips_are_balanced_without_adjacent_repeat(self):
        schedule = customer_schedule(20, 42)
        self.assertEqual(Counter(schedule), {0: 5, 1: 5, 2: 5, 3: 5})
        self.assertTrue(all(a != b for a, b in zip(schedule, schedule[1:])))
        self.assertEqual(schedule, customer_schedule(20, 42))
        self.assertNotEqual(schedule, customer_schedule(20, 43))

    def test_environment_api_and_all_destinations_reachable(self):
        env = CustomerDeliveryEnv(n_robots=3)
        check_env(env, skip_render_check=True)
        for customer, goal in enumerate(CUSTOMERS):
            obs, info = env.reset(seed=42, options={"customer_id": customer})
            self.assertEqual(int(obs[-1]), customer)
            self.assertEqual(info["customer_id"], customer + 1)
            self.assertEqual(env.goal_pos, goal)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(sum(row.count("G") for row in env.layout), 1)
            self.assertTrue(env.shortest_path())
            self.assertEqual(ReplanningController(env).goal, goal)
        for invalid in (-1, 4, True, 1.5):
            with self.assertRaises(ValueError):
                env.reset(options={"customer_id": invalid})
        env.close()

    def test_only_active_table_terminates_and_receives_reward(self):
        env = CustomerDeliveryEnv(n_robots=1)
        for customer, expected_reward, expected_term in ((1, -1, False), (0, 100, True)):
            env.reset(seed=42, options={"customer_id": customer})
            env.agent_pos = (5, 2)
            env.robot_positions = [(14, 14)]
            with patch.object(env, "_propose_robot_moves", return_value=[(14, 14)]):
                _, reward, term, _, info = env.step(1)
            self.assertEqual(reward, expected_reward)
            self.assertEqual(term, expected_term)
            self.assertEqual(info["is_success"], expected_term)

    def test_q_values_are_separate_for_each_destination(self):
        agent = CustomerQAgent(alpha=1)
        a = (1, 1, 10, 10, 0)
        b = (1, 1, 10, 10, 1)
        self.assertEqual(agent.state_key(a), (1, 1, 0, 0))
        agent.update_constrained(a, 3, 100, a, True, [])
        self.assertEqual(agent.values(a)[3], 100)
        self.assertEqual(agent.values(b)[3], 0)

    def test_model_roundtrip_and_goal_layout_independence(self):
        env = CustomerDeliveryEnv(n_robots=1)
        agent = CustomerQAgent()
        state, _ = env.reset(seed=42, options={"customer_id": 3})
        agent.update_constrained(state, 1, -1, state, False, [0, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            agent.save(path, env)
            env.reset(seed=1, options={"customer_id": 0})
            loaded = CustomerQAgent.load(path, env)
            np.testing.assert_array_equal(agent.values(state), loaded.values(state))

    def test_auto_demo_twenty_trips_logs_each_customer_five_times(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            env = CustomerDeliveryEnv(n_robots=1)
            model = output / "four_customer_q_table.npz"
            CustomerQAgent().save(model, env)
            args = SimpleNamespace(robots=1, max_steps=3, seed=42, output=output,
                                   demo_episodes=20, fps=6, pause_seconds=0, headless=True)
            with contextlib.redirect_stdout(io.StringIO()):
                demo(args, model, CustomerDeliveryEnv, CustomerQAgent)
            summary = json.loads((output / "demo_summary.json").read_text())
            self.assertTrue(summary["finished_all"])
            self.assertEqual(summary["completed_episodes"], 20)
            for customer in summary["per_customer"].values():
                self.assertEqual(customer["completed_episodes"], 5)
            with (output / "demo_trajectory.csv").open() as stream:
                trace = list(csv.DictReader(stream))
            for episode in range(1, 21):
                first = next(row for row in trace if int(row["episode"]) == episode)
                route = json.loads(first["planned_snapshot_route"])
                self.assertEqual(route[-1], [int(first["goal_x"]), int(first["goal_y"])])


if __name__ == "__main__":
    unittest.main()

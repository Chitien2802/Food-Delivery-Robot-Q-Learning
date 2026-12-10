import unittest

from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

from restaurant_delivery import Action, RestaurantDeliveryEnv


class RestaurantTests(unittest.TestCase):
    def test_gymnasium_contract(self):
        env = RestaurantDeliveryEnv()
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    def test_four_directions_and_exclusive_step_reward(self):
        env = RestaurantDeliveryEnv()
        env.reset()
        for action, position in [(Action.RIGHT, (2, 1)), (Action.DOWN, (2, 2)), (Action.LEFT, (1, 2)), (Action.UP, (1, 1))]:
            obs, reward, term, trunc, _ = env.step(action)
            self.assertEqual(tuple(obs), position)
            self.assertEqual(reward, -1)
            self.assertFalse(term or trunc)

    def test_walls_tables_plants(self):
        env = RestaurantDeliveryEnv()
        env.reset()
        for origin, action in [((1, 1), Action.UP), ((2, 3), Action.RIGHT), ((1, 6), Action.RIGHT)]:
            env.agent_pos = origin  # Arrange a specific collision independently of navigation.
            obs, reward, term, trunc, info = env.step(action)
            self.assertEqual(tuple(obs), origin)
            self.assertEqual(reward, -10)
            self.assertEqual(info["event"], "static_collision")
            self.assertFalse(term or trunc)
        self.assertEqual(info["static_collisions"], 3)

    def test_out_of_bounds_before_grid_access(self):
        layout = ["." * 16 for _ in range(16)]
        layout[0] = "K" + "." * 15
        layout[15] = "." * 15 + "G"
        env = RestaurantDeliveryEnv(layout=layout)
        env.reset()
        obs, reward, term, trunc, info = env.step(Action.LEFT)
        self.assertEqual(tuple(obs), (0, 0))
        self.assertEqual(reward, -5)
        self.assertEqual(info["out_of_bounds"], 1)
        self.assertFalse(term or trunc)

    def test_bfs_delivery_and_final_step_priority(self):
        probe = RestaurantDeliveryEnv()
        path = probe.shortest_path()
        self.assertEqual(len(path), 26)  # Manhattan lower bound is attained.
        env = RestaurantDeliveryEnv(max_steps=len(path))
        env.reset()
        rewards = []
        for action in path:
            obs, reward, term, trunc, info = env.step(action)
            rewards.append(reward)
        self.assertEqual(tuple(obs), (14, 14))
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(rewards[-1], 100)
        self.assertEqual(sum(rewards), 75)
        self.assertFalse(info["has_food"])
        with self.assertRaises(ResetNeeded):
            env.step(0)

    def test_timeout_and_reset(self):
        env = RestaurantDeliveryEnv(max_steps=2)
        env.reset()
        env.step(Action.UP)
        _, _, term, trunc, info = env.step(Action.UP)
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(info["end_reason"], "timeout")
        obs, info = env.reset()
        self.assertEqual(tuple(obs), (1, 1))
        self.assertEqual(info["steps"], 0)
        self.assertEqual(info["static_collisions"], 0)
        self.assertEqual(info["episode_return"], 0)

    def test_invalid_actions_and_reset_required(self):
        env = RestaurantDeliveryEnv()
        with self.assertRaises(ResetNeeded):
            env.step(0)
        env.reset()
        for action in (-1, 4, "UP", 1.5):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual(env.step_count, 0)

    def test_unreachable_map_rejected(self):
        layout = ["#" * 16 for _ in range(16)]
        layout[1] = "#K" + "#" * 14
        layout[14] = "#" * 14 + "G#"
        with self.assertRaises(ValueError):
            RestaurantDeliveryEnv(layout=layout)


if __name__ == "__main__":
    unittest.main()

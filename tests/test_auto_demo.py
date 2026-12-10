import contextlib
import csv
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from restaurant_delivery.delivery_second import demo
from restaurant_delivery.dynamic_environment import DynamicRestaurantEnv
from restaurant_delivery.replanning import ReplanningQAgent


class AutoDemoTests(unittest.TestCase):
    def make_model(self, root):
        env = DynamicRestaurantEnv()
        path = root / "hybrid_q_table.npz"
        ReplanningQAgent().save(path, env)
        env.close()
        return path

    def test_twenty_episodes_auto_reset_logs_and_no_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = self.make_model(root)
            before = hashlib.sha256(model.read_bytes()).hexdigest()
            args = SimpleNamespace(robots=1, max_steps=3, seed=42, output=root,
                                   demo_episodes=20, fps=6, pause_seconds=0, headless=True)
            with contextlib.redirect_stdout(io.StringIO()):
                demo(args, model)
            summary = json.loads((root / "demo_summary.json").read_text())
            with (root / "demo_episodes.csv").open() as stream:
                episodes = list(csv.DictReader(stream))
            with (root / "demo_trajectory.csv").open() as stream:
                trace = list(csv.DictReader(stream))
            self.assertEqual(len(episodes), 20)
            self.assertEqual([int(r["environment_seed"]) for r in episodes], list(range(42, 62)))
            self.assertEqual(summary["completed_episodes"], 20)
            self.assertTrue(summary["finished_all"])
            self.assertFalse(summary["model_updated"])
            self.assertEqual(before, hashlib.sha256(model.read_bytes()).hexdigest())
            for row in episodes:
                rewards = [float(t["reward"]) for t in trace if t["episode"] == row["episode"]]
                self.assertEqual(len(rewards), int(row["steps"]))
                self.assertEqual(sum(rewards), float(row["episode_return"]))
            self.assertTrue((root / "demo_final.png").is_file())

    def test_early_exit_saves_partial_without_counting_as_completed(self):
        import pygame
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = self.make_model(root)
            args = SimpleNamespace(robots=1, max_steps=10, seed=42, output=root,
                                   demo_episodes=20, fps=6, pause_seconds=0, headless=False)
            with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}), \
                 patch("pygame.event.get", return_value=[pygame.event.Event(pygame.QUIT)]), \
                 patch("pygame.time.Clock", return_value=Mock(tick=Mock(return_value=16))), \
                 contextlib.redirect_stdout(io.StringIO()):
                demo(args, model)
            summary = json.loads((root / "demo_summary.json").read_text())
            self.assertEqual(summary["completed_episodes"], 0)
            self.assertFalse(summary["finished_all"])
            self.assertEqual(summary["partial_episode"]["steps"], 0)
            with (root / "demo_episodes.csv").open() as stream:
                self.assertEqual(list(csv.DictReader(stream)), [])

    def test_real_window_event_loop_auto_finishes(self):
        # Real SDL event calls with a dummy display catch missing display.init
        # that a headless-only test cannot detect. Clock is virtual for speed.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = self.make_model(root)
            args = SimpleNamespace(robots=1, max_steps=3, seed=42, output=root,
                                   demo_episodes=2, fps=6, pause_seconds=0, headless=False)
            with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}), \
                 patch("pygame.time.Clock", return_value=Mock(tick=Mock(return_value=200))), \
                 contextlib.redirect_stdout(io.StringIO()):
                demo(args, model)
            summary = json.loads((root / "demo_summary.json").read_text())
            self.assertTrue(summary["finished_all"])
            self.assertEqual(summary["completed_episodes"], 2)


if __name__ == "__main__":
    unittest.main()

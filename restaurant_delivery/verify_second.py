"""Controlled front-blocker regression, separate from random evaluations."""

import argparse
import json
import os
from pathlib import Path

from .delivery_second import DEFAULT_OUTPUT, trace_row
from .dynamic_environment import DynamicRestaurantEnv
from .replanning import ReplanningController, ReplanningQAgent
from .train import write_csv


class FrozenObstaclesTestEnv(DynamicRestaurantEnv):
    """Test fixture only: obstacle robots take STAY every step."""

    def _propose_robot_moves(self):
        return list(self.robot_positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    env = FrozenObstaclesTestEnv(n_robots=3, render_mode="rgb_array")
    env.stage_title = "CONTROLLED TEST | front blocker takes STAY"
    env.legend = "R: delivery | D: frozen TEST obstacles | Gold: route"
    env.controls = "Regression fixture only; training uses RANDOM moving robots"
    try:
        agent = ReplanningQAgent.load(args.output / "hybrid_q_table.npz", env)
        planner = ReplanningController(env)
        env.reset(seed=42)
        env.robot_positions = [(2, 1), (13, 1), (1, 14)]
        state = env.gen_obs()
        rows = []
        first = planner.decide(state)
        assert first["blocked_shortest"] and 3 not in first["choices"]
        while True:
            decision = planner.decide(state)
            action = agent.select_constrained(state, decision["choices"], 0)
            route = planner.route(state, action, decision)
            env.planned_route = route
            if not rows:
                frame = env.render()
                pygame.image.save(pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), str(args.output / "front_blocked_before.png"))
            nxt, reward, term, trunc, info = env.step(action)
            rows.append(trace_row(1, state, action, nxt, reward, info, decision, route))
            state = nxt
            if term or trunc:
                break
        assert rows[0]["action"] == "DOWN"
        assert info["is_success"] and info["dynamic_collisions"] == 0
        write_csv(args.output / "front_blocked_test_trajectory.csv", rows)
        result = {"controlled_fixture": True, "obstacle_motion": "all STAY, only for this regression",
                  "initial_front_cell": [2, 1], "first_action": rows[0]["action"],
                  "first_admissible_actions": first["choices"],
                  "passed": True, **info}
        (args.output / "front_blocked_test_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        frame = env.render()
        pygame.image.save(pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), str(args.output / "front_blocked_after.png"))
        print(json.dumps(result, indent=2))
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()

"""Manual navigation or a reproducible BFS verification run."""

import argparse
import csv
import json
import os
from pathlib import Path

from .environment import DEFAULT_OUTPUT, RestaurantDeliveryEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["manual", "bfs", "learned"], default="manual")
    parser.add_argument("--model", type=Path, default=DEFAULT_OUTPUT / "q_learning" / "seed_42" / "q_table.npz")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.headless:
        if args.mode == "manual":
            parser.error("--headless requires --mode bfs or learned")
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    import pygame

    args.output.mkdir(parents=True, exist_ok=True)
    env = RestaurantDeliveryEnv(
        render_mode="rgb_array" if args.headless else "human",
        max_steps=args.max_steps,
    )
    agent = None
    if args.mode == "learned":
        from .q_learning import QLearningAgent
        agent = QLearningAgent.load(args.model, env)
    records = []
    episode = 0
    bindings = {
        pygame.K_UP: 0, pygame.K_w: 0, pygame.K_DOWN: 1, pygame.K_s: 1,
        pygame.K_LEFT: 2, pygame.K_a: 2, pygame.K_RIGHT: 3, pygame.K_d: 3,
    }
    try:
        obs, info = env.reset(seed=42)
        frame = env.render()
        pygame.image.save(pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), str(args.output / "restaurant_initial.png"))
        path = env.shortest_path()
        index, done, running = 0, False, True
        clock = pygame.time.Clock()
        while running:
            action = None
            events = [] if args.headless else pygame.event.get()
            for event in events:
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        action = None
                        obs, info = env.reset(seed=42)
                        episode += 1
                        index, done = 0, False
                    elif args.mode == "manual" and not done:
                        # One transition per frame prevents extra moves after a reset/termination.
                        action = bindings.get(event.key)
            if not running:
                break
            if args.mode == "bfs" and not done and index < len(path):
                action = path[index]
                index += 1
            elif args.mode == "learned" and not done:
                action = agent.select_action(obs, epsilon=0)
            if action is not None and not done:
                before = obs.tolist()
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                records.append({
                    "episode": episode, "step": info["steps"],
                    "x_before": before[0], "y_before": before[1],
                    "action": action, "x": int(obs[0]), "y": int(obs[1]),
                    "reward": reward, "event": info["event"],
                    "terminated": terminated, "truncated": truncated,
                })
                if done:
                    print(json.dumps(info))
            if args.mode != "manual" and done:
                break
            if not args.headless:
                clock.tick(8 if args.mode != "manual" else 30)
        frame = env.render()
        pygame.image.save(pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), str(args.output / "restaurant_final.png"))
        summary = {
            "mode": args.mode, "algorithm": {"bfs": "BFS reference (not Q-learning)", "learned": "Q-learning greedy policy", "manual": "manual"}[args.mode],
            "grid_size": [16, 16], "max_steps": env.max_steps,
            "bfs_shortest_steps": len(path), "episodes_started": episode + 1,
            "transitions_recorded": len(records), "last_episode": info,
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with (args.output / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = ["episode", "step", "x_before", "y_before", "action", "x", "y", "reward", "event", "terminated", "truncated"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        print(f"Output: {args.output}")
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()

"""Train, evaluate or demonstrate the dynamic restaurant task."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .dynamic_environment import DynamicRestaurantEnv
from .dynamic_q_learning import DynamicQAgent
from .q_learning import QLearningAgent
from .train import plot_curves, write_csv


DEFAULT_DYNAMIC_OUTPUT = Path(r"D:\4 semester\RL\output\my restaurant_delivery")


def evaluate(agent, n_robots, episodes, seed, max_steps):
    env = DynamicRestaurantEnv(n_robots=n_robots, max_steps=max_steps)
    rows = []
    agent.base.rng = np.random.default_rng(seed)
    try:
        for i in range(episodes):
            state, _ = env.reset(seed=seed + i)
            unseen, steps = 0, 0
            while True:
                unseen += int(agent.state_key(state) not in agent.q)
                action = agent.select_action(state, 0)
                state, _, term, trunc, info = env.step(action)
                steps += 1
                if term or trunc:
                    rows.append({"episode": i + 1, "seed": seed + i, "unseen_state_steps": unseen, **info})
                    break
    finally:
        env.close()
    successful = [row for row in rows if row["is_success"]]
    summary = {
        "episodes": episodes, "n_robots": n_robots, "epsilon": 0,
        "state_encoding": agent.encoding,
        "success_rate": len(successful) / episodes,
        "dynamic_collision_rate": sum(r["dynamic_collisions"] for r in rows) / episodes,
        "timeout_rate": sum(r["end_reason"] == "timeout" for r in rows) / episodes,
        "mean_success_steps": float(np.mean([r["steps"] for r in successful])) if successful else None,
        "mean_return": float(np.mean([r["episode_return"] for r in rows])),
        "static_collisions": sum(r["static_collisions"] for r in rows),
        "unseen_state_fraction": sum(r["unseen_state_steps"] for r in rows) / sum(r["steps"] for r in rows),
        "static_bfs_lower_bound": len(env.shortest_path()),
        "scope": "fixed map, randomized obstacle starts/moves; static BFS is only a lower bound, not a dynamic optimality guarantee",
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "evaluate", "demo"], default="train")
    parser.add_argument("--robots", type=int, choices=[1, 2, 3, 4, 5], default=3,
                        help="Number of random obstacle robots, excluding the delivery agent")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoding", choices=["full", "local"], default="full")
    parser.add_argument("--eval-seed", type=int, help="First evaluation environment/policy seed; default training seed + 1000000")
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-decay", type=float, default=0.9997)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--prior", type=Path, help="Optional static q_table.npz for transfer initialization")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path,
                        help="Output folder; 3/4/5-robot experiments default to separate subfolders")
    args = parser.parse_args()
    if min(args.episodes, args.eval_episodes, args.max_steps) < 1 or args.seed < 0 or (args.eval_seed is not None and args.eval_seed < 0):
        parser.error("episode/step counts must be positive and seed nonnegative")
    if not 0 <= args.epsilon_min <= 1 or not 0 < args.epsilon_decay <= 1:
        parser.error("Invalid epsilon schedule")
    evaluation_seed = args.eval_seed if args.eval_seed is not None else args.seed + 1000000
    output = args.output or (DEFAULT_DYNAMIC_OUTPUT / f"local_robots_{args.robots}_seed_{args.seed}"
                             if args.encoding == "local" else
                             DEFAULT_DYNAMIC_OUTPUT / f"robots_{args.robots}_seed_{args.seed}"
                             if args.robots >= 3 else DEFAULT_DYNAMIC_OUTPUT)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Mode: {args.mode} | Dynamic robots: {args.robots}", flush=True)
    print(f"Output directory: {output.resolve()}", flush=True)
    if args.mode == "train":
        print("Model, logs and plots will be saved after training completes.", flush=True)
    model = args.model or output / "dynamic_q_table.npz"
    if args.mode == "demo":
        run_demo(args, model, output)
        return
    env = DynamicRestaurantEnv(n_robots=args.robots, max_steps=args.max_steps)
    try:
        if args.mode == "evaluate":
            agent = DynamicQAgent.load(model, env, args.seed)
        else:
            prior = QLearningAgent.load(args.prior, env).q if args.prior else None
            agent = DynamicQAgent(args.alpha, args.gamma, args.seed, prior, args.encoding)
            baseline = DynamicQAgent(args.alpha, args.gamma, args.seed, prior, args.encoding)
            started = time.perf_counter()
            rows, epsilon = [], 1.0
            for episode in range(1, args.episodes + 1):
                state, _ = env.reset(seed=args.seed + episode)
                while True:
                    action = agent.select_action(state, epsilon)
                    nxt, reward, term, trunc, info = env.step(action)
                    agent.update(state, action, reward, nxt, term)
                    state = nxt
                    if term or trunc:
                        rows.append({"episode": episode, "epsilon": epsilon, **info})
                        break
                epsilon = max(args.epsilon_min, epsilon * args.epsilon_decay)
                if episode % max(1, args.episodes // 10) == 0:
                    recent = rows[-100:]
                    print(f"Episode {episode}/{args.episodes} | epsilon={epsilon:.3f} | last-100 success={np.mean([r['is_success'] for r in recent]):.0%} | states={len(agent.q)}", flush=True)
            agent.save(output / "dynamic_q_table.npz", env)
            # Sparse table: one row per observed full state, never allocate
            # the Cartesian product of all possible robot positions.
            state_columns = ["agent_x", "agent_y"] + (["local_obstacle_mask"] if args.encoding == "local" else
                            [f"D{i + 1}_{axis}" for i in range(args.robots) for axis in ("x", "y")])
            with (output / "q_table.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(state_columns + ["UP", "DOWN", "LEFT", "RIGHT"])
                writer.writerows((*key, *values) for key, values in agent.q.items())
            write_csv(output / "training.csv", rows)
            plot_curves(rows, output, title="Q-learning: dynamic restaurant")
            config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            config.update(output=str(output), elapsed_training_seconds=time.perf_counter() - started,
                          state_encoding=args.encoding, q_states=len(agent.q),
                          initialization="static transfer" if args.prior else "zeros",
                          evaluation_seed_start=evaluation_seed,
                          observation_limitation="local encoding aliases distinct full states; Markov property and exact tabular convergence are not guaranteed" if args.encoding == "local" else None)
            (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            baseline_summary, baseline_rows = evaluate(baseline, args.robots, args.eval_episodes, evaluation_seed, args.max_steps)
            write_csv(output / "baseline_evaluation.csv", baseline_rows)
            (output / "baseline_evaluation.json").write_text(json.dumps(baseline_summary, indent=2), encoding="utf-8")
        summary, rows = evaluate(agent, args.robots, args.eval_episodes, evaluation_seed, args.max_steps)
        write_csv(output / "evaluation.csv", rows)
        (output / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        baseline_path = output / "baseline_evaluation.json"
        if args.mode == "train" and baseline_path.exists():
            baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))
            comparison = {
                "n_robots": args.robots,
                "baseline_success_rate": baseline_summary["success_rate"],
                "trained_success_rate": summary["success_rate"],
                "success_change_percentage_points": 100 * (summary["success_rate"] - baseline_summary["success_rate"]),
                "baseline_mean_return": baseline_summary["mean_return"],
                "trained_mean_return": summary["mean_return"],
                "unseen_state_fraction": summary["unseen_state_fraction"],
                "note": "Paired environment seeds, one training seed. Training curves also reflect epsilon decay; improvement is not inferred from training curves alone.",
            }
            (output / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
            print("Success change vs initialization: "
                  f"{comparison['success_change_percentage_points']:+.2f} percentage points", flush=True)
        print(f"Output: {output}")
    finally:
        env.close()


def run_demo(args, model, output):
    import pygame
    env = DynamicRestaurantEnv(n_robots=args.robots, max_steps=args.max_steps, render_mode="human")
    env.controls = "Greedy Q policy | R: new episode | Esc: quit and save"
    rows = []
    try:
        agent = DynamicQAgent.load(model, env, args.seed)
        state, info = env.reset(seed=args.seed)
        clock = pygame.time.Clock()
        running, done, episode = True, False, 1
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    episode += 1
                    state, info = env.reset(seed=args.seed + episode - 1)
                    done = False
            if running and not done:
                before = state.tolist()
                action = agent.select_action(state, 0)
                state, reward, term, trunc, info = env.step(action)
                rows.append({"episode": episode, "state": json.dumps(before), "action": action,
                             "next_state": json.dumps(state.tolist()), "reward": reward, **info})
                done = term or trunc
                if done:
                    print(json.dumps(info))
            clock.tick(6)
        if rows:
            write_csv(output / "demo_trajectory.csv", rows)
        frame = env.render()
        pygame.image.save(pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), str(output / "dynamic_demo_final.png"))
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()

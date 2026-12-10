"""Train/demo: one order per trip, four customer stops in random order."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .customer_agent import CustomerQAgent
from .customer_environment import CUSTOMERS, CustomerDeliveryEnv, customer_schedule
from .delivery_second import DEFAULT_OUTPUT as SECOND_OUTPUT, demo, trace_row
from .replanning import ReplanningController
from .train import plot_curves, write_csv


DEFAULT_OUTPUT = SECOND_OUTPUT / "four_customers"


def evaluate_customers(agent, episodes, seed, robots, max_steps, planner_only=False, trace_path=None):
    env = CustomerDeliveryEnv(n_robots=robots, max_steps=max_steps)
    schedule = customer_schedule(episodes, seed)
    agent.base.rng = np.random.default_rng(seed)
    tie_rng = np.random.default_rng(seed)
    rows, trace = [], []
    try:
        for episode, customer in enumerate(schedule, 1):
            state, _ = env.reset(seed=seed + episode - 1, options={"customer_id": customer})
            planner = ReplanningController(env)
            shortest = planner.static_distance[env.start_pos]
            while True:
                decision = planner.decide(state)
                action = int(tie_rng.choice(decision["choices"])) if planner_only else agent.select_constrained(state, decision["choices"], 0)
                nxt, reward, term, trunc, info = env.step(action)
                if trace_path:
                    trace.append(trace_row(episode, state, action, nxt, reward, info, decision,
                                           planner.route(state, action, decision)))
                state = nxt
                if term or trunc:
                    rows.append({"episode": episode, "environment_seed": seed + episode - 1,
                                 "static_shortest_steps": shortest, **info})
                    break
    finally:
        env.close()
    if trace_path:
        write_csv(trace_path, trace)
    per_customer = []
    for customer, pos in enumerate(CUSTOMERS, 1):
        group = [row for row in rows if row["customer_id"] == customer]
        successful = [row for row in group if row["is_success"]]
        per_customer.append({
            "customer_id": customer, "goal_x": pos[0], "goal_y": pos[1],
            "episodes": len(group), "deliveries": len(successful),
            "success_rate": len(successful) / len(group) if group else None,
            "mean_success_steps": float(np.mean([row["steps"] for row in successful])) if successful else None,
            "dynamic_collision_episodes": sum(row["end_reason"] == "dynamic_collision" for row in group),
            "timeout_episodes": sum(row["end_reason"] == "timeout" for row in group),
            "mean_return": float(np.mean([row["episode_return"] for row in group])) if group else None,
            "static_shortest_steps": group[0]["static_shortest_steps"] if group else None,
        })
    successful = [row for row in rows if row["is_success"]]
    summary = {
        "policy": "planner_only" if planner_only else "goal_conditioned_hybrid",
        "episodes": episodes, "robots": robots, "epsilon": 0,
        "success_rate": len(successful) / episodes,
        "dynamic_collision_rate": sum(row["dynamic_collisions"] for row in rows) / episodes,
        "timeout_rate": sum(row["end_reason"] == "timeout" for row in rows) / episodes,
        "static_collisions": sum(row["static_collisions"] for row in rows),
        "mean_success_steps": float(np.mean([row["steps"] for row in successful])) if successful else None,
        "mean_return": float(np.mean([row["episode_return"] for row in rows])),
        "per_customer": per_customer,
        "schedule": "random balanced blocks, no consecutive repeat; 20 trips = 5 attempts per table",
    }
    return summary, rows, per_customer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "evaluate", "demo"], default="demo")
    parser.add_argument("--robots", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=1000042)
    parser.add_argument("--demo-episodes", type=int, default=20)
    parser.add_argument("--fps", type=float, default=6)
    parser.add_argument("--pause-seconds", type=float, default=1.5)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.episodes, args.eval_episodes, args.max_steps, args.demo_episodes) < 1 or min(args.seed, args.eval_seed) < 0:
        parser.error("Counts must be positive, seeds nonnegative")
    if not 0 < args.fps <= 60 or not 0 <= args.pause_seconds <= 60:
        parser.error("fps must be in (0,60], pause-seconds in [0,60]")
    if args.headless and args.mode != "demo":
        parser.error("--headless requires --mode demo")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    model = args.model or output / "four_customer_q_table.npz"
    print(f"FOUR CUSTOMERS | {args.mode} | one table per trip | {args.robots} moving robots", flush=True)
    print(f"Output directory: {output.resolve()}", flush=True)
    if args.mode == "demo":
        demo(args, model, env_factory=CustomerDeliveryEnv, agent_class=CustomerQAgent)
        return
    env = CustomerDeliveryEnv(n_robots=args.robots, max_steps=args.max_steps)
    try:
        if args.mode == "train":
            agent = CustomerQAgent(seed=args.seed)
            schedule = customer_schedule(args.episodes, args.seed)
            rows, epsilon = [], 1.0
            for episode, customer in enumerate(schedule, 1):
                state, _ = env.reset(seed=args.seed + episode, options={"customer_id": customer})
                planner = ReplanningController(env)
                decision = planner.decide(state)
                while True:
                    action = agent.select_constrained(state, decision["choices"], epsilon)
                    nxt, reward, term, trunc, info = env.step(action)
                    next_decision = planner.decide(nxt) if not term else None
                    agent.update_constrained(state, action, reward, nxt, term,
                                             next_decision["choices"] if next_decision else [])
                    state, decision = nxt, next_decision
                    if term or trunc:
                        rows.append({"episode": episode, "epsilon": epsilon, **info})
                        break
                epsilon = max(0.05, epsilon * 0.9997)
                if episode % max(1, args.episodes // 10) == 0:
                    print(f"Episode {episode}/{args.episodes} | last-100 success={np.mean([row['is_success'] for row in rows[-100:]]):.0%}", flush=True)
            agent.save(model, env)
            write_csv(output / "training.csv", rows)
            with (output / "q_table.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["x", "y", "customer_id_zero_based", "mask8", "UP", "DOWN", "LEFT", "RIGHT"])
                writer.writerows((*key, *values) for key, values in agent.q.items())
            plot_curves(rows, output, title="4 customer destinations | hybrid replanning + Q-learning")
            config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
            config.update(customer_positions=CUSTOMERS, state_encoding="x_y_customer_mask8",
                          q_initialization="zeros for each destination; old single-goal table is not reused",
                          alpha=0.2, gamma=0.99, epsilon_start=1, epsilon_min=0.05, epsilon_decay=0.9997,
                          training_attempts_per_customer={f"C{i + 1}": schedule.count(i) for i in range(4)},
                          rewards={"delivery": 100, "static_collision": -10, "dynamic_collision": -20, "out_of_bounds": -5, "move": -1},
                          policy="hybrid snapshot replanning + safety + goal-conditioned local Q-learning")
            (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        else:
            agent = CustomerQAgent.load(model, env, args.seed)
        comparisons = []
        for planner_only in (False, True):
            prefix = "planner_only" if planner_only else "evaluation"
            summary, rows, per_customer = evaluate_customers(
                agent, args.eval_episodes, args.eval_seed, args.robots, args.max_steps, planner_only,
                None if planner_only else output / "evaluation_trajectory.csv")
            (output / f"{prefix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            write_csv(output / f"{prefix}.csv", rows)
            write_csv(output / f"{prefix}_by_customer.csv", per_customer)
            comparisons.append({key: value for key, value in summary.items() if key != "per_customer"})
        (output / "comparison.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        print(json.dumps(comparisons, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()

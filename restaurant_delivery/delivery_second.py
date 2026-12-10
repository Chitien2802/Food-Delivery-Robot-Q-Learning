"""Delivery second: Q-learning + explicit dynamic replanning (hybrid)."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from .dynamic_environment import DynamicRestaurantEnv
from .dynamic_q_learning import DynamicQAgent
from .environment import DELTAS
from .q_learning import QLearningAgent
from .replanning import ReplanningController, ReplanningQAgent
from .train import plot_curves, write_csv


DEFAULT_OUTPUT = Path(r"D:\4 semester\RL\output\my delivery second")
DEFAULT_PRIOR = Path(__file__).resolve().parents[2] / "output" / "my_first_training" / "q_table.npz"


def trace_row(episode, state, action, nxt, reward, info, decision, route=None):
    row = {
        "episode": episode, "step": info["steps"], "state_before": json.dumps(list(map(int, state))),
        "action": ("UP", "DOWN", "LEFT", "RIGHT")[action],
        "state_after": json.dumps(list(map(int, nxt))), "reward": reward, "event": info["event"],
        "admissible_actions": json.dumps(decision["choices"]), "safety_tier": decision["tier"],
        "estimated_one_step_risk": decision["estimated_risk"],
        "blocked_shortest": decision["blocked_shortest"],
        "no_open_neighbor": decision["no_open_neighbor"],
        "planned_snapshot_route": json.dumps(route or []),
    }
    if "customer_id" in info:
        row.update(customer_id=info["customer_id"], goal_x=info["goal_x"], goal_y=info["goal_y"])
    return row


def evaluate(agent, robots, episodes, seed, max_steps, policy="hybrid", trace_path=None):
    """Evaluate without updating Q; each episode has its own environment seed."""
    env = DynamicRestaurantEnv(n_robots=robots, max_steps=max_steps)
    controller = ReplanningController(env)
    agent.base.rng = np.random.default_rng(seed)
    tie_rng = np.random.default_rng(seed)
    rows, trace = [], []
    try:
        for episode in range(1, episodes + 1):
            state, _ = env.reset(seed=seed + episode - 1)
            blocked = risk_steps = no_route = 0
            while True:
                decision = controller.decide(state)
                if policy == "hybrid":
                    action = agent.select_constrained(state, decision["choices"], 0)
                elif policy == "planner_only":
                    action = int(tie_rng.choice(decision["choices"]))
                else:
                    action = agent.select_action(state, 0)
                nxt, reward, term, trunc, info = env.step(action)
                blocked += int(decision["blocked_shortest"])
                risk_steps += int(decision["tier"] != "safe")
                no_route += int(decision["no_snapshot_route"])
                if trace_path:
                    trace.append(trace_row(episode, state, action, nxt, reward, info, decision,
                                           controller.route(state, action, decision)))
                state = nxt
                if term or trunc:
                    rows.append({"episode": episode, "environment_seed": seed + episode - 1,
                                 "blocked_route_steps": blocked, "minimum_risk_steps": risk_steps,
                                 "no_snapshot_route_steps": no_route, **info})
                    break
        if trace_path:
            write_csv(trace_path, trace)
    finally:
        env.close()
    successful = [r for r in rows if r["is_success"]]
    return {
        "policy": policy, "episodes": episodes, "robots": robots, "epsilon": 0,
        "success_rate": len(successful) / episodes,
        "dynamic_collision_rate": sum(r["dynamic_collisions"] for r in rows) / episodes,
        "timeout_rate": sum(r["end_reason"] == "timeout" for r in rows) / episodes,
        "mean_success_steps": float(np.mean([r["steps"] for r in successful])) if successful else None,
        "mean_return": float(np.mean([r["episode_return"] for r in rows])),
        "static_collisions": sum(r["static_collisions"] for r in rows),
        "out_of_bounds": sum(r["out_of_bounds"] for r in rows),
        "blocked_route_steps": sum(r["blocked_route_steps"] for r in rows),
        "minimum_risk_steps": sum(r["minimum_risk_steps"] for r in rows),
        "static_bfs_lower_bound": len(env.shortest_path()),
        "scope": "fixed map; random simultaneous obstacles; snapshot path optimality is not global dynamic optimality",
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "evaluate", "demo"], default="train")
    parser.add_argument("--robots", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=1000042)
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--demo-episodes", type=int, default=20)
    parser.add_argument("--fps", type=float, default=6, help="Robot actions per second in demo")
    parser.add_argument("--pause-seconds", type=float, default=1.5, help="Result display duration between demo episodes")
    parser.add_argument("--headless", action="store_true", help="Verify automatic demo without a window or real-time delays")
    args = parser.parse_args()
    if min(args.episodes, args.eval_episodes, args.max_steps) < 1 or min(args.seed, args.eval_seed) < 0:
        parser.error("Counts must be positive and seeds nonnegative")
    if args.demo_episodes < 1 or not 0 < args.fps <= 60 or not 0 <= args.pause_seconds <= 60:
        parser.error("demo-episodes must be positive, fps in (0,60], pause-seconds in [0,60]")
    if args.headless and args.mode != "demo":
        parser.error("--headless is for --mode demo")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    print(f"DELIVERY SECOND | hybrid replanning + Q-learning | robots={args.robots}", flush=True)
    print(f"Output directory: {output.resolve()}", flush=True)
    env = DynamicRestaurantEnv(n_robots=args.robots, max_steps=args.max_steps)
    model_path = args.model or output / "hybrid_q_table.npz"
    if args.mode == "demo":
        env.close()
        demo(args, model_path)
        return
    try:
        if args.mode == "train":
            prior = QLearningAgent.load(args.prior, env).q
            agent = ReplanningQAgent(alpha=0.2, gamma=0.99, seed=args.seed, prior=prior, encoding="local")
            controller = ReplanningController(env)
            rows, trace, epsilon = [], [], 1.0
            started = time.perf_counter()
            for episode in range(1, args.episodes + 1):
                state, _ = env.reset(seed=args.seed + episode)
                decision = controller.decide(state)
                blocked = risks = 0
                while True:
                    action = agent.select_constrained(state, decision["choices"], epsilon)
                    nxt, reward, term, trunc, info = env.step(action)
                    next_decision = controller.decide(nxt) if not term else None
                    agent.update_constrained(state, action, reward, nxt, term,
                                             next_decision["choices"] if next_decision else [])
                    blocked += int(decision["blocked_shortest"])
                    risks += int(decision["tier"] != "safe")
                    if episode <= 3 or episode % 1000 == 0:
                        trace.append(trace_row(episode, state, action, nxt, reward, info, decision,
                                               controller.route(state, action, decision)))
                    state, decision = nxt, next_decision
                    if term or trunc:
                        rows.append({"episode": episode, "epsilon": epsilon,
                                     "blocked_route_steps": blocked, "minimum_risk_steps": risks, **info})
                        break
                epsilon = max(0.05, epsilon * 0.9997)
                if episode % max(1, args.episodes // 10) == 0:
                    print(f"Episode {episode}/{args.episodes} | last-100 success={np.mean([r['is_success'] for r in rows[-100:]]):.0%} | epsilon={epsilon:.3f}", flush=True)
            agent.save(model_path, env)
            write_csv(output / "training.csv", rows)
            if trace:
                write_csv(output / "training_trace.csv", trace)
            with (output / "q_table.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["x", "y", "mask8", "UP", "DOWN", "LEFT", "RIGHT"])
                writer.writerows((*key, *values) for key, values in agent.q.items())
            plot_curves(rows, output, title="HYBRID: snapshot replanning + constrained Q-learning")
            config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            config.update(controller="snapshot_bfs_one_step_safety_v1", alpha=0.2, gamma=0.99,
                          epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.9997,
                          rewards={"delivered": 100, "static_collision": -10, "dynamic_collision": -20, "out_of_bounds": -5, "move": -1},
                          q_states=len(agent.q), elapsed_seconds=time.perf_counter() - started,
                          explanation="BFS/safety determines admissible shortest directions; Q-learning ranks ties using actual rewards. Not pure Q-learning.")
            (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        else:
            agent = ReplanningQAgent.load(model_path, env, args.seed)
        summaries = []
        for policy in ("hybrid", "planner_only"):
            summary, rows = evaluate(agent, args.robots, args.eval_episodes, args.eval_seed, args.max_steps, policy,
                                     output / "evaluation_trajectory.csv" if policy == "hybrid" else None)
            write_csv(output / f"{policy}_evaluation.csv", rows)
            (output / f"{policy}_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            if policy == "hybrid":
                (output / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                write_csv(output / "evaluation.csv", rows)
            summaries.append(summary)
        baseline = DynamicQAgent(prior=agent.prior, encoding="local")
        summary, rows = evaluate(baseline, args.robots, args.eval_episodes, args.eval_seed, args.max_steps, "static_q_only")
        write_csv(output / "static_q_only_evaluation.csv", rows)
        summaries.append(summary)
        previous = DEFAULT_OUTPUT.parent / "my restaurant_delivery" / f"local_robots_{args.robots}_seed_42" / "dynamic_q_table.npz"
        if previous.exists():
            previous_agent = DynamicQAgent.load(previous, env)
            summary, rows = evaluate(previous_agent, args.robots, args.eval_episodes, args.eval_seed, args.max_steps, "previous_q_only")
            write_csv(output / "previous_q_only_evaluation.csv", rows)
            summaries.append(summary)
        write_csv(output / "comparison.csv", summaries)
        (output / "comparison.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        print(json.dumps(summaries, indent=2))
        print(f"Saved to: {output}")
    finally:
        env.close()


def demo(args, model_path, env_factory=None, agent_class=ReplanningQAgent):
    headless = getattr(args, "headless", False)
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame
    from .demo_ui import draw_demo_frame

    requested = getattr(args, "demo_episodes", 20)
    fps = getattr(args, "fps", 6)
    pause_seconds = getattr(args, "pause_seconds", 1.5)
    env_factory = env_factory or DynamicRestaurantEnv
    env = env_factory(n_robots=args.robots, render_mode="rgb_array", max_steps=args.max_steps)
    env.stage_title = "DELIVERY SECOND | Q-learning + dynamic replanning"
    env.legend = "R: delivery | D: obstacles | Gold dots: current route"
    env.controls = "Automatic episodes | Step reward shown below"
    trace, completed = [], []
    episode, done, running, paused = 1, False, True, False
    notice, window, surface = None, None, None
    sim_ms = next_action = terminal_until = 0.0
    state, info = None, None
    first_result_saved = False
    schedule = env.demo_customer_schedule(requested, args.seed) if hasattr(env, "demo_customer_schedule") else None
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        agent = agent_class.load(model_path, env, args.seed)
        options = {"customer_id": schedule[0]} if schedule is not None else None
        state, info = env.reset(seed=args.seed, options=options)
        planner = ReplanningController(env)
        # Start fresh demo logs even if the window is closed before a step.
        episode_fields = ["episode", "environment_seed", *info.keys(), "end_reason"]
        with (args.output / "demo_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(episode_fields)
        (args.output / "demo_trajectory.csv").write_text(
            "episode,step,state_before,action,state_after,reward,event,admissible_actions,safety_tier,estimated_one_step_risk,blocked_shortest,no_open_neighbor,planned_snapshot_route\n",
            encoding="utf-8")
        clock = pygame.time.Clock()
        if not headless:
            # SDL must be initialized before the first event.get() call.
            pygame.display.init()
            surface = draw_demo_frame(env, episode, requested, completed)
            window = pygame.display.set_mode(surface.get_size())
            pygame.display.set_caption(f"Delivery SECOND - automatic {requested}-episode demo")
            window.blit(surface, (0, 0))
            pygame.display.flip()
        while running:
            elapsed = (1000 / fps) if headless else clock.tick(60)
            for event in ([] if headless else pygame.event.get()):
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    paused = not paused
            if not running:
                break
            if not paused:
                sim_ms += elapsed
            if done and not paused and sim_ms >= terminal_until:
                if len(completed) >= requested:
                    break
                episode += 1
                env.planned_route = []
                options = {"customer_id": schedule[episode - 1]} if schedule is not None else None
                state, info = env.reset(seed=args.seed + episode - 1, options=options)
                planner = ReplanningController(env)
                notice, done = None, False
                next_action = sim_ms + 1000 / fps
            if notice and not done and sim_ms >= notice["until"]:
                notice = None
            if not done and not paused and sim_ms >= next_action:
                decision = planner.decide(state)
                action = agent.select_constrained(state, decision["choices"], 0)
                env.planned_route = planner.route(state, action, decision)
                nxt, reward, term, trunc, info = env.step(action)
                trace.append(trace_row(episode, state, action, nxt, reward, info, decision,
                                       planner.route(state, action, decision)))
                state, done = nxt, term or trunc
                next_action = sim_ms + 1000 / fps
                if reward != -1 or done:
                    notice = {"event": "timeout" if trunc else info["event"], "reward": reward,
                              "until": sim_ms + (pause_seconds * 1000 if done else 800)}
                if done:
                    terminal_until = sim_ms + pause_seconds * 1000
                    completed.append({"episode": episode, "environment_seed": args.seed + episode - 1, **info})
                    write_csv(args.output / "demo_episodes.csv", completed)
                    destination = f" | table C{info['customer_id']}" if "customer_id" in info else ""
                    print(f"Demo {episode}/{requested}{destination} | {info['end_reason']} | step reward={reward:+g} | return={info['episode_return']:+g} | steps={info['steps']}", flush=True)
            if not headless or done:
                surface = draw_demo_frame(env, episode, requested, completed, paused, notice,
                                          len(completed) >= requested)
                if done and len(completed) == 1 and not first_result_saved:
                    pygame.image.save(surface, str(args.output / "demo_first_result.png"))
                    first_result_saved = True
                if not headless:
                    if window is None:
                        pygame.display.init()
                        window = pygame.display.set_mode(surface.get_size())
                        pygame.display.set_caption(f"Delivery SECOND - automatic {requested}-episode demo")
                    window.blit(surface, (0, 0))
                    pygame.display.flip()
    finally:
        if state is not None:
            finished = len(completed) == requested
            surface = draw_demo_frame(env, episode, requested, completed, paused, notice, finished)
            pygame.image.save(surface, str(args.output / "demo_final.png"))
            if trace:
                write_csv(args.output / "demo_trajectory.csv", trace)
            if completed:
                write_csv(args.output / "demo_episodes.csv", completed)
            successes = [row for row in completed if row["is_success"]]
            summary = {
                "requested_episodes": requested, "completed_episodes": len(completed),
                "episodes_started": episode, "finished_all": finished,
                "stop_reason": "completed" if finished else "stopped_early",
                "successes": len(successes),
                "dynamic_collision_episodes": sum(row["end_reason"] == "dynamic_collision" for row in completed),
                "timeout_episodes": sum(row["end_reason"] == "timeout" for row in completed),
                "success_rate_completed": len(successes) / len(completed) if completed else None,
                "mean_return_completed": float(np.mean([row["episode_return"] for row in completed])) if completed else None,
                "mean_success_steps": float(np.mean([row["steps"] for row in successes])) if successes else None,
                "epsilon": 0, "model_updated": False,
                "environment_seed_start": args.seed, "actions_per_second": fps,
                "partial_episode": info if not done else None,
            }
            if schedule is not None:
                summary["customer_schedule"] = [customer + 1 for customer in schedule]
                summary["per_customer"] = {}
                for customer in range(1, 5):
                    group = [row for row in completed if row["customer_id"] == customer]
                    delivered = [row for row in group if row["is_success"]]
                    summary["per_customer"][f"C{customer}"] = {
                        "position": list(env.customer_positions[customer - 1]),
                        "scheduled_episodes": schedule.count(customer - 1),
                        "completed_episodes": len(group), "deliveries": len(delivered),
                        "success_rate": len(delivered) / len(group) if group else None,
                        "mean_success_steps": float(np.mean([row["steps"] for row in delivered])) if delivered else None,
                    }
            (args.output / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"Demo finished: {len(completed)}/{requested} episodes, {len(successes)} deliveries. Output: {args.output}", flush=True)
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()

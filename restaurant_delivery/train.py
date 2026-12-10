"""Train Q-learning without rendering and save model, metrics and curves."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from .environment import DEFAULT_OUTPUT, RestaurantDeliveryEnv
from .q_learning import QLearningAgent, evaluate_policy


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_episodes < 1 or args.seed < 0:
        parser.error("episodes/eval-episodes must be positive and seed nonnegative")
    if not 0 <= args.epsilon_min <= args.epsilon_start <= 1 or not 0 < args.epsilon_decay <= 1:
        parser.error("Invalid epsilon schedule")
    output = args.output or DEFAULT_OUTPUT / "q_learning" / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    env = RestaurantDeliveryEnv(max_steps=args.max_steps)
    agent = QLearningAgent(args.alpha, args.gamma, args.seed)
    epsilon = args.epsilon_start
    rows = []
    visits = np.zeros_like(agent.q, dtype=np.int64)
    try:
        for episode in range(1, args.episodes + 1):
            state, _ = env.reset(seed=args.seed + episode)
            while True:
                action = agent.select_action(state, epsilon)
                next_state, reward, term, trunc, info = env.step(action)
                visits[(*state, action)] += 1
                agent.update(state, action, reward, next_state, terminated=term)
                state = next_state
                if term or trunc:
                    rows.append({"episode": episode, "epsilon": epsilon, **info})
                    break
            epsilon = max(args.epsilon_min, epsilon * args.epsilon_decay)
            if episode % max(1, args.episodes // 10) == 0:
                recent = rows[-100:]
                print(f"Episode {episode}/{args.episodes} | epsilon={epsilon:.3f} | last-100 success={np.mean([r['is_success'] for r in recent]):.1%}")
        agent.save(output / "q_table.npz", env)
        np.save(output / "visit_counts.npy", visits)
        write_csv(output / "training.csv", rows)
        summary, evaluation = evaluate_policy(agent, env, args.eval_episodes, args.seed + 10000)
        write_csv(output / "evaluation.csv", evaluation)
        config = vars(args).copy()
        config["output"] = str(output)
        (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (output / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        # Q-table CSV includes wall/unvisited cells for explicit inspection.
        write_csv(output / "q_table.csv", [
            {"x": x, "y": y, "tile": env.layout[y][x],
             **{name: float(agent.q[x, y, a]) for a, name in enumerate(("UP", "DOWN", "LEFT", "RIGHT"))}}
            for y in range(16) for x in range(16)
        ])
        plot_curves(rows, output)
        print(json.dumps(summary, indent=2))
        print(f"Saved to: {output}")
    finally:
        env.close()


def plot_curves(rows, output, title="Q-learning: static restaurant"):
    os.environ.setdefault("MPLCONFIGDIR", str((output / "matplotlib_cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = min(100, len(rows))
    x = np.arange(window, len(rows) + 1)
    metrics = (
        ("episode_return", "Mean return", "learning_reward.png"),
        ("is_success", "Success rate", "learning_success_rate.png"),
        ("steps", "Steps (all episodes)", "learning_steps.png"),
    )
    for key, label, filename in metrics:
        fig, axis = plt.subplots(figsize=(9, 5))
        values = np.array([r[key] for r in rows], dtype=float)
        axis.plot(x, np.convolve(values, np.ones(window) / window, mode="valid"))
        axis.set_ylabel(label)
        axis.set_xlabel("Training episode")
        axis.grid(alpha=0.3)
        if key == "is_success":
            axis.set_ylim(-0.05, 1.05)
        axis.set_title(f"{title} | {label} | rolling window={window}")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
"""Compare full/local Q-learning across multiple training seeds."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from .dynamic import DEFAULT_DYNAMIC_OUTPUT
from .train import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_DYNAMIC_OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--robots", type=int, default=3)
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least two distinct training seeds")
    collected, records, reference, reference_prior = {}, [], None, None
    for encoding in ("full", "local"):
        collected[encoding] = []
        for seed in args.seeds:
            prefix = "local_" if encoding == "local" else ""
            folder = args.root / f"{prefix}robots_{args.robots}_seed_{seed}"
            try:
                cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
                result = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
                baseline = json.loads((folder / "baseline_evaluation.json").read_text(encoding="utf-8"))
                with (folder / "training.csv").open(encoding="utf-8") as stream:
                    history = list(csv.DictReader(stream))
                with np.load(folder / "dynamic_q_table.npz", allow_pickle=False) as model:
                    prior = model["prior"].copy()
                    model_encoding = str(model["encoding"]) if "encoding" in model else "full"
            except FileNotFoundError as error:
                parser.error(f"Missing experiment: {error.filename}")
            fields = ("robots", "episodes", "eval_episodes", "max_steps", "alpha", "gamma",
                      "epsilon_decay", "epsilon_min", "initialization", "evaluation_seed_start")
            if model_encoding != encoding or cfg["seed"] != seed or len(history) != cfg["episodes"] or result["episodes"] != cfg["eval_episodes"]:
                parser.error(f"Model encoding/seed or CSV length differs from config: {folder}")
            if reference is None:
                reference, reference_prior = cfg, prior
            else:
                if any(cfg.get(key) != reference.get(key) for key in fields) or not np.array_equal(prior, reference_prior):
                    parser.error(f"Unmatched experimental settings or prior: {folder}")
            records.append({
                "encoding": encoding, "seed": seed, "training_episodes": len(history),
                "baseline_success_rate": baseline["success_rate"],
                "success_rate": result["success_rate"],
                "success_change_pp": 100 * (result["success_rate"] - baseline["success_rate"]),
                "dynamic_collision_rate": result["dynamic_collision_rate"],
                "timeout_rate": result["timeout_rate"],
                "mean_return": result["mean_return"],
                "mean_success_steps": result["mean_success_steps"],
                "static_collisions": result["static_collisions"],
                "unseen_state_fraction": result["unseen_state_fraction"],
                "q_states": cfg["q_states"],
            })
            collected[encoding].append(history)
    output = args.root / f"comparison_local_full_{args.robots}robots"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_seed.csv", records)
    aggregate = {}
    for encoding in ("full", "local"):
        group = [row for row in records if row["encoding"] == encoding]
        aggregate[encoding] = {
            metric: {"mean": float(np.mean([r[metric] for r in group])),
                     "std_across_training_seeds": float(np.std([r[metric] for r in group], ddof=1))}
            for metric in ("success_rate", "dynamic_collision_rate", "timeout_rate", "static_collisions", "mean_return", "mean_success_steps", "unseen_state_fraction", "q_states")
        }
    aggregate["design"] = {"training_seeds": args.seeds, "robots": args.robots,
                            "episodes_per_training_seed": reference["episodes"],
                            "evaluation_episodes_per_model": reference["eval_episodes"],
                            "evaluation_seed_start": reference["evaluation_seed_start"],
                            "note": "Evaluation scenarios are shared across models. Std is variation across training seeds, not an independent-episode confidence interval."}
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    os.environ.setdefault("MPLCONFIGDIR", str((output / "matplotlib_cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for key, label, filename in (
        ("episode_return", "Training return", "compare_reward.png"),
        ("is_success", "Training success rate", "compare_success_rate.png"),
        ("steps", "Steps (all episodes)", "compare_steps.png"),
    ):
        fig, axis = plt.subplots(figsize=(10, 5))
        for encoding, histories in collected.items():
            curves = []
            for history in histories:
                values = np.asarray([float(r[key]) if key != "is_success" else float(r[key] == "True") for r in history])
                window = min(100, len(values))
                curves.append(np.convolve(values, np.ones(window) / window, mode="valid"))
            curves = np.asarray(curves)
            mean, std = curves.mean(axis=0), curves.std(axis=0, ddof=1)
            x = np.arange(window, window + len(mean))
            line, = axis.plot(x, mean, label=f"{encoding} state: mean of {len(histories)} seeds")
            low, high = mean - std, mean + std
            if key == "is_success":
                low, high = np.maximum(0, low), np.minimum(1, high)
            axis.fill_between(x, low, high, color=line.get_color(), alpha=0.15)
        axis.set(xlabel="Training episode", ylabel=label,
                 title=f"{args.robots} obstacle robots | rolling mean 100 | shading: +/- 1 seed SD")
        axis.legend()
        axis.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)
    lines = ["# Full state và local state", "",
             "Giữ cùng bản đồ, chuyển động, reward, bốn hành động, Q khởi tạo và tham số học. Chỉ đổi mã hóa state.", "",
             "| Encoding | Seed | Thành công | Baseline | Va chạm động | Bước khi thành công | State chưa học | Số state Q |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        lines.append(f"| {row['encoding']} | {row['seed']} | {row['success_rate']:.1%} | {row['baseline_success_rate']:.1%} | {row['dynamic_collision_rate']:.1%} | {row['mean_success_steps']:.2f} | {row['unseen_state_fraction']:.2%} | {row['q_states']:,} |")
    lines += ["", "aggregate.json ghi mean và độ lệch chuẩn qua seed huấn luyện; các model dùng chung tập seed đánh giá, không coi là các mẫu độc lập hoàn toàn.", "",
              "Local key = (agent_x, agent_y, mask8). Bit: NW,N,NE,W,E,SW,S,SE. Không chứa robot ở xa hoặc ID robot. "
              "Môi trường vẫn mô phỏng đầy đủ robot. Đây là quan sát rút gọn: các trạng thái đầy đủ khác nhau có thể cùng key, "
              "nên không bảo đảm tính Markov hay hội tụ Q-Learning chính xác. Tỷ lệ state chưa học thấp không tự bảo đảm an toàn.", "",
              "Các đường train còn phản ánh epsilon decay. Kết luận dựa trên đánh giá epsilon=0. "
              "Số bước báo cáo chỉ tính các lượt thành công; phải xem cùng collision và timeout, tránh bỏ qua thất bại."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()

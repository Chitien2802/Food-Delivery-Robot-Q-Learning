"""Compare saved robot-count experiments without retraining."""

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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--robots", type=int, nargs="+", choices=[1, 2, 3, 4, 5], default=[4, 5])
    args = parser.parse_args()
    if len(set(args.robots)) != len(args.robots):
        parser.error("Each robot count must appear only once")
    runs, summary = {}, []
    reference_config = None
    for count in args.robots:
        folder = args.root / f"robots_{count}_seed_{args.seed}"
        try:
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            metrics = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
            baseline = json.loads((folder / "baseline_evaluation.json").read_text(encoding="utf-8"))
            with (folder / "training.csv").open(encoding="utf-8") as stream:
                runs[count] = list(csv.DictReader(stream))
        except FileNotFoundError as error:
            parser.error(f"Finish training first: missing {error.filename}")
        fields = ("episodes", "eval_episodes", "max_steps", "alpha", "gamma",
                  "epsilon_decay", "epsilon_min", "seed", "prior", "initialization", "evaluation_seed_start")
        if reference_config is not None:
            mismatches = [key for key in fields if config.get(key) != reference_config.get(key)]
            if mismatches:
                parser.error(f"Experiment settings differ: {', '.join(mismatches)}")
        else:
            reference_config = config
        summary.append({
            "obstacle_robots": count, "training_episodes": len(runs[count]),
            "evaluation_episodes": metrics["episodes"],
            "baseline_success_rate": baseline["success_rate"],
            "trained_success_rate": metrics["success_rate"],
            "success_change_percentage_points": 100 * (metrics["success_rate"] - baseline["success_rate"]),
            "dynamic_collision_rate": metrics["dynamic_collision_rate"],
            "mean_success_steps": metrics["mean_success_steps"],
            "mean_return": metrics["mean_return"], "q_states": config["q_states"],
            "unseen_state_fraction": metrics["unseen_state_fraction"],
            "training_success_last100": float(np.mean([r["is_success"] == "True" for r in runs[count][-100:]])),
            "training_mean_return_last100": float(np.mean([float(r["episode_return"]) for r in runs[count][-100:]])),
            "training_mean_steps_last100": float(np.mean([int(r["steps"]) for r in runs[count][-100:]])),
        })
    output = args.root / ("comparison_" + "_".join(map(str, args.robots)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "comparison.csv", summary)
    os.environ.setdefault("MPLCONFIGDIR", str((output / "matplotlib_cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for key, label, filename in (
        ("episode_return", "Mean return", "compare_reward.png"),
        ("is_success", "Training success rate", "compare_success_rate.png"),
        ("steps", "Steps (all episodes)", "compare_steps.png"),
    ):
        fig, ax = plt.subplots(figsize=(10, 5))
        for count, rows in runs.items():
            values = np.asarray([float(r[key]) if key != "is_success" else float(r[key] == "True") for r in rows])
            window = min(100, len(rows))
            ax.plot(np.arange(window, len(rows) + 1),
                    np.convolve(values, np.ones(window) / window, mode="valid"),
                    label=f"{count} random obstacle robots")
        ax.set(xlabel="Training episode", ylabel=label, title=f"{label} | rolling mean, window up to 100")
        if key == "is_success":
            ax.set_ylim(0, 1.02)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)
    lines = ["# So sánh robot động", "",
             "So sánh một seed huấn luyện. Số episode train/đánh giá của từng model được lưu trong comparison.csv; đánh giá dùng epsilon=0.", "",
             "| Robot động | Baseline thành công | Sau train | Va chạm động | State chưa học khi đánh giá |",
             "|---|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['obstacle_robots']} | {row['baseline_success_rate']:.1%} | {row['trained_success_rate']:.1%} | {row['dynamic_collision_rate']:.1%} | {row['unseen_state_fraction']:.1%} |")
    lines.extend(["", "Ba ảnh riêng so sánh đường học nằm cùng thư mục.", "",
                  "State chưa học dùng Q-value tĩnh khởi tạo. Khi tỷ lệ này là 100%, "
                  "model đánh giá chưa sử dụng được Q-values động đã học. Đường train tăng "
                  "khi epsilon giảm không tự chứng minh học né tốt. Số bước thấp có thể do "
                  "va chạm sớm. Kết luận chắc hơn cần nhiều seed huấn luyện. "
                  "State chứa toàn bộ vị trí của nhiều robot gây quá nhiều tổ hợp; cần cân "
                  "nhắc biểu diễn state có khả năng chia sẻ kinh nghiệm hoặc thuật toán "
                  "xấp xỉ hàm nếu muốn cải thiện, thay vì chỉ tăng số episode."])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Comparison saved to: {output}")


if __name__ == "__main__":
    main()

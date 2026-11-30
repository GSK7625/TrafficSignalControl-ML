"""Ve duong cong huan luyen (training.csv) hoac bieu do so sanh (result.json)."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training(training_csv, output_path):
    """Ve total_reward va queue_seconds qua tung episode tu training.csv."""
    with Path(training_csv).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("training.csv is empty")
    episodes = [int(r["episode"]) for r in rows]
    rewards = [float(r["total_reward"]) for r in rows]
    queues = [float(r["queue_seconds"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(episodes, rewards, marker="o")
    ax1.set_title("Tong reward theo episode")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total reward")
    ax1.grid(True, alpha=0.3)

    ax2.plot(episodes, queues, marker="o", color="tab:orange")
    ax2.set_title("Tong queue_seconds theo episode")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Queue seconds")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_results(result_paths, output_path):
    """Ve bieu do cot so sanh cac tep result.json tu evaluate.py."""
    items = []
    for path in result_paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        label = f"{data.get('policy_variant', data['algorithm'])}\n({data['map']}, s={data['seed']})"
        items.append((label, data))

    metrics = [
        ("completion_rate", "Completion rate (%)", 100.0),
        ("average_queue_length", "Queue TB (xe)", 1.0),
        ("average_waiting_time", "Waiting TB (s/xe)", 1.0),
        ("teleports", "Teleports", 1.0),
    ]
    labels = [label for label, _ in items]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (key, title, scale) in zip(axes.flat, metrics):
        values = [(d.get(key) or 0.0) * scale for _, d in items]
        bars = ax.bar(range(len(labels)), values)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}",
                    ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    p_train = commands.add_parser("train", help="Plot training curve from training.csv")
    p_train.add_argument("training_csv", type=Path)
    p_train.add_argument("--output", type=Path, required=True)

    p_eval = commands.add_parser("compare", help="Compare one or more result.json files")
    p_eval.add_argument("results", type=Path, nargs="+")
    p_eval.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.mode == "train":
        plot_training(args.training_csv, args.output)
    else:
        plot_results(args.results, args.output)


if __name__ == "__main__":
    main()

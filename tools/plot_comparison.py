"""Ve duong cong huan luyen (training.csv) hoac so sanh ket qua tu summary.csv / result.json."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from evaluation_metrics import read_summary
from sumo_env import ROOT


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


def load_comparison_items(result_paths=(), *, summary_path=None, map_name=None, seed=None, names=None):
    """Tai danh sach ket qua tu cac file result.json hoac tu bang summary.csv."""
    if result_paths:
        items = []
        for path in result_paths:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            data.setdefault("name", data["algorithm"])
            items.append(data)
    else:
        source = ROOT / "results" / "summary.csv" if summary_path is None else Path(summary_path)
        items = read_summary(source, map_name=map_name, seed=seed, names=names)

    if not items:
        raise ValueError("No matching results found to compare")
    maps = {item["map"] for item in items}
    if len(maps) > 1:
        raise ValueError(f"Cannot compare results across multiple maps {sorted(maps)}; pass --map to filter")
    return items


def _fmt_num(value, fmt):
    return "-" if value is None else format(value, fmt)


def format_comparison_table(items):
    """Dinh dang bang so sanh metric can cot de in ra terminal."""
    headers = ("Name", "Algo", "Seed", "Hor(s)", "Compl%", "Thru(v/h)",
               "Wait(s)", "Travel(s)", "Loss(s)", "Queue", "Tele", "Coll")
    rows = []
    for d in items:
        compl = None if d.get("completion_rate") is None else d["completion_rate"] * 100.0
        rows.append((
            str(d.get("name", d["algorithm"])),
            str(d["algorithm"]),
            str(d["seed"]),
            _fmt_num(d.get("simulation_seconds"), ".0f"),
            _fmt_num(compl, ".1f"),
            _fmt_num(d.get("throughput"), ".1f"),
            _fmt_num(d.get("average_waiting_time"), ".2f"),
            _fmt_num(d.get("average_travel_time"), ".2f"),
            _fmt_num(d.get("average_time_loss"), ".2f"),
            _fmt_num(d.get("average_queue_length"), ".2f"),
            str(d["teleports"]),
            str(d["collisions"]),
        ))
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    lines = ["  ".join(h.ljust(widths[i]) if i < 2 else h.rjust(widths[i]) for i, h in enumerate(headers)),
             "  ".join("-" * widths[i] for i in range(len(headers)))]
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) if i < 2 else row[i].rjust(widths[i])
                               for i in range(len(headers))))
    return "\n".join(lines)


METRICS = (
    ("average_waiting_time", "waiting_time", "Waiting Time TB (s/xe) ↓", 1.0),
    ("average_travel_time", "travel_time", "Travel Time TB (s/xe) ↓", 1.0),
    ("average_time_loss", "time_loss", "Time Loss TB (s/xe) ↓", 1.0),
    ("average_queue_length", "queue_length", "Queue Length TB (xe) ↓", 1.0),
    ("throughput", "throughput", "Throughput (xe/gio) ↑", 1.0),
    ("completion_rate", "completion_rate", "Completion Rate (%) ↑", 100.0),
)


def _draw_metric_bar(ax, labels, colors, loaded, key, title, scale):
    """Ve mot bieu do cot cho mot chi so danh gia."""
    raw_values = [d.get(key) for _, d in loaded]
    values = [0.0 if v is None else v * scale for v in raw_values]
    bars = ax.bar(range(len(labels)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    max_val = max(values, default=0.0)
    ax.set_ylim(0, max_val * 1.18 if max_val > 0 else 1.0)
    for bar, raw, value in zip(bars, raw_values, values):
        text = "N/A" if raw is None else f"{value:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, value, text,
                ha="center", va="bottom", fontsize=9)


def plot_results(items, output_path, *, separate=False):
    """Ve 6 chi so metric cot loi (bo Teleports); separate=True luu thanh 6 file rieng."""
    loaded = []
    for item in items:
        data = item if isinstance(item, dict) else json.loads(Path(item).read_text(encoding="utf-8"))
        label = f"{data.get('name', data['algorithm'])}\n(s={data['seed']})"
        loaded.append((label, data))

    labels = [label for label, _ in loaded]
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(loaded))]
    maps = sorted({d["map"] for _, d in loaded})
    map_label = ", ".join(maps)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if separate:
        outputs = []
        width = max(6.5, 1.4 * len(labels))
        for key, slug, title, scale in METRICS:
            fig, ax = plt.subplots(figsize=(width, 4.5))
            _draw_metric_bar(ax, labels, colors, loaded, key, f"{title} — {map_label}", scale)
            fig.tight_layout()
            path = output_path.with_name(f"{output_path.stem}_{slug}{output_path.suffix}")
            fig.savefig(path, dpi=150)
            plt.close(fig)
            outputs.append(path)
        return outputs

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    fig.suptitle(f"So sanh chi so danh gia — {map_label}", fontsize=13, fontweight="bold")
    for ax, (key, _, title, scale) in zip(axes.flat, METRICS):
        _draw_metric_bar(ax, labels, colors, loaded, key, title, scale)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return [output_path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    p_train = commands.add_parser("train", help="Plot training curve from training.csv")
    p_train.add_argument("training_csv", type=Path)
    p_train.add_argument("--output", type=Path, required=True)

    p_eval = commands.add_parser("compare", help="Compare results from summary.csv or result.json files")
    p_eval.add_argument("results", type=Path, nargs="*")
    p_eval.add_argument("--summary", type=Path, default=ROOT / "results" / "summary.csv")
    p_eval.add_argument("--map", choices=("cologne1", "ingolstadt1"))
    p_eval.add_argument("--seed", type=int)
    p_eval.add_argument("--names", nargs="+")
    p_eval.add_argument("--output", type=Path)
    p_eval.add_argument("--separate", action="store_true", help="Tach 6 chi so thanh 6 anh rieng")

    args = parser.parse_args()
    if args.mode == "train":
        plot_training(args.training_csv, args.output)
    else:
        items = load_comparison_items(
            args.results, summary_path=args.summary, map_name=args.map,
            seed=args.seed, names=args.names,
        )
        print(format_comparison_table(items))
        horizons = {item["simulation_seconds"] for item in items}
        if len(horizons) > 1:
            print(f"Canh bao: dang so sanh cac luot co thoi luong mo phong khac nhau: {sorted(horizons)}",
                  file=sys.stderr)
        if args.output is not None:
            plot_results(items, args.output, separate=args.separate)


if __name__ == "__main__":
    main()

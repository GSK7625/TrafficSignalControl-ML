"""Ve 8 bieu do phan tich qua trinh hoc va hoi tu Q-Learning tu thu muc train va eval."""

import argparse
import collections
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


def _load_training_rows(train_dir):
    path = Path(train_dir) / "training.csv"
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"training.csv is empty: {path}")
    return rows


def _load_eval_context(train_dir, eval_dir):
    train_dir = Path(train_dir)
    eval_dir = Path(eval_dir)
    meta = json.loads((eval_dir / "metadata.json").read_text(encoding="utf-8"))
    map_name = meta["map"]
    actions = [int(a) for a in meta["actions"]]
    with (eval_dir / "actions.csv").open(newline="", encoding="utf-8") as file:
        action_rows = list(csv.DictReader(file))
    q_path = train_dir / f"{map_name}_q_table.json"
    q_payload = json.loads(q_path.read_text(encoding="utf-8"))
    q_table = {tuple(row["state"]): [float(v) for v in row["values"]] for row in q_payload["rows"]}
    gamma = float(q_payload.get("metadata", {}).get("training", {}).get("gamma", 0.95))
    return map_name, actions, action_rows, q_table, gamma, meta


def _compute_max_no_green(action_rows, actions, begin, end):
    last_seen = {a: float(begin) for a in actions}
    max_gap = {a: 0.0 for a in actions}
    for row in action_rows:
        action = int(row["action"])
        start = float(row["start"])
        finish = float(row["end"])
        max_gap[action] = max(max_gap[action], start - last_seen[action])
        last_seen[action] = finish
    for action in actions:
        max_gap[action] = max(max_gap[action], float(end) - last_seen[action])
    return max_gap


def plot_avg_queue(rows, map_name, out_path):
    episodes = [int(r["episode"]) for r in rows]
    avg_queues = [float(r["queue_seconds"]) / float(r["simulation_seconds"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(episodes, avg_queues, color="tab:orange", linewidth=1.6, marker="o", markersize=2.5)
    ax.set_title(f"Average Queue Length theo Episode — {map_name}", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Queue Length TB (xe)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_epsilon(rows, map_name, out_path):
    episodes = [int(r["episode"]) for r in rows]
    epsilons = [float(r["epsilon"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.0))
    ax.plot(episodes, epsilons, color="tab:blue", linewidth=2.0)
    ax.set_title(f"Epsilon theo Episode — {map_name}", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon (ty le kham pha)")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_qvalue_curves(train_dir, actions, map_name, out_path):
    train_dir = Path(train_dir)
    ep_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir() and p.name.startswith("episode_"))
    episodes = []
    series = {a: [] for a in actions}
    for ep_dir in ep_dirs:
        q_file = ep_dir / "q_table.json"
        if not q_file.exists():
            continue
        payload = json.loads(q_file.read_text(encoding="utf-8"))
        rows = payload["rows"]
        ep_num = int(ep_dir.name.split("_", 1)[1])
        episodes.append(ep_num)
        for idx, action in enumerate(actions):
            mean_q = sum(float(r["values"][idx]) for r in rows) / len(rows) if rows else 0.0
            series[action].append(mean_q)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for action in actions:
        ax.plot(episodes, series[action], linewidth=1.6, label=f"Pha {action}")
    ax.set_title(f"Gia tri Q trung binh theo Episode — {map_name}", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Q-value tren cac state")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=min(4, max(1, len(actions))), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_action_distribution(action_rows, actions, map_name, out_path):
    counts = collections.Counter(int(r["action"]) for r in action_rows)
    labels = [f"Pha {a}" for a in actions]
    values = [counts.get(a, 0) for a in actions]
    fig, ax = plt.subplots(figsize=(max(6.5, 1.0 * len(actions) + 2), 4.5))
    bars = ax.bar(range(len(actions)), values, color="tab:green")
    ax.set_xticks(range(len(actions)))
    ax.set_xticklabels(labels)
    ax.set_title(f"Action Distribution (Evaluate) — {map_name}", fontweight="bold")
    ax.set_ylabel("So lan chon pha")
    ax.grid(True, axis="y", alpha=0.3)
    max_val = max(values, default=0)
    ax.set_ylim(0, max_val * 1.18 if max_val > 0 else 1.0)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, str(val),
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_qtable_heatmap(action_rows, q_table, actions, map_name, out_path, *, top_k=12):
    visits = collections.Counter()
    for row in action_rows:
        raw = row.get("encoded_state")
        if raw and raw != "null":
            visits[tuple(json.loads(raw))] += 1
    if visits:
        selected = [state for state, _ in visits.most_common(top_k)]
    else:
        selected = sorted(q_table, key=lambda s: max(abs(v) for v in q_table[s]), reverse=True)[:top_k]

    if not selected:
        selected = []
        matrix = [[0.0] * len(actions)]
        row_labels = ["(empty)"]
    else:
        matrix = [q_table.get(state, [0.0] * len(actions)) for state in selected]
        row_labels = [f"{state} (n={visits.get(state, 0)})" for state in selected]

    fig_h = max(3.6, 0.48 * len(row_labels) + 1.6)
    fig_w = max(6.8, 1.05 * len(actions) + 2.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(actions)))
    ax.set_xticklabels([f"Pha {a}" for a in actions])
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.5)
    ax.set_title(f"Q-table Heatmap (Top {len(selected)} state) — {map_name}", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Q-value")

    vmin = min(min(r) for r in matrix)
    vmax = max(max(r) for r in matrix)
    span = vmax - vmin if vmax > vmin else 1.0
    for r_idx, row_vals in enumerate(matrix):
        best_val = max(row_vals)
        for c_idx, val in enumerate(row_vals):
            is_best = bool(selected) and val == best_val
            text = f"{val:.1f}*" if is_best else f"{val:.1f}"
            norm = (val - vmin) / span
            color = "white" if (norm < 0.2 or norm > 0.85) else "black"
            ax.text(c_idx, r_idx, text, ha="center", va="center",
                    fontsize=8, fontweight="bold" if is_best else "normal", color=color)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_max_no_green(action_rows, actions, begin, end, map_name, out_path):
    gaps = _compute_max_no_green(action_rows, actions, begin, end)
    labels = [f"Pha {a}" for a in actions]
    values = [gaps[a] for a in actions]
    fig, ax = plt.subplots(figsize=(max(6.5, 1.0 * len(actions) + 2), 4.5))
    bars = ax.bar(range(len(actions)), values, color="tab:red")
    ax.set_xticks(range(len(actions)))
    ax.set_xticklabels(labels)
    ax.set_title(f"Maximum No-Green Time (Evaluate) — {map_name}", fontweight="bold")
    ax.set_ylabel("Thoi gian khong xanh dai nhat (s)")
    ax.grid(True, axis="y", alpha=0.3)
    max_val = max(values, default=0.0)
    ax.set_ylim(0, max_val * 1.18 if max_val > 0 else 1.0)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.0f}s",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_td_error(train_dir, actions, gamma, map_name, out_path):
    """Ve sai so |TD error| trung binh moi episode tu episode_XXX/actions.csv."""
    train_dir = Path(train_dir)
    ep_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir() and p.name.startswith("episode_"))
    episodes, mean_abs_td = [], []
    for ep_dir in ep_dirs:
        a_file = ep_dir / "actions.csv"
        if not a_file.exists():
            continue
        with a_file.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            continue
        errors = []
        for r in rows:
            col = actions.index(int(r["action"]))
            q_old = float(json.loads(r["q_before"])[col])
            reward = float(r["reward"])
            next_val = r.get("next_q") if "next_q" in r else r.get("next_max")
            if r["done"] == "True" or next_val in (None, "", "None", "null"):
                target = reward
            else:
                target = reward + gamma * float(next_val)
            errors.append(abs(target - q_old))
        episodes.append(int(ep_dir.name.split("_", 1)[1]))
        mean_abs_td.append(sum(errors) / len(errors))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(episodes, mean_abs_td, color="tab:purple", linewidth=1.6, marker="o", markersize=2.5)
    ax.set_title(f"Mean Absolute TD Error theo Episode — {map_name}", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean |TD error|")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_policy_change_rate(train_dir, map_name, out_path):
    """Ve ty le state doi hanh dong tham lam giua episode k-1 va k."""
    train_dir = Path(train_dir)
    ep_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir() and p.name.startswith("episode_"))
    prev_policy = None
    episodes, change_rates = [], []
    for ep_dir in ep_dirs:
        q_file = ep_dir / "q_table.json"
        if not q_file.exists():
            continue
        payload = json.loads(q_file.read_text(encoding="utf-8"))
        cur_policy = {
            tuple(r["state"]): r["values"].index(max(r["values"]))
            for r in payload["rows"]
        }
        ep_num = int(ep_dir.name.split("_", 1)[1])
        if prev_policy is not None:
            common = set(prev_policy) & set(cur_policy)
            rate = (100.0 * sum(prev_policy[s] != cur_policy[s] for s in common) / len(common)
                    if common else 0.0)
            episodes.append(ep_num)
            change_rates.append(rate)
        prev_policy = cur_policy
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(episodes, change_rates, color="tab:brown", linewidth=1.6, marker="o", markersize=2.5)
    ax.set_title(f"Policy Change Rate theo Episode — {map_name}", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("State doi action tham lam (%)")
    ax.set_ylim(-2, 102)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all_plots(train_dir, eval_dir, output_dir, *, top_k=12):
    """Sinh tron bo 8 bieu do PNG phan tich qua trinh hoc va hoi tu Q-Learning."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_training_rows(train_dir)
    map_name, actions, action_rows, q_table, gamma, meta = _load_eval_context(train_dir, eval_dir)

    paths = [
        out_dir / "01_avg_queue_by_episode.png",
        out_dir / "02_epsilon_by_episode.png",
        out_dir / "03_qvalue_by_episode.png",
        out_dir / "04_action_distribution.png",
        out_dir / "05_qtable_heatmap.png",
        out_dir / "06_max_no_green.png",
        out_dir / "07_td_error_by_episode.png",
        out_dir / "08_policy_change_rate.png",
    ]
    plot_avg_queue(rows, map_name, paths[0])
    plot_epsilon(rows, map_name, paths[1])
    plot_qvalue_curves(train_dir, actions, map_name, paths[2])
    plot_action_distribution(action_rows, actions, map_name, paths[3])
    plot_qtable_heatmap(action_rows, q_table, actions, map_name, paths[4], top_k=top_k)
    plot_max_no_green(action_rows, actions, meta["begin"], meta["end"], map_name, paths[5])
    plot_td_error(train_dir, actions, gamma, map_name, paths[6])
    plot_policy_change_rate(train_dir, map_name, paths[7])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=12)
    args = parser.parse_args()
    paths = generate_all_plots(args.train_dir, args.eval_dir, args.output_dir, top_k=args.top_k)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()

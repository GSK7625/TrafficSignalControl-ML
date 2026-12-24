"""Tabular SARSA (On-policy): tai su dung SumoEnv, state/reward va luu/tai bang Q tu q_learning.py."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import q_learning as ql
from sumo_env import SumoEnv
from evaluation_metrics import SIGNAL_FIELDS, write_signal_sample


def update_sarsa_value(q_table, state, action, reward, next_state, next_action,
                       done, actions, alpha, gamma):
    """Mot buoc cap nhat SARSA (On-policy): target dung Q(s', a') cua hanh dong thuc te a'."""
    if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("alpha must be in (0, 1], gamma in [0, 1]")
    if type(action) is not int or action not in actions or not math.isfinite(reward):
        raise ValueError("Update needs a valid action ID and finite reward")
    if not done:
        if next_state is None or type(next_action) is not int or next_action not in actions:
            raise ValueError("A nonterminal SARSA update requires next_state and valid next_action")
    column = actions.index(action)
    values = ql.get_q_values(q_table, state, actions)
    target = reward
    if not done:
        next_col = actions.index(next_action)
        target += gamma * ql.get_q_values(q_table, next_state, actions)[next_col]
    values[column] += alpha * (target - values[column])


def make_metadata(env, **kwargs):
    metadata = ql.make_metadata(env, **kwargs)
    metadata["algorithm"] = "SARSA"
    return metadata


def run_episode(env, q_table, metadata, *, episode, epsilon, rng):
    """Chay mot episode train SARSA (on-policy); chon truoc a' bang cung epsilon-greedy."""
    encoding = metadata["encoding"]
    settings = metadata["training"]
    reward_type = settings.get("reward", "queue_wait")
    wait_weight = settings.get("wait_weight", 0.1)
    if wait_weight is None:
        wait_weight = 0.0
    output = env.output_dir
    output.mkdir(parents=True, exist_ok=False)
    total_reward, queue_seconds, collisions, teleports, unseen = 0, 0, 0, 0, 0
    totals = {"green": 0, "yellow": 0, "all_red": 0}
    action_counts = {action: 0 for action in env.actions}
    steps = 0
    try:
        state = env.reset()
        no_green = ql.init_no_green(env.actions)
        metadata["sumo_version"] = list(env.conn.getVersion())
        run_metadata = {**metadata, "mode": "train", "episode": episode, "sumo_seed": env.seed,
                        "epsilon": epsilon, "exploration_seed": settings["exploration_seed"],
                        "action_order": list(env.actions), "begin": env.begin, "end": env.end,
                        "incoming_lanes": env.incoming_lanes, "outgoing_lanes": env.outgoing_lanes}
        (output / "metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
        with (output / "signals.csv").open("x", newline="", encoding="utf-8") as sf, \
                (output / "actions.csv").open("x", newline="", encoding="utf-8") as af:
            signals = csv.DictWriter(sf, fieldnames=SIGNAL_FIELDS)
            actions = csv.DictWriter(af, fieldnames=(
                "decision", "start", "end", "previous_phase", "action", "next_action", "elapsed",
                "incoming", "outgoing", "encoded_state", "next_encoded_state", "epsilon",
                "q_before", "next_q", "q_after", "green", "yellow", "all_red",
                "queue_seconds", "mean_queue", "max_wait", "reward", "done"))
            signals.writeheader()
            actions.writeheader()
            encoded = ql.encode_state(state, encoding, no_green)
            unseen += encoded not in q_table
            action = ql.choose_action(q_table, encoded, env.actions, epsilon, rng)
            done = False
            while not done:
                before = list(ql.get_q_values(q_table, encoded, env.actions, create=False))
                next_state, _, done, info = env.step(action)
                ql.update_no_green(no_green, action, info["elapsed"])
                max_wait = env.max_incoming_waiting_time() if reward_type == "queue_wait" else 0.0
                reward = ql.compute_reward(reward_type, state, next_state, info,
                                           max_wait=max_wait, wait_weight=wait_weight)
                if done:
                    next_encoded, next_action, next_q = None, None, None
                else:
                    next_encoded = ql.encode_state(next_state, encoding, no_green)
                    unseen += next_encoded not in q_table
                    next_action = ql.choose_action(q_table, next_encoded, env.actions, epsilon, rng)
                    next_q = ql.get_q_values(q_table, next_encoded, env.actions, create=False)[
                        env.actions.index(next_action)]
                update_sarsa_value(q_table, encoded, action, reward, next_encoded, next_action,
                                   done, env.actions, settings["alpha"], settings["gamma"])
                after = ql.get_q_values(q_table, encoded, env.actions, create=False)
                assert info["action"] == action and info["end"] <= env.end
                if not done:
                    assert info["durations"]["green"] == env.green_seconds == 30
                for stage in totals:
                    totals[stage] += info["durations"][stage]
                total_reward += reward
                queue_seconds += info["queue_seconds"]
                action_counts[action] += 1
                for sample in info["samples"]:
                    collisions += len(sample["collisions"])
                    teleports += len(sample["teleports"])
                    write_signal_sample(signals, steps, action, sample)
                actions.writerow({
                    "decision": steps, **{k: info[k] for k in (
                        "start", "end", "previous_phase", "action", "elapsed", "queue_seconds")},
                    "next_action": next_action,
                    **info["durations"], "incoming": json.dumps(state["incoming"]),
                    "outgoing": json.dumps(state["outgoing"]), "encoded_state": json.dumps(encoded),
                    "next_encoded_state": json.dumps(next_encoded), "epsilon": epsilon,
                    "q_before": json.dumps(before), "next_q": next_q,
                    "q_after": json.dumps(after), "mean_queue": info["mean_queue"],
                    "max_wait": max_wait, "reward": reward, "done": done})
                steps += 1
                state, encoded, action = next_state, next_encoded, next_action
            assert env.conn.simulation.getTime() == env.end
            assert sum(totals.values()) == env.end - env.begin
            process = getattr(env.conn, "_process", None)
    finally:
        env.close()
    assert process is None or process.poll() == 0
    statistics = ET.parse(output / "statistics.xml").getroot()
    safety = statistics.find("safety").attrib
    teleport_statistics = statistics.find("teleports").attrib
    assert int(safety["collisions"]) == collisions
    assert len(ET.parse(output / "collisions.xml").getroot().findall("collision")) == collisions
    assert int(teleport_statistics["total"]) == teleports
    warnings = (output / "warnings.log").read_text(encoding="utf-8")
    result = {
        "algorithm": "SARSA", "mode": "train",
        "map": env.map_name, "episode": episode, "sumo_seed": env.seed,
        "training_sumo_seed": settings["sumo_seed"], "exploration_seed": settings["exploration_seed"],
        "training_exploration_seed": settings["exploration_seed"], "epsilon": epsilon,
        "total_reward": total_reward, "queue_seconds": queue_seconds, "q_states": len(q_table),
        "unseen_decisions": unseen, "control_calls": steps, "action_counts": action_counts,
        "begin": env.begin, "end": env.end, "simulation_seconds": env.end - env.begin,
        "total_seconds": totals, "process_closed": process is None or process.poll() == 0,
        "safety_statistics": safety, "teleport_statistics": teleport_statistics,
        "traci_collision_events": collisions, "traci_teleport_starts": teleports,
        "warning_lines": warnings.count("Warning:"),
        "missing_yellow_warnings": warnings.count("Missing yellow phase"),
        "emergency_braking_warnings": warnings.count("performs emergency braking"),
        "emergency_stop_warnings": warnings.count("performs emergency stop"),
        "vehicles": statistics.find("vehicles").attrib,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train(map_name, output, episodes, *, seed=23423, exploration_seed=7,
          alpha=0.1, gamma=0.95, epsilon_start=1.0, epsilon_min=0.05, decay_episodes=15,
          reward_type="queue_wait", wait_weight=0.1,
          state_scheme="phase_demand", overdue_seconds=ql.DEFAULT_OVERDUE_SECONDS):
    """Huan luyen SARSA tren cac episode SUMO doc lap voi RNG kham pha rieng."""
    output = Path(output)
    env = SumoEnv(map_name, seed=seed)
    metadata = make_metadata(env, episodes=episodes, alpha=alpha, gamma=gamma,
                             epsilon_start=epsilon_start, epsilon_min=epsilon_min,
                             exploration_seed=exploration_seed, decay_episodes=decay_episodes,
                             reward_type=reward_type, wait_weight=wait_weight,
                             state_scheme=state_scheme, overdue_seconds=overdue_seconds)
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(exploration_seed)
    q_table = {}
    with (output / "training.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=ql.SUMMARY_FIELDS)
        writer.writeheader()
        for episode in range(1, episodes + 1):
            epsilon = ql.episode_epsilon(episode, decay_episodes, epsilon_start, epsilon_min)
            episode_seed = seed + (episode - 1)
            env = SumoEnv(map_name, output / f"episode_{episode:03d}", episode_seed)
            result = run_episode(env, q_table, metadata, episode=episode, epsilon=epsilon, rng=rng)
            metadata["training"]["episodes_trained"] = episode
            ql.save_q_table(env.output_dir / "q_table.json", q_table, metadata)
            ql.write_summary_row(writer, result)
            file.flush()
            print(json.dumps(result), flush=True)
    ql.save_q_table(output / f"{map_name}_q_table.json", q_table, metadata)
    return q_table, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", choices=("cologne1", "ingolstadt1"))
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23423, help="SUMO seed")
    parser.add_argument("--exploration-seed", type=int, default=7)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--decay-episodes", type=int, default=15)
    parser.add_argument("--reward", choices=ql.REWARD_TYPES, default="queue_wait")
    parser.add_argument("--wait-weight", type=float, default=0.1)
    parser.add_argument("--state", choices=ql.STATE_SCHEMES, default="phase_demand")
    parser.add_argument("--overdue-seconds", type=float, default=ql.DEFAULT_OVERDUE_SECONDS)
    args = parser.parse_args()
    train(args.map, args.output, args.episodes, seed=args.seed,
          exploration_seed=args.exploration_seed, alpha=args.alpha, gamma=args.gamma,
          epsilon_start=args.epsilon_start, epsilon_min=args.epsilon_min,
          decay_episodes=args.decay_episodes, reward_type=args.reward,
          wait_weight=args.wait_weight, state_scheme=args.state,
          overdue_seconds=args.overdue_seconds)


if __name__ == "__main__":
    main()

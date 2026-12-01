"""Tabular Q-Learning: roi rac hoa hang doi theo edge, ID pha xanh goc, dung chung SumoEnv."""

import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sumo_env import ROOT, SumoEnv
from evaluation_metrics import SIGNAL_FIELDS, write_signal_sample


RELATIVE_LEVELS = 3


def episode_epsilon(episode, decay_episodes, epsilon_start, epsilon_min):
    """Giam epsilon tuyen tinh theo thu tu episode (bat dau tu 1)."""
    if type(episode) is not int or episode < 1 or type(decay_episodes) is not int or decay_episodes < 1:
        raise ValueError("Episode and decay length must be positive integers")
    if not 0 <= epsilon_min <= epsilon_start <= 1:
        raise ValueError("Require 0 <= epsilon_min <= epsilon_start <= 1")
    if episode == 1:
        return epsilon_start
    if episode > decay_episodes or epsilon_start == epsilon_min:
        return epsilon_min
    return max(epsilon_min, epsilon_start - (epsilon_start - epsilon_min)
               * (episode - 1) / (decay_episodes - 1))


def build_encoding(env):
    """Anh xa moi pha xanh toi trong so 1/d_i cua tung lane vao (tranh thien vi tap con)."""
    lanes = env.incoming_lanes
    if len(lanes) != len(set(lanes)):
        raise ValueError("Encoding cannot contain duplicate lanes")
    movements = sorted({(incoming, outgoing) for _, incoming, outgoing, _ in env.links})
    counts = {lane: 0 for lane in lanes}
    for incoming, _ in movements:
        counts[incoming] += 1
    phase_lane_weights = {}
    for phase in env.actions:
        served = {(incoming, outgoing) for link_idx, incoming, outgoing, _ in env.links
                  if env.green_states[phase][link_idx] == "G"}
        served_counts = {}
        for incoming, _ in served:
            served_counts[incoming] = served_counts.get(incoming, 0) + 1
        phase_lane_weights[str(phase)] = {
            lane: [served_counts[lane], counts[lane]]
            for lane in sorted(served_counts)
        }
    return {
        "scheme": "phase_demand_weighted",
        "levels": RELATIVE_LEVELS,
        "phase_ids": list(env.actions),
        "incoming_lanes": list(lanes),
        "phase_lane_weights": phase_lane_weights,
    }


def delta_queue_reward(state, next_state):
    """Thuong theo do giam tong hang doi dau vao sau mot buoc dieu khien."""
    return float(sum(state["incoming"]) - sum(next_state["incoming"]))


def encode_state(state, encoding):
    """Ma hoa thanh (top1_phase, current_phase, current_phase_level) theo trong so 1/d_i."""
    lanes = encoding["incoming_lanes"]
    queues = state["incoming"]
    if len(queues) != len(lanes):
        raise ValueError("State must match the saved lane order and lengths")
    if any(type(q) is not int or q < 0 for q in queues):
        raise ValueError("Queues must be nonnegative integer halting counts")
    if type(state["phase"]) is not int or state["phase"] not in encoding["phase_ids"]:
        raise ValueError("Only nonterminal states with a valid green phase can be encoded")
    lane_queue = dict(zip(lanes, queues))
    phase_queues = {
        phase: sum(
            (Fraction(num, den) * lane_queue[lane]
             for lane, (num, den) in encoding["phase_lane_weights"][str(phase)].items()),
            Fraction(0),
        )
        for phase in encoding["phase_ids"]
    }
    max_queue = max(phase_queues.values(), default=Fraction(0))
    top1_phase = -1 if max_queue == 0 else max(encoding["phase_ids"], key=phase_queues.__getitem__)
    cur_queue = phase_queues[state["phase"]]
    cur_level = 0 if cur_queue == 0 else (1 if 2 * cur_queue < max_queue else 2)
    return (top1_phase, state["phase"], cur_level)


def get_q_values(q_table, state, actions, create=True):
    """Chi khoi tao khi chua co dong; evaluate doc dong tam voi create=False."""
    if state not in q_table:
        values = [0.0] * len(actions)
        if create:
            q_table[state] = values
        return values
    return q_table[state]


def choose_action(q_table, state, actions, epsilon=0.0, rng=None):
    """Epsilon-greedy; hoa nhau chon pha dau tien trong actions."""
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    if epsilon > 0:
        if rng is None:
            raise ValueError("Exploration requires a separate random.Random instance")
        if rng.random() < epsilon:
            return rng.choice(actions)
    values = get_q_values(q_table, state, actions, create=False)
    return actions[values.index(max(values))]


def update_q_value(q_table, state, action, reward, next_state, done, actions, alpha, gamma):
    """Mot buoc cap nhat Q(s,a) truc tuyen; gamma giam gia theo quyet dinh, khong theo giay."""
    if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("alpha must be in (0, 1], gamma in [0, 1]")
    if type(action) is not int or action not in actions or not math.isfinite(reward):
        raise ValueError("Update needs a valid action ID and finite reward")
    if not done and next_state is None:
        raise ValueError("A nonterminal update requires next_state")
    column = actions.index(action)
    values = get_q_values(q_table, state, actions)
    target = reward
    if not done:
        target += gamma * max(get_q_values(q_table, next_state, actions))
    values[column] += alpha * (target - values[column])


def environment_config(env):
    return {"begin": env.begin, "end": env.end, "green_seconds": env.green_seconds,
            "yellow_seconds": env.yellow_seconds, "minimum_all_red_seconds": env.minimum_red_seconds,
            "runtime_green_states": [[a, env.green_states[a]] for a in env.actions]}


def source_hashes(env):
    """Ghi lai cac file dau vao goc gom ca demand; khong bao gio sua chung."""
    return {str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(env.config.parent.iterdir()) if path.is_file()}


def make_metadata(env, *, episodes, alpha, gamma, epsilon_start, epsilon_min, exploration_seed,
                  decay_episodes=15):
    if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("alpha must be in (0, 1], gamma in [0, 1]")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    episode_epsilon(1, decay_episodes, epsilon_start, epsilon_min)
    if type(exploration_seed) is not int or not 0 <= exploration_seed < 2**31:
        raise ValueError("exploration_seed must be an integer in [0, 2**31)")
    return {
        "schema_version": 1, "algorithm": "Q-Learning", "map": env.map_name,
        "actions": list(env.actions), "encoding": build_encoding(env),
        "environment": environment_config(env), "source_hashes": source_hashes(env),
        "sumo_version": None,
        "training": {"alpha": alpha, "gamma": gamma, "discount_unit": "decision",
                     "tie_break": "first in actions",
                     "reward": "delta_queue",
                     "seed_schedule": "seed + episode - 1",
                     "episodes_trained": 0, "sumo_seed": env.seed,
                     "exploration_seed": exploration_seed,
                     "episodes_planned": episodes,
                     "epsilon_schedule": {"name": "linear", "start": epsilon_start,
                                          "minimum": epsilon_min, "decay_episodes": decay_episodes}},
    }


def save_q_table(path, q_table, metadata):
    """Cac dong JSON giu khoa tuple va thu tu cot action; chi tao file moi."""
    payload = {"metadata": metadata,
               "rows": [{"state": list(state), "values": values}
                        for state, values in sorted(q_table.items())]}
    content = json.dumps(payload, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as file:
        file.write(content + "\n")


def load_q_table(path, env):
    """Tu choi neu khac map, encoding, thoi gian, du lieu dau vao hoac dong sai dinh dang."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    expected = {"algorithm": "Q-Learning", "map": env.map_name,
                "actions": list(env.actions), "encoding": build_encoding(env),
                "environment": environment_config(env), "source_hashes": source_hashes(env)}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Model {key} does not match the environment")
    encoding = metadata["encoding"]
    q_table = {}
    for row in payload["rows"]:
        state, values = row["state"], row["values"]
        if len(state) != 3 or any(type(x) is not int for x in state):
            raise ValueError("Invalid encoded state in model")
        top1_phase, phase, level = state
        if not (top1_phase == -1 or top1_phase in env.actions):
            raise ValueError("Invalid encoded state in model")
        if phase not in env.actions or not 0 <= level < encoding["levels"]:
            raise ValueError("Invalid encoded state in model")
        if (len(values) != len(env.actions)
                or any(type(q) not in (int, float) or not math.isfinite(q) for q in values)):
            raise ValueError("Invalid Q-values in model")
        state = tuple(state)
        if state in q_table:
            raise ValueError("Duplicate state in model")
        q_table[state] = values
    return q_table, metadata


def run_episode(env, q_table, metadata, *, episode, epsilon, rng):
    """Chay mot episode train; ghi nhan chi so va bang chung cap nhat Q."""
    encoding = metadata["encoding"]
    settings = metadata["training"]
    output = env.output_dir
    output.mkdir(parents=True, exist_ok=False)
    total_reward, queue_seconds, collisions, teleports, unseen = 0, 0, 0, 0, 0
    totals = {"green": 0, "yellow": 0, "all_red": 0}
    action_counts = {action: 0 for action in env.actions}
    steps = 0
    try:
        state = env.reset()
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
                "decision", "start", "end", "previous_phase", "action", "elapsed",
                "incoming", "outgoing", "encoded_state", "next_encoded_state", "epsilon",
                "q_before", "next_max", "q_after", "green", "yellow", "all_red",
                "queue_seconds", "mean_queue", "reward", "done"))
            signals.writeheader()
            actions.writeheader()
            done = False
            while not done:
                encoded = encode_state(state, encoding)
                unseen += encoded not in q_table
                action = choose_action(q_table, encoded, env.actions, epsilon, rng)
                before = list(get_q_values(q_table, encoded, env.actions, create=False))
                next_state, _, done, info = env.step(action)
                reward = delta_queue_reward(state, next_state)
                # Trang thai ket thuc co the co phase=None trong luc vang/do tat ca; khong ma hoa no.
                next_encoded = None if done else encode_state(next_state, encoding)
                next_max = None if done else max(get_q_values(q_table, next_encoded, env.actions, create=False))
                update_q_value(q_table, encoded, action, reward, next_encoded, done,
                               env.actions, settings["alpha"], settings["gamma"])
                after = get_q_values(q_table, encoded, env.actions, create=False)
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
                    **info["durations"], "incoming": json.dumps(state["incoming"]),
                    "outgoing": json.dumps(state["outgoing"]), "encoded_state": json.dumps(encoded),
                    "next_encoded_state": json.dumps(next_encoded), "epsilon": epsilon,
                    "q_before": json.dumps(before), "next_max": next_max,
                    "q_after": json.dumps(after), "mean_queue": info["mean_queue"],
                    "reward": reward, "done": done})
                steps += 1
                state = next_state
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
        "algorithm": "Q-Learning", "mode": "train",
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


SUMMARY_FIELDS = ("map", "mode", "episode", "sumo_seed", "exploration_seed", "training_sumo_seed",
                  "training_exploration_seed", "epsilon", "total_reward", "queue_seconds", "q_states",
                  "unseen_decisions", "control_calls", "action_counts", "traci_collision_events",
                  "traci_teleport_starts", "simulation_seconds")


def write_summary_row(writer, result):
    writer.writerow({key: json.dumps(result[key]) if isinstance(result[key], dict) else result[key]
                     for key in writer.fieldnames})


def train(map_name, output, episodes, *, seed=23423, exploration_seed=7,
          alpha=0.1, gamma=0.95, epsilon_start=1.0, epsilon_min=0.05, decay_episodes=15):
    """Bat dau bang Q moi; giu mot RNG kham pha xuyen suot cac episode SUMO doc lap."""
    output = Path(output)
    env = SumoEnv(map_name, seed=seed)
    metadata = make_metadata(env, episodes=episodes, alpha=alpha, gamma=gamma,
                             epsilon_start=epsilon_start, epsilon_min=epsilon_min,
                             exploration_seed=exploration_seed, decay_episodes=decay_episodes)
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(exploration_seed)
    q_table = {}
    with (output / "training.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for episode in range(1, episodes + 1):
            epsilon = episode_epsilon(episode, decay_episodes, epsilon_start, epsilon_min)
            episode_seed = seed + (episode - 1)
            env = SumoEnv(map_name, output / f"episode_{episode:03d}", episode_seed)
            result = run_episode(env, q_table, metadata, episode=episode, epsilon=epsilon, rng=rng)
            metadata["training"]["episodes_trained"] = episode
            save_q_table(env.output_dir / "q_table.json", q_table, metadata)
            write_summary_row(writer, result)
            file.flush()
            print(json.dumps(result), flush=True)
    save_q_table(output / f"{map_name}_q_table.json", q_table, metadata)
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
    args = parser.parse_args()
    train(args.map, args.output, args.episodes, seed=args.seed,
          exploration_seed=args.exploration_seed, alpha=args.alpha, gamma=args.gamma,
          epsilon_start=args.epsilon_start, epsilon_min=args.epsilon_min,
          decay_episodes=args.decay_episodes)


if __name__ == "__main__":
    main()

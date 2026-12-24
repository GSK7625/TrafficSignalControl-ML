"""Tabular Q-Learning: roi rac hoa hang doi theo edge, ID pha xanh goc, dung chung SumoEnv."""

import argparse
import csv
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
REWARD_TYPES = ("delta_queue", "mean_queue", "queue_wait")
STATE_SCHEMES = ("phase_demand", "phase_demand_wait")
DEFAULT_OVERDUE_SECONDS = 120.0


def init_no_green(actions):
    """Khoi tao bo dem so giay chua duoc cap xanh cho tung pha."""
    return {action: 0.0 for action in actions}


def update_no_green(no_green, action, elapsed):
    """Reset pha vua duoc xanh ve 0; cong elapsed cho cac pha con lai."""
    for phase in no_green:
        no_green[phase] = 0.0 if phase == action else no_green[phase] + float(elapsed)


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


def episode_alpha(episode, decay_episodes, alpha_start, alpha_min=None):
    """Giam alpha tuyen tinh theo episode; giu co dinh alpha_start neu alpha_min la None."""
    if type(episode) is not int or episode < 1 or type(decay_episodes) is not int or decay_episodes < 1:
        raise ValueError("Episode and decay length must be positive integers")
    if not 0 < alpha_start <= 1:
        raise ValueError("alpha_start must be in (0, 1]")
    if alpha_min is None:
        return float(alpha_start)
    if not 0 < alpha_min <= alpha_start <= 1:
        raise ValueError("Require 0 < alpha_min <= alpha_start <= 1")
    if episode == 1:
        return float(alpha_start)
    if episode > decay_episodes or alpha_start == alpha_min:
        return float(alpha_min)
    return max(float(alpha_min), float(alpha_start) - (float(alpha_start) - float(alpha_min))
               * (episode - 1) / (decay_episodes - 1))


def build_encoding(env, *, state_scheme="phase_demand", overdue_seconds=DEFAULT_OVERDUE_SECONDS):
    """Anh xa moi pha xanh toi tap lane vao co tin hieu G (khong dem trung lane)."""
    if state_scheme not in STATE_SCHEMES:
        raise ValueError(f"state_scheme must be one of {STATE_SCHEMES}")
    if (isinstance(overdue_seconds, bool) or not isinstance(overdue_seconds, (int, float))
            or not math.isfinite(overdue_seconds) or overdue_seconds <= 0):
        raise ValueError("overdue_seconds must be a positive finite number")
    lanes = env.incoming_lanes
    if len(lanes) != len(set(lanes)):
        raise ValueError("Encoding cannot contain duplicate lanes")
    lane_set = set(lanes)
    phase_lanes = {
        str(phase): sorted({
            incoming
            for link_idx, incoming, _, _ in env.links
            if env.green_states[phase][link_idx] == "G" and incoming in lane_set
        })
        for phase in env.actions
    }
    encoding = {
        "scheme": state_scheme,
        "levels": RELATIVE_LEVELS,
        "phase_ids": list(env.actions),
        "incoming_lanes": list(lanes),
        "phase_lanes": phase_lanes,
    }
    if state_scheme == "phase_demand_wait":
        encoding["overdue_seconds"] = float(overdue_seconds)
    return encoding


def delta_queue_reward(state, next_state):
    """Thuong theo do giam tong hang doi dau vao sau mot buoc dieu khien."""
    return float(sum(state["incoming"]) - sum(next_state["incoming"]))


def compute_reward(reward_type, state, next_state, info, *, max_wait=0.0, wait_weight=0.1):
    """Tinh reward theo cong thuc da chon: delta_queue, mean_queue hoac queue_wait."""
    if reward_type not in REWARD_TYPES:
        raise ValueError(f"reward_type must be one of {REWARD_TYPES}")
    if not math.isfinite(wait_weight) or wait_weight < 0:
        raise ValueError("wait_weight must be a nonnegative finite number")
    if not math.isfinite(max_wait) or max_wait < 0:
        raise ValueError("max_wait must be a nonnegative finite number")
    if reward_type == "delta_queue":
        return delta_queue_reward(state, next_state)
    if reward_type == "mean_queue":
        return -float(info["mean_queue"])
    return -float(info["mean_queue"]) - float(wait_weight) * float(max_wait)


def encode_state(state, encoding, no_green=None):
    """Ma hoa thanh (top1_phase, current_phase, current_phase_level[, overdue_phase])."""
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
        phase: sum(lane_queue[lane] for lane in encoding["phase_lanes"][str(phase)])
        for phase in encoding["phase_ids"]
    }
    max_queue = max(phase_queues.values(), default=0)
    top1_phase = -1 if max_queue == 0 else max(encoding["phase_ids"], key=phase_queues.__getitem__)
    cur_queue = phase_queues[state["phase"]]
    cur_level = 0 if cur_queue == 0 else (1 if 2 * cur_queue < max_queue else 2)
    scheme = encoding.get("scheme")
    if scheme == "phase_demand":
        return (top1_phase, state["phase"], cur_level)
    if scheme == "phase_demand_wait":
        if not isinstance(no_green, dict):
            raise ValueError("phase_demand_wait requires a no_green dict")
        for phase in encoding["phase_ids"]:
            if phase not in no_green:
                raise ValueError(f"no_green missing phase {phase}")
            value = no_green[phase]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("no_green values must be nonnegative finite numbers")
        overdue = encoding["overdue_seconds"]
        candidates = [
            p for p in encoding["phase_ids"]
            if p != state["phase"] and phase_queues[p] > 0 and no_green[p] >= overdue
        ]
        overdue_phase = (
            -1 if not candidates
            else max(candidates, key=lambda p: (no_green[p], phase_queues[p]))
        )
        return (top1_phase, state["phase"], cur_level, overdue_phase)
    raise ValueError(f"Unsupported encoding scheme: {scheme}")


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
                  decay_episodes=15, reward_type="queue_wait", wait_weight=0.1,
                  state_scheme="phase_demand", overdue_seconds=DEFAULT_OVERDUE_SECONDS,
                  alpha_min=None):
    if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("alpha must be in (0, 1], gamma in [0, 1]")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if reward_type not in REWARD_TYPES:
        raise ValueError(f"reward_type must be one of {REWARD_TYPES}")
    if not math.isfinite(wait_weight) or wait_weight < 0:
        raise ValueError("wait_weight must be a nonnegative finite number")
    episode_epsilon(1, decay_episodes, epsilon_start, epsilon_min)
    if alpha_min is not None:
        episode_alpha(1, decay_episodes, alpha, alpha_min)
    if type(exploration_seed) is not int or not 0 <= exploration_seed < 2**31:
        raise ValueError("exploration_seed must be an integer in [0, 2**31)")
    training = {"alpha": alpha, "gamma": gamma, "discount_unit": "decision",
                "tie_break": "first in actions",
                "reward": reward_type,
                "wait_weight": float(wait_weight) if reward_type == "queue_wait" else None,
                "seed_schedule": "seed + episode - 1",
                "episodes_trained": 0, "sumo_seed": env.seed,
                "exploration_seed": exploration_seed,
                "episodes_planned": episodes,
                "epsilon_schedule": {"name": "linear", "start": epsilon_start,
                                     "minimum": epsilon_min, "decay_episodes": decay_episodes}}
    if alpha_min is not None:
        training["alpha_schedule"] = {"name": "linear", "start": alpha,
                                      "minimum": alpha_min, "decay_episodes": decay_episodes}
    return {
        "schema_version": 1, "algorithm": "Q-Learning", "map": env.map_name,
        "actions": list(env.actions),
        "encoding": build_encoding(env, state_scheme=state_scheme, overdue_seconds=overdue_seconds),
        "environment": environment_config(env), "source_hashes": source_hashes(env),
        "sumo_version": None,
        "training": training,
    }


def save_q_table(path, q_table, metadata):
    """Cac dong JSON giu khoa tuple va thu tu cot action; chi tao file moi."""
    payload = {"metadata": metadata,
               "rows": [{"state": list(state), "values": values}
                        for state, values in sorted(q_table.items())]}
    content = json.dumps(payload, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as file:
        file.write(content + "\n")


def load_q_table(path, env, *, expected_algorithm="Q-Learning"):
    """Tu choi neu khac map, encoding, thoi gian, du lieu dau vao hoac dong sai dinh dang."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    enc = metadata.get("encoding")
    scheme = enc.get("scheme") if isinstance(enc, dict) else None
    if scheme not in STATE_SCHEMES:
        raise ValueError("Model encoding does not match the environment")
    overdue_seconds = enc.get("overdue_seconds", DEFAULT_OVERDUE_SECONDS)
    try:
        expected_encoding = build_encoding(
            env, state_scheme=scheme, overdue_seconds=overdue_seconds
        )
    except ValueError as exc:
        raise ValueError("Model encoding does not match the environment") from exc
    expected = {"algorithm": expected_algorithm, "map": env.map_name,
                "actions": list(env.actions), "encoding": expected_encoding,
                "environment": environment_config(env), "source_hashes": source_hashes(env)}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Model {key} does not match the environment")
    encoding = metadata["encoding"]
    expected_len = 4 if scheme == "phase_demand_wait" else 3
    q_table = {}
    for row in payload["rows"]:
        state, values = row["state"], row["values"]
        if len(state) != expected_len or any(type(x) is not int for x in state):
            raise ValueError("Invalid encoded state in model")
        top1_phase, phase, level = state[:3]
        if not (top1_phase == -1 or top1_phase in env.actions):
            raise ValueError("Invalid encoded state in model")
        if phase not in env.actions or not 0 <= level < encoding["levels"]:
            raise ValueError("Invalid encoded state in model")
        if scheme == "phase_demand_wait":
            overdue_phase = state[3]
            if not (overdue_phase == -1 or overdue_phase in env.actions):
                raise ValueError("Invalid encoded state in model")
        if (len(values) != len(env.actions)
                or any(type(q) not in (int, float) or not math.isfinite(q) for q in values)):
            raise ValueError("Invalid Q-values in model")
        state = tuple(state)
        if state in q_table:
            raise ValueError("Duplicate state in model")
        q_table[state] = values
    return q_table, metadata


def run_episode(env, q_table, metadata, *, episode, epsilon, rng, alpha=None):
    """Chay mot episode train; ghi nhan chi so va bang chung cap nhat Q."""
    encoding = metadata["encoding"]
    settings = metadata["training"]
    step_alpha = settings["alpha"] if alpha is None else alpha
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
        no_green = init_no_green(env.actions)
        metadata["sumo_version"] = list(env.conn.getVersion())
        run_metadata = {**metadata, "mode": "train", "episode": episode, "sumo_seed": env.seed,
                        "epsilon": epsilon, "alpha": step_alpha,
                        "exploration_seed": settings["exploration_seed"],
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
                "queue_seconds", "mean_queue", "max_wait", "reward", "done"))
            signals.writeheader()
            actions.writeheader()
            done = False
            while not done:
                encoded = encode_state(state, encoding, no_green)
                unseen += encoded not in q_table
                action = choose_action(q_table, encoded, env.actions, epsilon, rng)
                before = list(get_q_values(q_table, encoded, env.actions, create=False))
                next_state, _, done, info = env.step(action)
                update_no_green(no_green, action, info["elapsed"])
                max_wait = env.max_incoming_waiting_time() if reward_type == "queue_wait" else 0.0
                reward = compute_reward(reward_type, state, next_state, info,
                                        max_wait=max_wait, wait_weight=wait_weight)
                # Trang thai ket thuc co the co phase=None trong luc vang/do tat ca; khong ma hoa no.
                next_encoded = None if done else encode_state(next_state, encoding, no_green)
                next_max = None if done else max(get_q_values(q_table, next_encoded, env.actions, create=False))
                update_q_value(q_table, encoded, action, reward, next_encoded, done,
                               env.actions, step_alpha, settings["gamma"])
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
                    "max_wait": max_wait, "reward": reward, "done": done})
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
        "alpha": step_alpha,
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
          alpha=0.1, alpha_min=None, gamma=0.95, epsilon_start=1.0, epsilon_min=0.05,
          decay_episodes=15, reward_type="queue_wait", wait_weight=0.1,
          state_scheme="phase_demand", overdue_seconds=DEFAULT_OVERDUE_SECONDS):
    """Bat dau bang Q moi; giu mot RNG kham pha xuyen suot cac episode SUMO doc lap."""
    output = Path(output)
    env = SumoEnv(map_name, seed=seed)
    metadata = make_metadata(env, episodes=episodes, alpha=alpha, alpha_min=alpha_min, gamma=gamma,
                             epsilon_start=epsilon_start, epsilon_min=epsilon_min,
                             exploration_seed=exploration_seed, decay_episodes=decay_episodes,
                             reward_type=reward_type, wait_weight=wait_weight,
                             state_scheme=state_scheme, overdue_seconds=overdue_seconds)
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(exploration_seed)
    q_table = {}
    with (output / "training.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for episode in range(1, episodes + 1):
            epsilon = episode_epsilon(episode, decay_episodes, epsilon_start, epsilon_min)
            step_alpha = episode_alpha(episode, decay_episodes, alpha, alpha_min)
            episode_seed = seed + (episode - 1)
            env = SumoEnv(map_name, output / f"episode_{episode:03d}", episode_seed)
            result = run_episode(env, q_table, metadata, episode=episode, epsilon=epsilon,
                                 rng=rng, alpha=step_alpha)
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
    parser.add_argument("--alpha-min", type=float, default=None,
                        help="Neu dat, giam tuyen tinh alpha tu --alpha ve --alpha-min theo --decay-episodes")
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--decay-episodes", type=int, default=15)
    parser.add_argument("--reward", choices=REWARD_TYPES, default="queue_wait")
    parser.add_argument("--wait-weight", type=float, default=0.1)
    parser.add_argument("--state", choices=STATE_SCHEMES, default="phase_demand")
    parser.add_argument("--overdue-seconds", type=float, default=DEFAULT_OVERDUE_SECONDS)
    args = parser.parse_args()
    train(args.map, args.output, args.episodes, seed=args.seed,
          exploration_seed=args.exploration_seed, alpha=args.alpha, alpha_min=args.alpha_min,
          gamma=args.gamma, epsilon_start=args.epsilon_start, epsilon_min=args.epsilon_min,
          decay_episodes=args.decay_episodes, reward_type=args.reward,
          wait_weight=args.wait_weight, state_scheme=args.state,
          overdue_seconds=args.overdue_seconds)


if __name__ == "__main__":
    main()

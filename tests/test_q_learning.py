"""Kiem tra tabular Q-Learning, 4 truc cai tien va chay tich hop SUMO ngan."""

import copy
import csv
import json
import math
import random

import pytest

import evaluate
import q_learning as ql
from sumo_env import SumoEnv


def test_configurable_bins_and_encoding_mismatch(tmp_path):
    env = SumoEnv("cologne1")
    encoding = ql.build_encoding(env, (0, 4, 14))
    for queue, expected in [(0, 0), (1, 1), (4, 1), (5, 2), (14, 2), (15, 3), (113, 3)]:
        state = dict(incoming=[queue] + [0] * 7, outgoing=[0] * 8, phase=7)
        assert ql.encode_state(state, encoding) == (expected, 0, 0, 0, 0, 0, 0, 0, 7)

    metadata = ql.make_metadata(env, episodes=15, alpha=.1, gamma=.95,
                                epsilon_start=1, epsilon_min=.05, exploration_seed=7,
                                queue_bins=(0, 4, 14))
    table = {(3, 2, 1, 0, 0, 0, 0, 0, 7): [-1.] * 8}
    path = tmp_path / "new.json"
    ql.save_q_table(path, table, metadata)
    assert ql.load_q_table(path, env, (0, 4, 14)) == (table, metadata)
    with pytest.raises(ValueError, match="encoding"):
        ql.load_q_table(path, env)


@pytest.mark.parametrize("bins", [(), (4,), (0, 4, 4), (0, -1), (0, 4.5), (False, 4)])
def test_invalid_queue_thresholds_rejected(bins):
    with pytest.raises(ValueError, match="queue_bins"):
        ql.build_encoding(SumoEnv("cologne1"), bins)


@pytest.mark.parametrize("name,groups", [("cologne1", 4), ("ingolstadt1", 3)])
def test_encoding_real_edges_unique_lanes_and_bins(name, groups):
    env = SumoEnv(name)
    encoding = ql.build_encoding(env)
    for side in ("incoming", "outgoing"):
        lanes = getattr(env, side + "_lanes")
        grouped = encoding[side + "_groups"]
        assert len(grouped) == groups
        assert [g["edge"] for g in grouped] == sorted(g["edge"] for g in grouped)
        flattened = [lane for g in grouped for lane in g["lanes"]]
        assert sorted(flattened) == sorted(lanes)
        assert len(flattened) == len(set(flattened))
        assert all(lane.rsplit("_", 1)[0] == g["edge"]
                   for g in grouped for lane in g["lanes"])
    for count, level in [(0, 0), (1, 1), (4, 1), (5, 2), (100, 2)]:
        state = {"incoming": [0] * len(env.incoming_lanes),
                 "outgoing": [0] * len(env.outgoing_lanes), "phase": env.actions[-1]}
        state["incoming"][0] = count
        encoded = ql.encode_state(state, encoding)
        assert encoded == (level,) + (0,) * (2 * groups - 1) + (env.actions[-1],)


def test_encoding_sums_before_binning_and_respects_input_lane_order():
    env = SumoEnv("cologne1")
    env.incoming_lanes = tuple(reversed(env.incoming_lanes))
    encoding = ql.build_encoding(env)
    state = {"incoming": (0, 0, 0, 0, 0, 0, 2, 3),
             "outgoing": (0, 1, 0, 4, 0, 5, 0, 0), "phase": 7}
    assert ql.encode_state(state, encoding) == (2, 0, 0, 0, 1, 1, 2, 0, 7)
    env.incoming_lanes += (env.incoming_lanes[0],)
    with pytest.raises(ValueError, match="duplicate"):
        ql.build_encoding(env)


@pytest.mark.parametrize("change", ["length", "negative", "phase", "fraction"])
def test_encoding_rejects_invalid_state(change):
    env = SumoEnv("ingolstadt1")
    state = {"incoming": [0] * 7, "outgoing": [0] * 6, "phase": 0}
    if change == "length":
        state["incoming"] = [0]
    elif change == "phase":
        state["phase"] = None
    else:
        state["incoming"][0] = -1 if change == "negative" else 0.5
    with pytest.raises(ValueError):
        ql.encode_state(state, ql.build_encoding(env))


def test_overdue_edge_threshold_tie_queue_reset_and_observed_green():
    env = SumoEnv("cologne1")
    encoding = ql.build_encoding(env, overdue_state=True)
    demand = ql.EdgeDemand(env, encoding)
    state = dict(phase=0, incoming=[1] * len(env.incoming_lanes),
                 outgoing=[0] * len(env.outgoing_lanes))
    for now, expected in [(10, 0), (309, 0), (310, 1)]:
        demand.observe(state, now)
        assert ql.encode_state(state, encoding)[-1] == expected

    # Lenh doi pha bi cat trong vang/do: chua co mau G de reset tuoi.
    signal = env.green_states[1]
    demand.record_green([{"signal": signal.replace("G", "y")}, {"signal": "r" * len(signal)}])
    demand.observe(state, 320)
    assert state["overdue_edge"] == 1
    demand.record_green([{"signal": signal}])
    demand.observe(state, 350)
    assert state["overdue_edge"] == 2
    for lane in encoding["incoming_groups"][1]["lanes"]:
        state["incoming"][env.incoming_lanes.index(lane)] = 0
    demand.observe(state, 351)
    assert state["overdue_edge"] == 3
    ql.EdgeDemand(env, encoding).observe(state, 351)
    assert state["overdue_edge"] == 0


def test_overdue_model_checks_metadata_and_edge_code(tmp_path):
    env = SumoEnv("cologne1")
    metadata = ql.make_metadata(env, episodes=1, alpha=.1, gamma=.95, epsilon_start=1,
                                epsilon_min=.05, exploration_seed=7, overdue_state=True)
    key = (2, 2, 2, 2, 0, 0, 0, 0, 7, 4)
    table = {key: [0.] * 8}
    model = tmp_path / "model.json"
    ql.save_q_table(model, table, metadata)
    assert ql.load_q_table(model, env) == (table, metadata)
    for change in ("code", "threshold", "version", "edge_order", "length"):
        payload = json.loads(model.read_text(encoding="utf-8"))
        encoding = payload["metadata"]["encoding"]
        if change == "code":
            payload["rows"][0]["state"][-1] = 5
        elif change == "threshold":
            encoding["overdue_seconds"] = 299
        elif change == "version":
            encoding["state_version"] = "unknown"
        elif change == "edge_order":
            encoding["incoming_groups"].reverse()
        else:
            payload["rows"][0]["state"].pop()
        bad = tmp_path / f"{change}.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            ql.load_q_table(bad, env)


@pytest.mark.parametrize("area,elapsed,age,weight,expected", [
    (0, 30, 0, 15, (0, 0)), (3000, 30, 300, 15, (0, -100)),
    (300, 30, 450, 5, (.5, -12.5)), (400, 40, 450, 0, (.5, -10)),
    (400, 40, 900, 15, (1, -25))])
def test_starvation_reward_by_hand_and_metadata(area, elapsed, age, weight, expected):
    assert ql.reward_components(area / elapsed, age, weight) == expected
    assert ql.model_reward({"schema_version": 1}) == ql.reward_config(0)
    for bad in (None, {}, {"version": "mean-queue-v1", "lambda": 5},
                {**ql.reward_config(5), "ramp_seconds": 30}):
        with pytest.raises(ValueError):
            ql.model_reward({"schema_version": 2, "reward": bad})
    for bad_weight in (-1, math.nan, math.inf):
        with pytest.raises(ValueError):
            ql.reward_config(bad_weight)


def test_q_initialization_independent_rows_and_read_only_unknown():
    table = {}
    actions = (0, 2, 4)
    assert ql.get_q_values(table, (0,), actions, create=False) == [0, 0, 0]
    assert table == {}
    first = ql.get_q_values(table, (0,), actions)
    second = ql.get_q_values(table, (1,), actions)
    first[0] = -2
    assert second == [0, 0, 0]
    assert table[(0,)] == [-2, 0, 0]


def test_epsilon_greedy_action_ids_negative_values_and_ties():
    actions = (4, 2, 0)
    state = (0,)
    table = {state: [-5, -1, -1]}
    assert ql.choose_action(table, state, actions) == 2
    rng = random.Random(7)
    assert {ql.choose_action(table, state, actions, 1, rng) for _ in range(100)} == set(actions)
    assert ql.choose_action({}, state, actions) == 4
    assert table == {state: [-5, -1, -1]}


def test_untried_first_uses_update_counts_only_when_exploring():
    state, actions = (0,), (0, 2, 4)
    table = {state: [0, 0, 0]}
    counts = {(state, 0): 2, (state, 2): 1, ((1,), 4): 3}
    rng = random.Random(7)
    assert ql.choose_action(table, state, actions, 1, rng, update_counts=counts) == 4
    assert ql.choose_action(table, state, actions, 0, update_counts=counts) == 0
    counts[state, 4] = 1
    original_rng, variant_rng = random.Random(17), random.Random(17)
    for _ in range(30):
        assert ql.choose_action(table, state, actions, 1, variant_rng, update_counts=counts) == (
            ql.choose_action(table, state, actions, 1, original_rng))


@pytest.mark.parametrize("epsilon", [-0.1, 1.1, float("nan")])
def test_invalid_epsilon(epsilon):
    with pytest.raises(ValueError):
        ql.choose_action({}, (0,), (0, 2, 4), epsilon, random.Random(7))


def test_q_update_hand_calculation_and_terminal_done():
    table = {(0,): [0, 2, -3], (1,): [-4, 6, 1]}
    # Q(s,2) = 2 + 0.1 * (-5 + 0.95*6 - 2) = 1.87 (tinh tay).
    ql.update_q_value(table, (0,), 2, -5, (1,), False, (0, 2, 4), .1, .95)
    assert table[(0,)] == pytest.approx([0, 1.87, -3])
    assert table[(1,)] == [-4, 6, 1]
    # done=True: target chi la reward, khong doc/tao next_state.
    ql.update_q_value(table, (0,), 4, -10, (99,), True, (0, 2, 4), 1, 1)
    assert table[(0,)][2] == -10
    assert (99,) not in table


def test_negative_initial_q_is_used_for_successor_and_preserves_learned_cells():
    actions = (4, 0, 2)
    table = {}
    assert ql.get_q_values(table, (1,), actions, create=False, initial_q=-20) == [-20] * 3
    assert table == {}
    ql.update_q_value(table, (1,), 0, -5, (2,), False, actions, .5, .5, initial_q=-20)
    # target = -5 + 0.5 * (-20) = -15. Chi cot cua pha 0 duoc cap nhat.
    assert table == {(1,): [-20, -17.5, -20], (2,): [-20, -20, -20]}
    assert ql.choose_action(table, (1,), actions, initial_q=-20) == 0


@pytest.mark.parametrize("alpha,gamma", [(0, .95), (-1, .95), (1.1, .95),
                                         (.1, -1), (.1, 1.1), (float("nan"), .95)])
def test_invalid_learning_parameters_do_not_mutate(alpha, gamma):
    table = {}
    with pytest.raises(ValueError):
        ql.update_q_value(table, (0,), 2, -1, None, True, (0, 2, 4), alpha, gamma)
    assert table == {}


def test_linear_epsilon_schedule():
    assert [ql.episode_epsilon(i, 3, 1, .05) for i in range(1, 4)] == pytest.approx([1, .525, .05])
    assert ql.episode_epsilon(1, 1, 1, .05) == 1
    assert ql.episode_epsilon(20, 15, 1, .05) == .05


def test_save_load_metadata_and_overwrite_protection(tmp_path):
    env = SumoEnv("ingolstadt1")
    metadata = ql.make_metadata(env, episodes=3, alpha=.1, gamma=.95,
                                epsilon_start=1, epsilon_min=.05, exploration_seed=7)
    state = (0, 1, 2, 0, 1, 2, 4)
    table = {state: [-1.5, 0, 2.25]}
    path = tmp_path / "model.json"
    ql.save_q_table(path, table, metadata)
    assert ql.load_q_table(path, env) == (table, metadata)
    with pytest.raises(FileExistsError):
        ql.save_q_table(path, {}, metadata)
    with pytest.raises(ValueError, match="map"):
        ql.load_q_table(path, SumoEnv("cologne1"))


@pytest.mark.parametrize("change", ["encoding", "q_length", "q_nan", "state", "duplicate", "timing"])
def test_load_rejects_incompatible_or_malformed_model(tmp_path, change):
    env = SumoEnv("ingolstadt1")
    meta = ql.make_metadata(env, episodes=1, alpha=.1, gamma=.95,
                            epsilon_start=1, epsilon_min=.05, exploration_seed=7)
    path = tmp_path / "model.json"
    ql.save_q_table(path, {(0, 0, 0, 0, 0, 0, 0): [0, 0, 0]}, meta)
    data = json.loads(path.read_text())
    if change == "encoding":
        data["metadata"]["encoding"]["incoming_lanes"].reverse()
    elif change == "timing":
        data["metadata"]["environment"]["green_seconds"] = 20
    elif change == "q_length":
        data["rows"][0]["values"] = [0]
    elif change == "q_nan":
        data["rows"][0]["values"][0] = float("nan")
    elif change == "duplicate":
        data["rows"].append(data["rows"][0])
    else:
        data["rows"][0]["state"][-1] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ql.load_q_table(path, env)


def test_real_train_save_load_and_read_only_evaluation(tmp_path, monkeypatch):
    real_env = ql.SumoEnv
    environments = []

    def short_env(*args, **kwargs):
        env = real_env(*args, **kwargs)
        env.end = env.begin + 47
        environments.append(env)
        return env

    monkeypatch.setattr(ql, "SumoEnv", short_env)
    monkeypatch.setattr(evaluate, "SumoEnv", short_env)
    output = tmp_path / "train"
    table, metadata = ql.train("ingolstadt1", output, episodes=2)
    assert metadata["training"]["episodes_trained"] == 2
    assert table and any(value < 0 for row in table.values() for value in row)
    model = output / "ingolstadt1_q_table.json"
    assert ql.load_q_table(model, short_env("ingolstadt1"))[0] == table
    before_bytes = model.read_bytes()
    with (output / "training.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert [float(row["epsilon"]) for row in rows] == pytest.approx([1, 1 - .95 / 14])

    result = evaluate.run_evaluation("ingolstadt1", "QL", 42, tmp_path / "eval", model)
    assert result["simulation_seconds"] == 47 and result["process_closed"]
    assert model.read_bytes() == before_bytes
    assert all(env.conn is None for env in environments)
    with pytest.raises(FileExistsError):
        ql.train("ingolstadt1", output, episodes=1)


def test_episode_error_closes_real_sumo(tmp_path, monkeypatch):
    processes, envs = [], []
    real_env = ql.SumoEnv

    def capture(*args, **kwargs):
        env = real_env(*args, **kwargs)
        envs.append(env)
        return env

    def fail(*args, **kwargs):
        processes.append(envs[-1].conn._process)
        raise ValueError("decision failure")

    monkeypatch.setattr(ql, "SumoEnv", capture)
    monkeypatch.setattr(ql, "choose_action", fail)
    with pytest.raises(ValueError, match="decision failure"):
        ql.train("ingolstadt1", tmp_path / "failed", episodes=1)
    assert all(env.conn is None for env in envs)
    assert processes[0].poll() == 0


@pytest.mark.parametrize("seconds,stage", [(2, "yellow"), (7, "all_red")])
def test_terminal_transition_is_not_encoded(tmp_path, seconds, stage):
    env = SumoEnv("ingolstadt1", tmp_path / stage)
    env.end = env.begin + seconds
    meta = ql.make_metadata(env, episodes=1, alpha=.1, gamma=.95,
                            epsilon_start=1, epsilon_min=.05, exploration_seed=7)
    table = {(0, 0, 0, 0, 0, 0, 0): [-2, -1, 1]}
    before = copy.deepcopy(table)
    result = ql.run_episode(env, table, meta, episode=1, epsilon=0.0, rng=random.Random(7))
    assert result["simulation_seconds"] == seconds and result["process_closed"]
    with (env.output_dir / "actions.csv").open(newline="") as f:
        row, = list(csv.DictReader(f))
    assert row["next_encoded_state"] == "null" and row["done"] == "True"
    assert float(row["green"]) == 0
    assert table[(0, 0, 0, 0, 0, 0, 0)] != before[(0, 0, 0, 0, 0, 0, 0)]
    with (env.output_dir / "signals.csv").open(newline="") as f:
        assert list(csv.DictReader(f))[-1]["stage"] == stage


@pytest.mark.parametrize("kwargs", [{"episodes": 0}, {"episodes": 1, "alpha": 0},
                                    {"episodes": 1, "gamma": 2},
                                    {"episodes": 1, "epsilon_min": 2},
                                    {"episodes": 1, "exploration_strategy": "unknown"},
                                    {"episodes": 1, "exploration_seed": -1}])
def test_invalid_training_settings_create_no_output(tmp_path, kwargs):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        ql.train("ingolstadt1", output, **kwargs)
    assert not output.exists()

"""Kiem tra tabular Q-Learning va chay tich hop SUMO ngan."""

import copy
import csv
import json
import random

import pytest

import evaluate
import q_learning as ql
from sumo_env import SumoEnv


@pytest.mark.parametrize("name", ["cologne1", "ingolstadt1"])
def test_encoding_real_edges_unique_lanes_and_bins(name):
    env = SumoEnv(name)
    encoding = ql.build_encoding(env)
    assert encoding["scheme"] == "phase_demand"
    assert encoding["levels"] == 3
    lanes = encoding["incoming_lanes"]
    assert lanes == list(env.incoming_lanes)
    assert len(lanes) == len(set(lanes))
    assert set(encoding["phase_lanes"]) == {str(a) for a in env.actions}
    for p_lanes in encoding["phase_lanes"].values():
        assert len(p_lanes) == len(set(p_lanes)) and set(p_lanes) <= set(lanes)

    zero_state = {"incoming": [0] * len(lanes), "phase": env.actions[-1]}
    assert ql.encode_state(zero_state, encoding) == (-1, env.actions[-1], 0)

    if name == "cologne1":
        phase0, lane0 = 0, "28198821#3_0"
        phase_other, lane_other = 4, "23429231#1_0"
    else:
        phase0, lane0 = 2, "201963537#1_3"
        phase_other, lane_other = 4, "164051413_2"
    for scale in (1, 10):
        state = {"incoming": [0] * len(lanes), "phase": phase0}
        state["incoming"][lanes.index(lane0)] = 4 * scale
        state["incoming"][lanes.index(lane_other)] = 10 * scale
        assert ql.encode_state(state, encoding) == (phase_other, phase0, 1)
        state["incoming"][lanes.index(lane0)] = 5 * scale
        assert ql.encode_state(state, encoding) == (phase_other, phase0, 2)


def test_encoding_sums_before_binning_and_respects_input_lane_order():
    env = SumoEnv("cologne1")
    env.incoming_lanes = tuple(reversed(env.incoming_lanes))
    encoding = ql.build_encoding(env)
    lanes = encoding["incoming_lanes"]
    p0, p_other = 0, 4
    p0_lanes = encoding["phase_lanes"][str(p0)]
    p_other_lane = encoding["phase_lanes"][str(p_other)][0]
    assert len(p0_lanes) == 2
    queues = [0] * len(lanes)
    queues[lanes.index(p_other_lane)] = 10
    queues[lanes.index(p0_lanes[0])] = 2
    queues[lanes.index(p0_lanes[1])] = 3
    assert ql.encode_state({"incoming": queues, "phase": p0}, encoding) == (p_other, p0, 2)
    queues[lanes.index(p0_lanes[1])] = 2
    assert ql.encode_state({"incoming": queues, "phase": p0}, encoding) == (p_other, p0, 1)
    env.incoming_lanes += (env.incoming_lanes[0],)
    with pytest.raises(ValueError, match="duplicate"):
        ql.build_encoding(env)


def test_delta_queue_reward():
    assert ql.delta_queue_reward({"incoming": (5, 3)}, {"incoming": (2, 1)}) == 5.0
    assert ql.delta_queue_reward({"incoming": (2, 1)}, {"incoming": (5, 3)}) == -5.0


def test_compute_reward_variants_and_validation():
    assert ql.compute_reward("delta_queue", {"incoming": (5, 3)}, {"incoming": (2, 1)}, {}) == 5.0
    assert ql.compute_reward("mean_queue", {}, {}, {"mean_queue": 12.5}) == -12.5
    assert ql.compute_reward(
        "queue_wait", {}, {}, {"mean_queue": 10.0}, max_wait=50.0, wait_weight=0.1
    ) == pytest.approx(-15.0)
    with pytest.raises(ValueError, match="reward_type"):
        ql.compute_reward("unknown", {}, {}, {"mean_queue": 0.0})
    with pytest.raises(ValueError, match="wait_weight"):
        ql.compute_reward("queue_wait", {}, {}, {"mean_queue": 0.0}, wait_weight=-0.1)
    with pytest.raises(ValueError, match="wait_weight"):
        ql.compute_reward("queue_wait", {}, {}, {"mean_queue": 0.0}, wait_weight=float("nan"))
    with pytest.raises(ValueError, match="max_wait"):
        ql.compute_reward("queue_wait", {}, {}, {"mean_queue": 0.0}, max_wait=-1.0)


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


def test_episode_alpha_schedule_and_validation():
    assert ql.episode_alpha(1, 10, 0.1) == pytest.approx(0.1)
    assert ql.episode_alpha(5, 10, 0.1) == pytest.approx(0.1)
    assert ql.episode_alpha(20, 10, 0.1, None) == pytest.approx(0.1)

    assert ql.episode_alpha(1, 5, 0.1, 0.02) == pytest.approx(0.1)
    assert ql.episode_alpha(3, 5, 0.1, 0.02) == pytest.approx(0.06)
    assert ql.episode_alpha(5, 5, 0.1, 0.02) == pytest.approx(0.02)
    assert ql.episode_alpha(8, 5, 0.1, 0.02) == pytest.approx(0.02)
    assert ql.episode_alpha(1, 1, 0.1, 0.02) == pytest.approx(0.1)
    assert ql.episode_alpha(2, 1, 0.1, 0.02) == pytest.approx(0.02)
    assert ql.episode_alpha(3, 5, 0.05, 0.05) == pytest.approx(0.05)

    for kwargs in (
        dict(episode=0, decay_episodes=5, alpha_start=0.1, alpha_min=0.02),
        dict(episode=1, decay_episodes=0, alpha_start=0.1, alpha_min=0.02),
        dict(episode=1, decay_episodes=5, alpha_start=0.1, alpha_min=0.0),
        dict(episode=1, decay_episodes=5, alpha_start=0.1, alpha_min=-0.01),
        dict(episode=1, decay_episodes=5, alpha_start=0.1, alpha_min=0.2),
        dict(episode=1, decay_episodes=5, alpha_start=0.0, alpha_min=None),
        dict(episode=1, decay_episodes=5, alpha_start=1.2, alpha_min=None),
    ):
        with pytest.raises(ValueError):
            ql.episode_alpha(**kwargs)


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
    state = (0, 4, 2)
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
    ql.save_q_table(path, {(-1, 0, 0): [0, 0, 0]}, meta)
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
        data["rows"][0]["state"][-2] = 1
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
    assert metadata["training"]["reward"] == "queue_wait"
    assert metadata["training"]["wait_weight"] == 0.1
    assert table and any(value != 0 for row in table.values() for value in row)
    with (output / "episode_001" / "actions.csv").open(newline="") as f:
        action_rows = list(csv.DictReader(f))
    assert action_rows and "max_wait" in action_rows[0]
    for row in action_rows:
        max_wait = float(row["max_wait"])
        mean_queue = float(row["mean_queue"])
        assert max_wait >= 0 and max_wait == max_wait
        assert float(row["reward"]) == pytest.approx(-mean_queue - 0.1 * max_wait)
    model = output / "ingolstadt1_q_table.json"
    assert ql.load_q_table(model, short_env("ingolstadt1"))[0] == table
    before_bytes = model.read_bytes()
    with (output / "training.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert [int(row["sumo_seed"]) for row in rows] == [23423, 23424]
    assert [int(row["training_sumo_seed"]) for row in rows] == [23423, 23423]
    assert [float(row["epsilon"]) for row in rows] == pytest.approx([1, 1 - .95 / 14])

    result = evaluate.run_evaluation("ingolstadt1", "QL", 42, tmp_path / "eval", model)
    assert result["simulation_seconds"] == 47 and result["process_closed"]
    assert model.read_bytes() == before_bytes
    assert all(env.conn is None for env in environments)
    with pytest.raises(FileExistsError):
        ql.train("ingolstadt1", output, episodes=1)


def test_episode_error_closes_real_sumo(tmp_path, monkeypatch):
    import libsumo

    processes, envs = [], []
    real_env = ql.SumoEnv

    def capture(*args, **kwargs):
        env = real_env(*args, **kwargs)
        envs.append(env)
        return env

    def fail(*args, **kwargs):
        processes.append(getattr(envs[-1].conn, "_process", None))
        raise ValueError("decision failure")

    monkeypatch.setattr(ql, "SumoEnv", capture)
    monkeypatch.setattr(ql, "choose_action", fail)
    with pytest.raises(ValueError, match="decision failure"):
        ql.train("ingolstadt1", tmp_path / "failed", episodes=1)
    assert all(env.conn is None for env in envs)
    assert not libsumo.isLoaded()
    assert processes[0] is None or processes[0].poll() == 0


@pytest.mark.parametrize("seconds,stage", [(2, "yellow"), (4, "all_red")])
def test_terminal_transition_is_not_encoded(tmp_path, seconds, stage):
    env = SumoEnv("ingolstadt1", tmp_path / stage)
    env.end = env.begin + seconds
    meta = ql.make_metadata(env, episodes=1, alpha=.1, gamma=.95,
                            epsilon_start=1, epsilon_min=.05, exploration_seed=7)
    table = {(-1, 0, 0): [-2, -1, 1]}
    before = copy.deepcopy(table)
    result = ql.run_episode(env, table, meta, episode=1, epsilon=0.0, rng=random.Random(7))
    assert result["simulation_seconds"] == seconds and result["process_closed"]
    with (env.output_dir / "actions.csv").open(newline="") as f:
        row, = list(csv.DictReader(f))
    assert row["next_encoded_state"] == "null" and row["done"] == "True"
    assert float(row["green"]) == 0
    assert table[(-1, 0, 0)] != before[(-1, 0, 0)]
    with (env.output_dir / "signals.csv").open(newline="") as f:
        assert list(csv.DictReader(f))[-1]["stage"] == stage


@pytest.mark.parametrize("kwargs", [{"episodes": 0}, {"episodes": 1, "alpha": 0},
                                    {"episodes": 1, "gamma": 2},
                                    {"episodes": 1, "epsilon_min": 2},
                                    {"episodes": 1, "exploration_seed": -1}])
def test_invalid_training_settings_create_no_output(tmp_path, kwargs):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        ql.train("ingolstadt1", output, **kwargs)
    assert not output.exists()


def test_phase_demand_wait_encoding_and_save_load(tmp_path):
    env = SumoEnv("ingolstadt1")
    encoding = ql.build_encoding(env, state_scheme="phase_demand_wait", overdue_seconds=120.0)
    assert encoding["scheme"] == "phase_demand_wait"
    assert encoding["overdue_seconds"] == 120.0
    lanes = encoding["incoming_lanes"]
    p2_lane = encoding["phase_lanes"]["2"][0]
    p4_lane = encoding["phase_lanes"]["4"][0]

    no_green = ql.init_no_green(env.actions)
    assert no_green == {0: 0.0, 2: 0.0, 4: 0.0}
    ql.update_no_green(no_green, 0, 30)
    assert no_green == {0: 0.0, 2: 30.0, 4: 30.0}
    ql.update_no_green(no_green, 2, 100)
    assert no_green == {0: 100.0, 2: 0.0, 4: 130.0}

    # Duoi nguong overdue_seconds -> overdue_phase = -1
    state = {"incoming": [0] * len(lanes), "phase": 0}
    state["incoming"][lanes.index(p2_lane)] = 3
    assert ql.encode_state(state, encoding, {0: 0.0, 2: 119.0, 4: 130.0})[-1] == -1

    # Vuot nguong nhung pha 4 khong co xe cho -> overdue_phase = -1
    assert ql.encode_state(state, encoding, {0: 0.0, 2: 60.0, 4: 200.0})[-1] == -1

    # Ca pha 2 va pha 4 co xe cho va vuot nguong -> chon pha 4 (no_green lon hon)
    state["incoming"][lanes.index(p4_lane)] = 1
    assert ql.encode_state(state, encoding, {0: 0.0, 2: 120.0, 4: 150.0})[-1] == 4

    # Pha hien tai (phase=0) khong duoc chon lam overdue_phase
    state_zero = {"incoming": [0] * len(lanes), "phase": 0}
    assert ql.encode_state(state_zero, encoding, {0: 500.0, 2: 0.0, 4: 0.0})[-1] == -1

    # Luu/tai round-trip va tu choi state sai
    meta = ql.make_metadata(env, episodes=1, alpha=0.1, gamma=0.95,
                            epsilon_start=1.0, epsilon_min=0.05, exploration_seed=7,
                            state_scheme="phase_demand_wait", overdue_seconds=120.0)
    table = {(2, 0, 1, 4): [-1.0, 2.0, 3.0]}
    path = tmp_path / "pdw_model.json"
    ql.save_q_table(path, table, meta)
    assert ql.load_q_table(path, env) == (table, meta)

    bad_path = tmp_path / "pdw_bad.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["rows"][0]["state"] = [2, 0, 1, 99]
    bad_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid encoded state"):
        ql.load_q_table(bad_path, env)

    bad_len_path = tmp_path / "pdw_bad_len.json"
    payload["rows"][0]["state"] = [2, 0, 1]
    bad_len_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid encoded state"):
        ql.load_q_table(bad_len_path, env)


def test_real_sumo_phase_demand_wait_train_and_eval(tmp_path, monkeypatch):
    real_env = ql.SumoEnv

    def short_env(*args, **kwargs):
        env = real_env(*args, **kwargs)
        env.end = env.begin + 47
        return env

    monkeypatch.setattr(ql, "SumoEnv", short_env)
    monkeypatch.setattr(evaluate, "SumoEnv", short_env)
    output = tmp_path / "train_pdw"
    table, metadata = ql.train(
        "ingolstadt1", output, episodes=1,
        reward_type="queue_wait", wait_weight=0.1,
        state_scheme="phase_demand_wait", overdue_seconds=120.0,
    )
    assert metadata["encoding"]["scheme"] == "phase_demand_wait"
    assert all(len(state) == 4 for state in table)
    model = output / "ingolstadt1_q_table.json"
    result = evaluate.run_evaluation("ingolstadt1", "QL", 42, tmp_path / "eval_pdw", model)
    assert result["simulation_seconds"] == 47 and result["process_closed"]

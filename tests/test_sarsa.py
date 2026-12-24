"""Kiem tra tabular SARSA (On-policy) va chay tich hop SUMO ngan."""

import pytest

import evaluate
import q_learning as ql
import sarsa
from sumo_env import SumoEnv


def test_sarsa_update_hand_calculation_and_terminal_done():
    table = {(0,): [0, 2, -3], (1,): [-4, 6, 1]}
    # SARSA dung Q(s', a'=4) = 1 (KHONG dung max=6):
    # Q(s, 2) = 2 + 0.1 * (-5 + 0.95 * 1 - 2) = 1.395
    sarsa.update_sarsa_value(table, (0,), 2, -5, (1,), 4, False, (0, 2, 4), 0.1, 0.95)
    assert table[(0,)] == pytest.approx([0, 1.395, -3])
    assert table[(1,)] == [-4, 6, 1]
    # done=True: target chi la reward, khong tao next_state.
    sarsa.update_sarsa_value(table, (0,), 4, -10, (99,), None, True, (0, 2, 4), 1.0, 1.0)
    assert table[(0,)][2] == -10
    assert (99,) not in table


def test_sarsa_validation_and_algorithm_mismatch(tmp_path):
    table = {}
    with pytest.raises(ValueError):
        sarsa.update_sarsa_value(table, (0,), 2, -1.0, (1,), None, False, (0, 2, 4), 0.1, 0.95)
    with pytest.raises(ValueError):
        sarsa.update_sarsa_value(table, (0,), 2, -1.0, (1,), 0, False, (0, 2, 4), 0.0, 0.95)
    assert table == {}

    env = SumoEnv("ingolstadt1")
    meta = sarsa.make_metadata(env, episodes=1, alpha=0.1, gamma=0.95,
                               epsilon_start=1.0, epsilon_min=0.05, exploration_seed=7)
    assert meta["algorithm"] == "SARSA"
    path = tmp_path / "sarsa_model.json"
    ql.save_q_table(path, {(-1, 0, 0): [0.0, -1.0, -2.0]}, meta)
    with pytest.raises(ValueError, match="algorithm"):
        ql.load_q_table(path, env, expected_algorithm="Q-Learning")
    loaded, loaded_meta = ql.load_q_table(path, env, expected_algorithm="SARSA")
    assert loaded_meta["algorithm"] == "SARSA" and (-1, 0, 0) in loaded


def test_real_sarsa_train_save_load_and_eval(tmp_path, monkeypatch):
    real_env = sarsa.SumoEnv
    environments = []

    def short_env(*args, **kwargs):
        env = real_env(*args, **kwargs)
        env.end = env.begin + 47
        environments.append(env)
        return env

    monkeypatch.setattr(sarsa, "SumoEnv", short_env)
    monkeypatch.setattr(evaluate, "SumoEnv", short_env)
    output = tmp_path / "train_sarsa"
    table, metadata = sarsa.train("ingolstadt1", output, episodes=2)
    assert metadata["algorithm"] == "SARSA"
    assert metadata["training"]["episodes_trained"] == 2
    assert table and any(value != 0 for row in table.values() for value in row)
    model = output / "ingolstadt1_q_table.json"
    before_bytes = model.read_bytes()

    result = evaluate.run_evaluation("ingolstadt1", "SARSA", 42, tmp_path / "eval_sarsa", model)
    assert result["algorithm"] == "SARSA"
    assert result["simulation_seconds"] == 47 and result["process_closed"]
    assert model.read_bytes() == before_bytes
    assert all(env.conn is None for env in environments)

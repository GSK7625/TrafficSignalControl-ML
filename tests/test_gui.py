import json
from pathlib import Path
import sys
import tkinter as tk

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import gui


def test_build_evaluate_command_ft_and_mp():
    cmd = gui.build_evaluate_command("python", map_name="cologne1", algorithm="FT", seed="42")
    assert "--algorithm" in cmd and "FT" in cmd
    assert "--map" in cmd and "cologne1" in cmd
    assert "--seed" in cmd and "42" in cmd
    assert "--model" not in cmd
    assert "--gui" not in cmd

    cmd_gui = gui.build_evaluate_command(
        "python", map_name="ingolstadt1", algorithm="MP", seed=7, name="MP_test", gui=True
    )
    assert "--name" in cmd_gui and "MP_test" in cmd_gui
    assert "--gui" in cmd_gui


def test_build_evaluate_command_validation():
    with pytest.raises(ValueError):
        gui.build_evaluate_command("python", map_name="cologne1", algorithm="QL", seed=42, model="")
    with pytest.raises(ValueError):
        gui.build_evaluate_command("python", map_name="cologne1", algorithm="SARSA", seed=42, model="experiments/m.json")
    with pytest.raises(ValueError):
        gui.build_evaluate_command("python", map_name="cologne1", algorithm="FT", seed=42, name="bad name!")
    with pytest.raises(ValueError):
        gui.build_evaluate_command("python", map_name="cologne1", algorithm="FT", seed="-1")
    with pytest.raises(ValueError):
        gui.build_evaluate_command("python", map_name="cologne1", algorithm="FT", seed=str(2**31))

    cmd = gui.build_evaluate_command(
        "python", map_name="ingolstadt1", algorithm="QL", seed=42, model="experiments/m.json"
    )
    assert "--model" in cmd and "experiments/m.json" in cmd


def test_build_train_command_ql():
    base = dict(
        map_name="ingolstadt1",
        output_dir="experiments/run1",
        episodes="100",
        decay_episodes="80",
        reward="queue_wait",
        wait_weight="0.1",
        state="phase_demand",
        overdue_seconds="120.0",
        alpha="0.1",
        alpha_min="0.02",
        gamma="0.95",
        epsilon_start="1.0",
        epsilon_min="0.05",
        seed="23423",
        exploration_seed="7",
    )
    ql_cmd = gui.build_train_command("python", algorithm="Q-Learning", **base)
    assert ql_cmd[1].endswith("q_learning.py")
    assert "--alpha-min" in ql_cmd and "0.02" in ql_cmd

    base_no_decay = {**base, "alpha_min": ""}
    ql_cmd_fixed = gui.build_train_command("python", algorithm="Q-Learning", **base_no_decay)
    assert ql_cmd_fixed[1].endswith("q_learning.py")
    assert "--alpha-min" not in ql_cmd_fixed


def test_build_train_command_validation():
    kwargs = dict(
        algorithm="Q-Learning",
        map_name="cologne1",
        output_dir="experiments/run1",
        episodes="0",
        decay_episodes="80",
        reward="queue_wait",
        wait_weight="0.1",
        state="phase_demand",
        overdue_seconds="120",
        alpha="0.1",
        gamma="0.95",
        epsilon_start="1.0",
        epsilon_min="0.05",
        seed="23423",
        exploration_seed="7",
    )
    with pytest.raises(ValueError):
        gui.build_train_command("python", **kwargs)
    kwargs["episodes"] = "10"
    kwargs["output_dir"] = "   "
    with pytest.raises(ValueError):
        gui.build_train_command("python", **kwargs)
    kwargs["output_dir"] = "experiments/run1"
    kwargs["seed"] = "-1"
    with pytest.raises(ValueError):
        gui.build_train_command("python", **kwargs)


def test_build_compare_command():
    cmd = gui.build_compare_command(
        "python",
        map_name="cologne1",
        output_path="results/cologne1_compare_gui.png",
        seed="42",
        names=["FT", "MP"],
    )
    assert "compare" in cmd
    assert "--map" in cmd and "cologne1" in cmd
    assert "--seed" in cmd and "42" in cmd
    assert "--names" in cmd and "FT" in cmd and "MP" in cmd
    assert "--output" in cmd and "results/cologne1_compare_gui.png" in cmd


def test_parse_training_progress():
    payload = {
        "episode": 5,
        "total_reward": -123.5,
        "queue_seconds": 18000.0,
        "simulation_seconds": 3600.0,
        "epsilon": 0.95,
    }
    parsed = gui.parse_training_progress(json.dumps(payload))
    assert parsed == {
        "episode": 5,
        "total_reward": -123.5,
        "avg_queue": 5.0,
        "epsilon": 0.95,
    }
    assert gui.parse_training_progress("not json") is None
    assert gui.parse_training_progress('{"episode": 1}') is None


def test_app_smoke_init():
    root = tk.Tk()
    root.withdraw()
    try:
        app = gui.TrafficControlApp(root)
        root.update_idletasks()
        if app._poll_job is not None:
            root.after_cancel(app._poll_job)
    finally:
        root.destroy()

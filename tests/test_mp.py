"""Kiem tra pressure theo lane tinh tay va tren mang SUMO that."""

from types import SimpleNamespace

import pytest

import mp
from sumo_env import SumoEnv
from test_sumo_env import clock_env


def small_env():
    # Thu tu lane/action khong sap xep de bat loi vo tinh sort ID state/action.
    return SimpleNamespace(
        incoming_lanes=("in_b", "in_a"), outgoing_lanes=("out_y", "out_x"),
        links=((0, "in_b", "out_y", "v0"), (1, "in_b", "out_x", "v1"),
               (2, "in_b", "out_y", "v2"), (3, "in_a", "out_y", "v3")),
        actions=(4, 2, 0), green_states={4: "GrrG", 2: "rGrr", 0: "GGGG"},
    )


def test_hand_pressure_uses_both_queues_and_state_lane_order():
    env = small_env()
    state = {"incoming": (12, 5), "outgoing": (2, 8), "phase": 4}
    # a4=(12-2)/2+(5-2)=8; a2=(12-8)/2=2; a0=8+2=10 (tinh tay).
    assert mp.calculate_pressures(env, state) == {4: 8, 2: 2, 0: 10}
    assert mp.choose_action(env, state) == (0, {4: 8, 2: 2, 0: 10})


def test_shared_lane_weights_and_duplicate_link_do_not_multiply_queue():
    env = small_env()
    weights = mp.movement_weights(env)
    assert weights == {("in_b", "out_y"): 0.5,
                       ("in_b", "out_x"): 0.5, ("in_a", "out_y"): 1}
    state = {"incoming": (12, 0), "outgoing": (0, 0), "phase": 4}
    assert mp.calculate_pressures(env, state) == {4: 6, 2: 6, 0: 12}
    # Den G cua link trung lap van phuc vu dung cap do khi link con lai dang do.
    env.green_states[4] = "rrGG"
    assert mp.calculate_pressures(env, state)[4] == 6


@pytest.mark.parametrize("incoming,outgoing,expected", [
    ((10, 10), (0, 0), (0, {4: 15, 2: 5, 0: 20})),
    ((0, 0), (10, 20), (2, {4: -15, 2: -10, 0: -25})),
    ((0, 0), (0, 0), (4, {4: 0, 2: 0, 0: 0})),
    ((12, 0), (0, 12), (4, {4: 6, 2: 0, 0: 6})),
])
def test_maximum_negative_zero_and_tie(incoming, outgoing, expected):
    env = small_env()
    action, pressures = mp.choose_action(env, {"incoming": incoming, "outgoing": outgoing})
    assert (action, pressures) == expected
    assert action in env.actions


@pytest.mark.parametrize("side", ["incoming", "outgoing"])
def test_reject_wrong_state_length(side):
    state = {"incoming": (1, 2), "outgoing": (3, 4)}
    state[side] = (1,)
    with pytest.raises(ValueError, match="lane order"):
        mp.calculate_pressures(small_env(), state)


@pytest.mark.parametrize("name", ["cologne1", "ingolstadt1"])
def test_real_mapping_weights_and_hand_checked_pressures(name):
    env = SumoEnv(name)
    weights = mp.movement_weights(env)
    for lane in env.incoming_lanes:
        assert sum(w for (i, _), w in weights.items() if i == lane) == pytest.approx(1)
    if name == "cologne1":
        state = {"incoming": tuple(12 if i == "-32038056#3_1" else 0
                                   for i in env.incoming_lanes), "outgoing": (0,) * 8}
        p = mp.calculate_pressures(env, state)
        assert (p[1], p[2], p[3]) == pytest.approx((12, 4, 8))
    else:
        state = {"incoming": tuple(12 if i == "201963537#1_3" else 0
                                   for i in env.incoming_lanes), "outgoing": (0,) * 6}
        assert mp.calculate_pressures(env, state) == {0: 0, 2: 12, 4: 0}


def test_fractional_weights_do_not_break_an_exact_pressure_tie():
    env = SumoEnv("cologne1")
    state = {"incoming": (5, 5, 1, 9, 0, 0, 0, 9), "outgoing": (0,) * 8}
    action, pressures = mp.choose_action(env, state)
    # a1=5/2+5/2+5/3+5/3+5/3=10; a4=1+9=10 (hai pha hoa nhau).
    assert pressures[1] == pressures[4] == 10
    assert action == 1


@pytest.mark.parametrize("reward", [-10000, 10000])
def test_loop_ignores_reward_and_repeated_green_has_no_fake_yellow(reward):
    env = clock_env()
    env.end = env.begin + 65
    real_step = env.step

    def step(action):
        state, _, done, info = real_step(action)
        return state, reward, done, info

    env.step = step
    results = list(mp.max_pressure(env))
    assert [r["action"] for r in results] == [0, 0, 0]
    assert [r["durations"] for r in results] == [
        {"green": 30, "yellow": 0, "all_red": 0},
        {"green": 30, "yellow": 0, "all_red": 0},
        {"green": 5, "yellow": 0, "all_red": 0}]
    assert [r["done"] for r in results] == [False, False, True]
    assert all(r["reward"] == reward for r in results)
    assert env.conn.time == env.end


@pytest.mark.parametrize("seconds,green,last_stage", [(2, 0, "yellow"),
                                                     (9, 0, "all_red"), (47, 7, "green")])
def test_loop_horizon_can_cut_any_stage(seconds, green, last_stage):
    env = clock_env((12,))
    env.end = env.begin + seconds
    results = list(mp.max_pressure(env))
    assert all(r["action"] == 1 for r in results)
    assert results[-1]["durations"]["green"] == green
    assert results[-1]["samples"][-1]["stage"] == last_stage
    assert results[-1]["done"] and env.conn.time == env.end

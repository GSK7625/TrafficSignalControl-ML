"""Kiem tra lich pha FT."""

import pytest

import ft
from test_sumo_env import clock_env


@pytest.mark.parametrize("queues", [(0,), (100, 0, 40, 2)])
def test_fixed_time_cycles_without_using_queue_or_reward(queues):
    env = clock_env(queues)
    env.end = env.begin + 302
    results = list(ft.fixed_time(env))
    assert [info["action"] for info in results] == [0, 1, 2, 3, 4, 5, 6, 7, 0]
    assert [info["durations"]["green"] for info in results] == [30] * 9
    assert results[0]["durations"] == {"yellow": 0, "all_red": 0, "green": 30}
    assert all(info["durations"] == {"yellow": 3, "all_red": 1, "green": 30}
               for info in results[1:])
    assert env.conn.time == env.end


@pytest.mark.parametrize("seconds,green,last_stage", [
    (32, 0, "yellow"), (34, 0, "all_red"), (41, 7, "green"),
])
def test_fixed_time_allows_only_the_terminal_interval_to_be_short(seconds, green, last_stage):
    env = clock_env()
    env.end = env.begin + seconds
    results = list(ft.fixed_time(env))
    assert [info["action"] for info in results] == [0, 1]
    assert results[-1]["durations"]["green"] == green
    assert results[-1]["samples"][-1]["stage"] == last_stage
    assert env.conn.time == env.end

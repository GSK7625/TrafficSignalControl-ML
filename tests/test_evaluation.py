"""Kiem tra so hoc nho va chay thu SUMO ngan voi evaluate chi doc."""

import csv
import hashlib
import json
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from evaluation_metrics import trip_metrics, signal_metrics, requested_trips
from sumo_env import SumoEnv


@pytest.mark.parametrize('removed', [False, True])
def test_raw_xml_csv_repeated_teleport_and_final_step_arrival(tmp_path, removed):
    """Hai su kien teleport cho cung mot ID; xe chua xong/dang cho van nam trong demand."""
    from evaluation_metrics import read_metrics
    rows = [trip('a', 0, 3, 99, 99, vaporized='teleport' if removed else ''),
            trip('b', 1, 4, 2, 3),
            trip('c', 2, -1, 100, 100), trip('d', -1, -1)]
    root = ET.Element('tripinfos')
    for row in rows:
        ET.SubElement(root, 'tripinfo', row)
    ET.ElementTree(root).write(tmp_path / 'tripinfo.xml')
    (tmp_path / 'statistics.xml').write_text(
        '<statistics><vehicles loaded="4" inserted="3" running="1" waiting="1"/>'
        '<safety collisions="0" emergencyBraking="0" emergencyStops="0"/>'
        '<teleports total="2"/></statistics>')
    (tmp_path / 'collisions.xml').write_text('<collisions/>')
    (tmp_path / 'warnings.log').write_text('')
    with (tmp_path / 'signals.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=(
            'start', 'end', 'signal', 'queue', 'teleports', 'collisions'))
        writer.writeheader()
        for i, queue in enumerate((2, 3, 4, 5)):
            writer.writerow(dict(start=i, end=i+1, signal='G', queue=queue,
                                 teleports=json.dumps(['a'] if i in (1, 2) else []), collisions='[]'))
    result = read_metrics(tmp_path, {'a', 'b', 'c', 'd'}, 0, 4)
    assert result['teleports'] == 2 and result['teleported'] == 1
    assert result['teleport_ids'] == ['a']
    assert result['requested'] == 4 and result['inserted'] == 3
    assert result['arrived'] == 2 - removed and result['valid_completed'] == 1
    assert result['unfinished'] == 1 + removed and result['undeparted'] == 1
    assert result['sumo_running'] == 1
    assert result['average_travel_time'] == 3
    assert result['average_waiting_time'] == 2 and result['average_time_loss'] == 3
    assert result['queue_seconds'] == 14 and result['average_queue_length'] == 3.5
    assert result['completion_rate'] == .25 and result['throughput'] == 900
    assert result['removed_without_arrival'] == int(removed)


def trip(vehicle, depart, arrival, waiting=0, loss=0, **extra):
    return dict(id=vehicle, depart=str(depart), arrival=str(arrival),
                waitingTime=str(waiting), timeLoss=str(loss), **extra)


def test_trip_metrics_use_same_valid_cohort_and_unique_teleport_ids():
    rows = [trip('a', 10, 30, 4, 7, departDelay='100'),
            trip('b', 15, 45, 8, 11), trip('tele', 0, 50, 99, 100),
            trip('running', 20, -1, 50, 60), trip('pending', -1, -1)]
    result = trip_metrics(rows, ['tele', 'tele', 'running'], 5, 0, 100)
    assert result['average_waiting_time'] == 6
    assert result['average_travel_time'] == 25
    assert result['average_time_loss'] == 9
    assert result['valid_completed'] == result['completed_metric_count'] == 2
    assert result['arrived'] == 3 and result['arrived_teleported'] == 1
    assert result['teleported'] == 2 and result['unfinished'] == 1
    assert result['undeparted'] == 1 and result['inserted'] == 4
    assert result['completion_rate'] == .4 and result['insertion_rate'] == .8
    assert result['throughput'] == 72 and result['throughput_all_arrivals'] == 108


def test_unfinished_is_not_zero_duration_and_no_valid_trips_is_missing():
    result = trip_metrics([trip('p', -1, -1), trip('u', 0, -1)], [], 2, 0, 100)
    assert result['average_travel_time'] is None
    assert result['average_waiting_time'] is None
    assert result['average_time_loss'] is None
    assert result['throughput'] == result['completion_rate'] == 0
    with pytest.raises(ValueError, match='Duplicate'):
        trip_metrics([trip('a', 0, 1)] * 2, [], 2, 0, 100)


def test_signal_metrics_full_horizon_queue_and_movement_gaps():
    signals = [dict(start=i, end=i+1, queue=q, signal=s)
               for i, q, s in [(0, 2, 'Gr'), (1, 4, 'rr'), (2, 6, 'Gr'), (3, 0, 'rr')]]
    result = signal_metrics(signals, 0, 4)
    assert result['average_queue_length'] == 3
    assert result['green_seconds_per_movement'] == [2, 0]
    assert result['longest_no_green_per_movement'] == [1, 4]
    assert result['unserved_movements'] == [1]
    with pytest.raises(ValueError, match='coverage'):
        signal_metrics(signals[:-1], 0, 4)


@pytest.mark.parametrize('name,total', [('cologne1', 2015), ('ingolstadt1', 1716)])
def test_original_demand_counts(name, total):
    assert len(requested_trips(SumoEnv(name))) == total


def test_request_horizon_excludes_end_and_rejects_unsupported_flow(tmp_path):
    config = tmp_path / 'test.sumocfg'
    config.write_text('<configuration><input><route-files value="r.xml"/></input></configuration>')
    route = tmp_path / 'r.xml'
    env = SimpleNamespace(config=config, begin=10, end=20)
    route.write_text('<routes><trip id="before" depart="9"/><trip id="yes" depart="10"/>'
                     '<trip id="end" depart="20"/></routes>')
    assert requested_trips(env) == {'yes'}
    route.write_text('<routes><flow id="f" begin="10" end="20" number="3"/></routes>')
    with pytest.raises(ValueError, match='flow'):
        requested_trips(env)


@pytest.mark.parametrize('algorithm', ['FT', 'MP', 'QL'])
def test_common_runner_short_real_sumo(tmp_path, algorithm):
    from evaluate import run_evaluation
    import q_learning as ql

    model = None
    before = None
    if algorithm == 'QL':
        model = tmp_path / 'model.json'
        meta = ql.make_metadata(SumoEnv('ingolstadt1'), episodes=1, alpha=0.1, gamma=0.95,
                                epsilon_start=1.0, epsilon_min=0.05, exploration_seed=7)
        ql.save_q_table(model, {(0, 0, 0, 0, 0, 0, 0): [-1.0, 0.0, -2.0]}, meta)
        before = model.read_bytes()
    result = run_evaluation('ingolstadt1', algorithm, 42, tmp_path / algorithm,
                            model, horizon=47)
    assert result['simulation_seconds'] == 47
    assert result['process_closed']
    assert result['average_queue_length'] == result['queue_seconds'] / 47
    assert result['requested'] == result['inserted'] + result['undeparted']
    assert result['inserted'] == result['arrived'] + result['unfinished']
    meta = json.loads((tmp_path / algorithm / 'metadata.json').read_text())
    assert meta['seed'] == 42 and meta['environment']['end'] - meta['begin'] == 47
    assert meta['epsilon'] == (0 if algorithm == 'QL' else None)
    if algorithm == 'QL':
        assert model.read_bytes() == before
        assert result['model_sha256_before'] == result['model_sha256_after'] == hashlib.sha256(before).hexdigest()
    with pytest.raises(FileExistsError):
        run_evaluation('ingolstadt1', algorithm, 42, tmp_path / algorithm,
                       model, horizon=47)


def test_greedy_steps_with_guard_overrides_overdue_edge():
    import evaluate
    import q_learning as ql

    env = SumoEnv('cologne1')
    enc = ql.build_encoding(env)
    lane = enc['incoming_groups'][0]['lanes'][0]
    in_state = [1 if l == lane else 0 for l in env.incoming_lanes]
    out_state = [0] * len(env.outgoing_lanes)
    # Pha 0 khong phuc vu group 0; cho Q cua pha 0 cao nhat de kiem tra Guard co doi sang pha phuc vu group 0.
    non_serving = next(a for a in env.actions if all(env.green_states[a][i] != 'G' for i, l, _, _ in env.links if l in enc['incoming_groups'][0]['lanes']))
    serving = [a for a in env.actions if any(env.green_states[a][i] == 'G' for i, l, _, _ in env.links if l in enc['incoming_groups'][0]['lanes'])]
    now = [0]
    state = {'incoming': tuple(in_state), 'outgoing': tuple(out_state), 'phase': non_serving}
    fake_env = SimpleNamespace(
        actions=env.actions, green_states=env.green_states, links=env.links,
        conn=SimpleNamespace(simulation=SimpleNamespace(getTime=lambda: now[0])),
        get_state=lambda: state,
        step=lambda a: (now.__setitem__(0, now[0] + 300) or (state, -1.0, now[0] >= 600, {
            'start': now[0] - 300, 'end': now[0], 'elapsed': 300, 'previous_phase': non_serving,
            'action': a, 'durations': {'yellow': 0, 'all_red': 0, 'green': 300},
            'queue_seconds': 300, 'mean_queue': 1.0,
            'samples': [{'signal': env.green_states[a]}],
        })),
    )
    table = {ql.encode_state(state, enc): [10.0 if a == non_serving else float(a) for a in env.actions]}
    steps = list(evaluate.greedy_steps(fake_env, table, enc, guard_seconds=300))
    assert steps[0]['action'] == non_serving and steps[0]['guard_edge'] is None
    assert steps[1]['action'] in serving and steps[1]['guard_edge'] == enc['incoming_groups'][0]['edge']


def test_tripinfo_output_matches_short_85_second_control(tmp_path):
    from ft import fixed_time
    recorded = []
    for enabled in (False, True):
        env = SumoEnv('ingolstadt1', tmp_path / str(enabled), seed=42, tripinfo=enabled)
        env.end = env.begin + 85
        try:
            env.reset()
            recorded.append([sample for info in fixed_time(env) for sample in info['samples']])
        finally:
            env.close()
    assert recorded[0] == recorded[1]

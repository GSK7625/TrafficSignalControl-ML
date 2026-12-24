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
        ql.save_q_table(model, {(-1, 0, 0): [-1.0, 0.0, -2.0]}, meta)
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


def _summary_result(map_name, name, algorithm, seed, *, wait=12.5, queue=3.0):
    return {
        'map': map_name, 'name': name, 'algorithm': algorithm, 'seed': seed,
        'simulation_seconds': 3600.0, 'requested': 100, 'valid_completed': 90 if wait is not None else 0,
        'completion_rate': 0.9 if wait is not None else 0.0,
        'throughput': 90.0 if wait is not None else 0.0,
        'average_waiting_time': wait,
        'average_travel_time': None if wait is None else wait + 20.0,
        'average_time_loss': None if wait is None else wait + 5.0,
        'average_queue_length': queue, 'teleports': 0, 'collisions': 0,
        'unfinished': 10, 'undeparted': 0,
    }


def test_summary_upsert_overwrites_same_key_and_filters(tmp_path):
    from evaluation_metrics import read_summary, upsert_summary

    summary = tmp_path / 'summary.csv'
    r1 = _summary_result('cologne1', 'FT', 'FT', 42, wait=15.0, queue=4.0)
    r1_new = _summary_result('cologne1', 'FT', 'FT', 42, wait=10.0, queue=2.5)
    r2 = _summary_result('cologne1', 'QL-v2', 'QL', 42, wait=None, queue=8.0)
    r3 = _summary_result('cologne1', 'FT', 'FT', 7, wait=11.0, queue=3.0)
    r4 = _summary_result('ingolstadt1', 'FT', 'FT', 42, wait=9.0, queue=2.0)

    upsert_summary(summary, r1, tmp_path / 'r1' / 'result.json', root=tmp_path)
    upsert_summary(summary, r2, tmp_path / 'r2' / 'result.json', root=tmp_path)
    upsert_summary(summary, r3, tmp_path / 'r3' / 'result.json', root=tmp_path)
    upsert_summary(summary, r4, tmp_path / 'r4' / 'result.json', root=tmp_path)
    upsert_summary(summary, r1_new, tmp_path / 'r1' / 'result.json', root=tmp_path)

    all_rows = read_summary(summary)
    assert len(all_rows) == 4
    c1_42 = read_summary(summary, map_name='cologne1', seed=42)
    assert [row['name'] for row in c1_42] == ['FT', 'QL-v2']
    assert c1_42[0]['average_waiting_time'] == 10.0
    assert c1_42[0]['result_path'] == 'r1/result.json'
    assert c1_42[1]['average_waiting_time'] is None
    assert [row['name'] for row in read_summary(summary, map_name='cologne1', names=['QL-v2'])] == ['QL-v2']


def test_run_evaluation_overwrite_and_summary_update(tmp_path):
    from evaluate import run_evaluation
    from evaluation_metrics import read_summary

    summary = tmp_path / 'summary.csv'
    out_ft = tmp_path / 'ingolstadt1' / 'FT-base_seed42'
    first = run_evaluation('ingolstadt1', 'FT', 42, out_ft,
                           name='FT-base', overwrite=True, summary_csv=summary, horizon=47)
    assert first['name'] == 'FT-base'
    assert json.loads((out_ft / 'result.json').read_text())['name'] == 'FT-base'
    assert len(read_summary(summary)) == 1

    # Chay lai cung (map, name, seed) voi overwrite=True: khong loi va khong tao dong trung.
    second = run_evaluation('ingolstadt1', 'FT', 42, out_ft,
                            name='FT-base', overwrite=True, summary_csv=summary, horizon=47)
    assert second['queue_seconds'] == first['queue_seconds']
    assert len(read_summary(summary)) == 1

    out_mp = tmp_path / 'ingolstadt1' / 'MP-base_seed42'
    run_evaluation('ingolstadt1', 'MP', 42, out_mp,
                   name='MP-base', overwrite=True, summary_csv=summary, horizon=47)
    rows = read_summary(summary, map_name='ingolstadt1', seed=42)
    assert [row['name'] for row in rows] == ['FT-base', 'MP-base']

    with pytest.raises(ValueError, match='name'):
        run_evaluation('ingolstadt1', 'FT', 42, tmp_path / 'bad', name='../bad', horizon=47)


def test_plot_comparison_reads_summary_and_rejects_mixed_maps(tmp_path):
    import sys
    from evaluation_metrics import upsert_summary
    from sumo_env import ROOT

    tools_dir = str(ROOT / 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import plot_comparison as pc

    summary = tmp_path / 'summary.csv'
    upsert_summary(summary, _summary_result('cologne1', 'FT', 'FT', 42, wait=14.0), tmp_path / 'a.json')
    upsert_summary(summary, _summary_result('cologne1', 'QL-v2', 'QL', 42, wait=None), tmp_path / 'b.json')
    upsert_summary(summary, _summary_result('ingolstadt1', 'FT', 'FT', 42, wait=8.0), tmp_path / 'c.json')

    with pytest.raises(ValueError, match='multiple maps'):
        pc.load_comparison_items(summary_path=summary)

    items = pc.load_comparison_items(summary_path=summary, map_name='cologne1', seed=42)
    assert [item['name'] for item in items] == ['FT', 'QL-v2']
    table = pc.format_comparison_table(items)
    assert 'FT' in table and 'QL-v2' in table and ' - ' in table

    chart = tmp_path / 'compare.png'
    pc.plot_results(items, chart)
    assert chart.exists() and chart.read_bytes().startswith(b'\x89PNG')
    charts = pc.plot_results(items, chart, separate=True)
    assert len(charts) == 6
    assert all(p.exists() and p.read_bytes().startswith(b'\x89PNG') for p in charts)


def test_plot_learning_generates_eight_pngs(tmp_path):
    import sys
    from sumo_env import ROOT

    tools_dir = str(ROOT / 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import plot_learning as pl

    train_dir = tmp_path / 'train'
    eval_dir = tmp_path / 'eval'
    out_dir = tmp_path / 'plots'
    (train_dir / 'episode_001').mkdir(parents=True)
    (train_dir / 'episode_002').mkdir(parents=True)
    eval_dir.mkdir(parents=True)

    with (train_dir / 'training.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['episode', 'epsilon', 'queue_seconds', 'simulation_seconds'])
        w.writerow([1, 1.0, 3600, 3600])
        w.writerow([2, 0.5, 1800, 3600])

    q1 = {'rows': [{'state': [0, 0, 1], 'values': [-10.0, -2.0, -5.0]}]}
    q2 = {'metadata': {'training': {'gamma': 0.95}},
          'rows': [{'state': [0, 0, 1], 'values': [-4.0, -1.0, -6.0]},
                   {'state': [2, 0, 2], 'values': [-3.0, -8.0, -2.0]}]}
    (train_dir / 'episode_001' / 'q_table.json').write_text(json.dumps(q1), encoding='utf-8')
    (train_dir / 'episode_002' / 'q_table.json').write_text(json.dumps(q2), encoding='utf-8')
    (train_dir / 'ingolstadt1_q_table.json').write_text(json.dumps(q2), encoding='utf-8')

    for ep, rew, nxt in (('episode_001', -12.0, -2.0), ('episode_002', -5.0, -1.0)):
        with (train_dir / ep / 'actions.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['action', 'q_before', 'next_max', 'reward', 'done'])
            w.writerow([0, '[-10.0, -2.0, -5.0]', nxt, rew, 'False'])
            w.writerow([2, '[-4.0, -1.0, -6.0]', '', rew, 'True'])

    (eval_dir / 'metadata.json').write_text(json.dumps({
        'map': 'ingolstadt1', 'actions': [0, 2, 4], 'begin': 0.0, 'end': 94.0
    }), encoding='utf-8')
    with (eval_dir / 'actions.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['decision', 'start', 'end', 'action', 'encoded_state'])
        w.writerow([0, 0, 30, 0, '[0, 0, 1]'])
        w.writerow([1, 30, 64, 2, '[2, 0, 2]'])
        w.writerow([2, 64, 94, 0, '[9, 9, 9]'])  # unseen state fallback check

    paths = pl.generate_all_plots(train_dir, eval_dir, out_dir, top_k=5)
    assert len(paths) == 8
    assert all(p.exists() and p.read_bytes().startswith(b'\x89PNG') and p.stat().st_size > 1000
               for p in paths)

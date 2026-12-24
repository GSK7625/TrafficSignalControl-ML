"""Danh gia cong bang FT/MP/QL dong bang. Khong train hay xuat model."""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ft import fixed_time
from mp import max_pressure
import q_learning as ql
from sumo_env import ROOT, SumoEnv
from evaluation_metrics import (
    SIGNAL_FIELDS, read_metrics, requested_trips, upsert_summary, write_signal_sample,
)


MAPS = ('cologne1', 'ingolstadt1')
ALGORITHMS = ('FT', 'MP', 'QL', 'SARSA')
DEFAULT_RESULTS_DIR = ROOT / 'results'
DEFAULT_SUMMARY_PATH = DEFAULT_RESULTS_DIR / 'summary.csv'
_RUN_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')


def validate_run_name(name):
    if not isinstance(name, str) or not _RUN_NAME_RE.fullmatch(name):
        raise ValueError('name must start with alphanumeric and contain only [A-Za-z0-9._-]')
    return name


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def greedy_steps(env, table, encoding):
    """QL tham lam dong bang, khong cap nhat bang Q."""
    state = env.get_state()
    no_green = ql.init_no_green(env.actions)
    done = False
    while not done:
        encoded = ql.encode_state(state, encoding, no_green)
        action = ql.choose_action(table, encoded, env.actions, epsilon=0)
        values = ql.get_q_values(table, encoded, env.actions, create=False)
        next_state, reward, done, info = env.step(action)
        ql.update_no_green(no_green, action, info['elapsed'])
        yield {**info, 'state': state, 'encoded_state': encoded,
               'unseen': encoded not in table, 'q_values': values, 'reward': reward}
        state = next_state


def run_evaluation(map_name, algorithm, seed, output=None, model=None, *,
                   name=None, overwrite=False, summary_csv=None, horizon=None, gui=False):
    """Chay mot luot voi ghi nhan dung chung. horizon chi dung cho kiem thu tich hop ngan."""
    if algorithm not in ALGORITHMS:
        raise ValueError('algorithm must be FT, MP, QL or SARSA')
    if (algorithm in ('QL', 'SARSA')) != (model is not None):
        raise ValueError('Supply model exactly when running QL or SARSA')
    name = validate_run_name(algorithm if name is None else name)
    output = (DEFAULT_RESULTS_DIR / map_name / f'{name}_seed{seed}'
              if output is None else Path(output)).resolve()
    env = SumoEnv(map_name, output, seed, tripinfo=True, gui=gui)
    table = metadata = before_table = None
    model_before = None
    if model is not None:
        model = Path(model).resolve()
        model_before = sha256(model)
        table, metadata = ql.load_q_table(
            model, env, expected_algorithm='SARSA' if algorithm == 'SARSA' else 'Q-Learning'
        )
        before_table = copy.deepcopy(table)
    if horizon is not None:
        if type(horizon) is not int or not 0 < horizon <= env.end - env.begin:
            raise ValueError('Invalid test horizon')
        env.end = env.begin + horizon
    requests = requested_trips(env)
    sources_before = ql.source_hashes(env)
    if overwrite and output.exists():
        if output in (ROOT.resolve(), DEFAULT_RESULTS_DIR.resolve(), output.parent):
            raise ValueError(f'Refusing to overwrite protected directory: {output}')
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    code_hashes = {p.name: sha256(p) for p in sorted((ROOT / 'src').glob('*.py'))}
    totals = dict(green=0, yellow=0, all_red=0)
    unseen = 0
    try:
        env.reset()
        version = env.conn.getVersion()
        run_metadata = dict(
            map=map_name, name=name, algorithm=algorithm, seed=seed, begin=env.begin, end=env.end,
            step_length=env.conn.simulation.getDeltaT(), sumo_version=version,
            environment=ql.environment_config(env), actions=env.actions,
            tls_id=env.tls_id, incoming_lanes=env.incoming_lanes,
            outgoing_lanes=env.outgoing_lanes, controlled_links=env.links,
            source_hashes=sources_before, code_hashes=code_hashes,
            git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            git_status=subprocess.check_output(['git', 'status', '--short', '--untracked-files=no'], cwd=ROOT, text=True),
            collision_check_junctions=True, collision_action='teleport',
            time_to_teleport='-1 (disabled)',
            epsilon=0 if algorithm in ('QL', 'SARSA') else None,
            model=str(model) if model else None, model_sha256_before=model_before,
            model_training=metadata['training'] if metadata else None,
            encoding=metadata['encoding'] if metadata else None,
            requested=len(requests),
        )
        (output / 'metadata.json').write_text(json.dumps(run_metadata, indent=2), encoding='utf-8')
        if algorithm == 'FT':
            steps = fixed_time(env)
        elif algorithm == 'MP':
            steps = max_pressure(env)
        else:
            steps = greedy_steps(env, table, metadata['encoding'])
        with (output / 'signals.csv').open('x', newline='', encoding='utf-8') as sf, \
                (output / 'actions.csv').open('x', newline='', encoding='utf-8') as af:
            signals = csv.DictWriter(sf, fieldnames=SIGNAL_FIELDS)
            actions = csv.DictWriter(af, fieldnames=(
                'decision', 'start', 'end', 'previous_phase', 'action', 'elapsed',
                'green', 'yellow', 'all_red', 'queue_seconds',
                'state', 'pressures', 'encoded_state', 'q_values', 'unseen', 'reward'))
            signals.writeheader()
            actions.writeheader()
            for decision, info in enumerate(steps):
                assert info['action'] in env.actions
                if info['end'] < env.end:
                    assert info['durations']['green'] == 30
                if algorithm == 'FT':
                    assert info['action'] == env.actions[decision % len(env.actions)]
                for stage, seconds in info['durations'].items():
                    totals[stage] += seconds
                unseen += info.get('unseen', False)
                for sample in info['samples']:
                    write_signal_sample(signals, decision, info['action'], sample)
                actions.writerow(dict(
                    decision=decision,
                    **{k: info[k] for k in ('start', 'end', 'previous_phase', 'action', 'elapsed', 'queue_seconds')},
                    **info['durations'],
                    **{k: json.dumps(info.get(k)) for k in
                       ('state', 'pressures', 'encoded_state', 'q_values', 'unseen', 'reward')}))
        assert env.conn.simulation.getTime() == env.end
        assert sum(totals.values()) == env.end - env.begin
        process = getattr(env.conn, '_process', None)
    finally:
        env.close()
    assert process is None or process.poll() == 0
    assert ql.source_hashes(env) == sources_before
    model_after = sha256(model) if model else None
    if model:
        assert model_before == model_after and table == before_table
    result = dict(map=map_name, name=name, algorithm=algorithm, seed=seed,
                  simulation_seconds=env.end - env.begin, begin=env.begin, end=env.end,
                  process_closed=True, total_seconds=totals, control_calls=decision+1,
                  unseen_decisions=unseen, model_sha256_before=model_before,
                  model_sha256_after=model_after,
                  **read_metrics(output, requests, env.begin, env.end))
    result_path = output / 'result.json'
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    if summary_csv is not None:
        upsert_summary(summary_csv, result, result_path, root=ROOT)
    print(f"{map_name} {name} ({algorithm}) seed={seed}: valid={result['valid_completed']}/{len(requests)} "
          f"queue={result['average_queue_length']:.2f}, teleports={result['teleports']} -> {result_path}",
          flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=ALGORITHMS, required=True)
    parser.add_argument('--map', choices=MAPS, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--name', help='Ten bien the/cai tien de luu va so sanh (mac dinh theo algorithm)')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--gui', action='store_true', help='Mo giao dien sumo-gui de xem truc quan')
    parser.add_argument('--output', type=Path, default=None,
                        help='Thu muc luu ket qua (mac dinh: results/<map>/<name>_seed<seed>)')
    parser.add_argument('--summary', type=Path, default=DEFAULT_SUMMARY_PATH,
                        help='File CSV tong hop ket qua (mac dinh: results/summary.csv)')
    args = parser.parse_args()
    run_evaluation(args.map, args.algorithm, args.seed, args.output, args.model,
                   name=args.name, overwrite=True, summary_csv=args.summary, gui=args.gui)


if __name__ == '__main__':
    main()

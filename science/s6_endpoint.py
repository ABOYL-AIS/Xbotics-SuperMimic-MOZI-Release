"""Shared S6 training provenance checks. No simulator import needed."""
import ast
import hashlib
import json
import re
from pathlib import Path
from collect_s2 import digest, scheduler_result
from s6_plan import HERE, TRAIN, TEST, jobs, mx_steps


def dispatch(key):
    spec = json.loads((HERE/'s6_dispatch.json').read_text())[key]
    stops = spec.get('interruptions', [])
    if not isinstance(stops, list) or not all(isinstance(x, dict) for x in stops):
        raise ValueError('invalid interruption list')
    return spec


def validate(key, folder, scheduler, failures, *, spec=None):
    """Check the same segment boundaries on NFS and in the compact bundle."""
    arm, seed, _ = jobs()[key]
    if spec is None:
        spec = dispatch(key)
    lines = (folder/'git_commit.txt').read_text().splitlines()
    raw = (folder/'train.jsonl').read_bytes().splitlines(keepends=True)
    history = [json.loads(x) for x in raw]
    if scheduler['job_id'] != spec['id'] or scheduler['exit_code'] != 0:
        raise ValueError('wrong job receipt')
    if not lines or any(x.split()[:3] != [spec['revision'],arm,str(seed)] for x in lines):
        raise ValueError('wrong training version')
    if [r['step'] for r in history] != list(range(128,24577,128)):
        raise ValueError('wrong budget')
    stops = spec.get('interruptions', [])
    if (not isinstance(failures, list)
            or len(stops) != len(lines)-1 or len(failures) != len(stops)):
        raise ValueError('missing or extra interruption')
    seen = {scheduler['job_id']}
    previous = 0
    for stop, actual in zip(stops, failures):
        step = stop.get('step')
        if (type(step) is not int or not previous < step < 24576 or step % 128
                or stop.get('transitions') != step*2048):
            raise ValueError('invalid interruption boundary')
        prefix = b''.join(raw[:step//128])
        if hashlib.sha256(prefix).hexdigest() != stop.get('train_prefix_sha256'):
            raise ValueError('training prefix mismatch')
        if (not isinstance(actual, dict) or not re.fullmatch(r'j[0-9a-f]+', str(stop.get('id')))
                or stop['id'] in seen or actual.get('job_id') != stop['id']
                or type(stop.get('exit_code')) is not int or not stop['exit_code']
                or type(actual.get('exit_code')) is not int or actual['exit_code'] != stop['exit_code']):
            raise ValueError('wrong failed job receipt')
        for field in ('result_sha256', 'run_log_sha256'):
            if (not re.fullmatch('[0-9a-f]{64}', str(stop.get(field)))
                    or actual.get(field) != stop[field]):
                raise ValueError('failed job digest mismatch')
        seen.add(stop['id'])
        previous = step
    seconds = 0
    for r in history:
        n = r['step'] * 2048
        mx = mx_steps(r['step']) * 2048 if arm == 'dual-sm' else 0
        if (r['parent'] is not None or r['transitions'] != n or
                r['mj_transitions'] != n-mx or r['mx_transitions'] != mx or
                r['mx_substeps'] != 5*mx or not seconds < r['seconds'] < float('inf')):
            raise ValueError('training counters')
        seconds = r['seconds']
    return history


def failed_attempt(run, job_id):
    """Bind each failed scheduler result to its own sibling log."""
    if not re.fullmatch(r'j[0-9a-f]+', str(job_id)):
        raise ValueError('invalid failed job ID')
    matches = []
    for path in [run/f'job_meta-{job_id}.json', *run.glob('gpuq-*/result.json')]:
        if path.is_file():
            result = json.loads(path.read_text())
            if result['job_id'] == job_id:
                matches.append((path, result))
    if len(matches) != 1:
        raise ValueError('expected one failed job receipt')
    path, result = matches[0]
    log = path.with_name('run.log')
    return dict(job_id=result['job_id'], exit_code=result['exit_code'],
                result_sha256=digest(path), run_log_sha256=digest(log)), log


def verified_run(key):
    import os
    run = Path(os.environ['LAB_OUT_ROOT'])/'xbotics-supermimic/sci-bench/s6/jobs'/key
    spec = dispatch(key)
    receipt, log = scheduler_result(run,spec['id'])
    names = ('latest.pt','policy.onnx','train.jsonl','git_commit.txt')
    if (run/'done.sha256').read_text().splitlines() != [f'{digest(run/f)}  {f}' for f in names]:
        raise ValueError('inconsistent checkpoint')
    stops = spec.get('interruptions', [])
    attempts = [failed_attempt(run, stop.get('id','')) for stop in stops]
    failures = [record for record, _ in attempts]
    history = validate(key, run, receipt, failures, spec=spec)
    if attempts:
        start = 0
        logs = [path for _, path in attempts] + [log]
        ends = [stop['step']//128 for stop in stops] + [len(history)]
        for path, end in zip(logs, ends):
            with path.open() as stream:
                rows = [ast.literal_eval(x) for x in stream if x.startswith("{'step':")]
            if rows != history[start:end]:
                raise ValueError('training segment does not match run log')
            start = end
    for name, locked in [('train',TRAIN),('test',TEST)]:
        if digest(HERE/'locks'/f'{name}.json') != locked:
            raise ValueError('split lock')
    return run, receipt, log, failures


def endpoint(key):
    return verified_run(key)[0]/'policy.onnx'

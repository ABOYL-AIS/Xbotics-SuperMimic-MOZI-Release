"""Recreate S6 comparisons from verified, full length compact records."""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from collect_s2 import digest
from report import report, E, LOCKS
from s2 import scores, indexed, write_csv
from s3_pairs import compare
from s5_tables import flags, joint_errors
from s6_plan import HERE, plan, encode, select, keys, jobs
from s6_endpoint import validate, verified_run

BASE = E/'s6'
PASS = 'PASS 65 pairs 1497320 endpoints'
FILES = ('trials.csv','summary.json','survivors.json')
LOGS = ('train.jsonl','git_commit.txt')


def read(path):
    return json.loads(path.read_text())


def frozen():
    protocol, trials = HERE/'s6_calibration.json', BASE/'calibration.json'
    lock = HERE/'s6_frozen.json'
    if (protocol.read_bytes() != encode(plan()) or lock.read_bytes() != encode(dict(
            protocol=digest(protocol), trials=digest(trials), selected=select(read(trials))))):
        raise ValueError('calibration lock mismatch')
    return digest(lock)


def collect(key):
    root = Path(os.environ['LAB_OUT_ROOT'])/'xbotics-supermimic/sci-bench'
    folder = root/'s6'/('eval-'+key)
    log = folder.with_suffix('.log')
    lines = log.read_text()
    times = re.findall(r'^real\s+(\d+)m([\d.]+)s$',lines,re.M)
    if (len(times)!=2 or lines.splitlines().count(PASS)!=1 or
            folder.with_suffix('.rc').read_text().strip()!='0'):
        raise ValueError('incomplete evaluation')
    variant, actor = key.split('_')
    data = {name:(folder/name).read_text() for name in FILES}
    meta = dict(key=key, verify=PASS, locks={s:digest(root/(s+'.json')) for s in LOCKS},
                eval_commit=folder.with_suffix('.git_commit.txt').read_text().strip(),
                eval_log_sha256=digest(log), seconds=[60*int(m)+float(s) for m,s in times],
                raw={name:digest(folder/name) for name in FILES})
    if variant=='train':
        run, receipt, log, failures = verified_run(actor)
        if failures:
            meta['interruptions'] = failures
        meta['scheduler'] = {k:receipt[k] for k in ('job_id','exit_code','start_ts','end_ts')}
        meta['run_log_sha256'] = digest(log)
        meta['done'] = {n:h for h,n in (x.split() for x in (run/'done.sha256').read_text().splitlines())}
        meta['policy'] = meta['done']['policy.onnx']
        data.update({name:(run/name).read_text() for name in LOGS})
    else:
        meta.update(frozen=frozen(), policy=plan()['actors'][actor])
    data['receipt.json'] = encode(meta).decode()
    return data


def tables(folder):
    k = folder.name
    variant, actor = k.split('_')
    arm, tag = actor.rsplit('-',1)
    seed = int(tag)
    meta = read(folder/'receipt.json')
    if (meta['key'] != k or meta['verify'] != PASS or meta['locks'] != LOCKS or
            not re.fullmatch('[0-9a-f]{40}',meta['eval_commit']) or len(meta['seconds']) != 2
            or not all(0<t<float('inf') for t in meta['seconds'])):
        raise ValueError('invalid evaluation receipt')
    for name in FILES:
        content = (folder/name).read_bytes()
        if name=='trials.csv':
            content = content.replace(b'\n',b'\r\n')
        if hashlib.sha256(content).hexdigest()!=meta['raw'][name]:
            raise ValueError(name)
    training = variant=='train'
    if training:
        if any(digest(folder/n)!=meta['done'][n] for n in LOGS) or meta['policy']!=meta['done']['policy.onnx']:
            raise ValueError('training digest')
        history = validate(actor, folder, meta['scheduler'], meta.get('interruptions', []))
    elif meta['frozen']!=frozen() or meta['policy']!=plan()['actors'][actor]:
        raise ValueError('wrong deployment')
    list(report(folder,(seed,),meta['policy']))
    prior = 'rev-sm' if arm=='rev-sm' else 'sm'
    base = E/('s5' if prior=='rev-sm' else 's2')
    orig = base/f'{prior}-{seed}'
    old = list(scores(orig,base))
    before = indexed(base,prior,seed)
    after = indexed(folder.parent,k.rsplit('-',1)[0],seed)
    rows = read(folder/'survivors.json')
    if any(r[0] not in ('sm','new') for r in rows):
        raise ValueError('tag')
    baseline = rows
    if prior=='rev-sm':
        if digest(orig/'survivors.json')!=read(orig/'receipt.json')['survivors_sha256']:
            raise ValueError('baseline flags')
        baseline = read(orig/'survivors.json')
    flag0 = flags(before,[r[1:] for r in baseline if r[0]==('new' if prior=='rev-sm' else 'sm')])
    flag1 = flags(after,[r[1:] for r in rows if r[0]=='new'])
    new, paired, matrix = [], [], []
    for row in compare(before,after):
        group = row['case'],row['engine']
        a, = [r for r in old if (r['case'],r['engine'])==group]
        b, = [r for r in read(folder/'summary.json') if (r['case'],r['engine'])==group]
        n = row['both_failed']+row['new_failures']
        new.append(dict(key=k, failures=n, **b))
        result = dict(key=k, baseline=prior, seed=seed, **row)
        result.update({x.replace('both_sm_', 'both_base_'):v for x,v in joint_errors(group,before,after)})
        for name,data,count,marked in (('base',a,a['failures'],flag0),('new',b,n,flag1)):
            result[name+'_total_failures'] = count
            for m in ('survival_s','g_mpjpe_mm','mpjpe_mm'):
                result[name+'_'+m] = data[m]
            clips = sorted(t[2] for t in marked if t[:2]==group)
            result[name+'_flags'] = len(clips)
            result[name+'_flagged_clips'] = '|'.join(clips)
        paired.append(result)
    if arm=='dual-sm':
        rev = list(scores(E/'s5'/f'rev-sm-{seed}',E/'s5'))
        for source,group in [('mj',old),('mx',rev),('dual',new)]:
            for r in group:
                sec = history[-1]['seconds'] if source=='dual' else r['train_loop_s']
                matrix.append(dict(source=source,target=r['engine'],seed=seed,
                                   steps=50331648, loop_s=sec, steps_s=round(50331648/sec,2),
                                   **{x:r[x] for x in ('case','failures','n','survival_s','g_mpjpe_mm','mpjpe_mm')}))
    return new,paired,matrix


def ingest(key, bundle):
    if set(bundle)!=set(('receipt.json',)+FILES+(LOGS if key.startswith('train_') else ())):
        raise ValueError('unexpected bundle')
    if (BASE/key).exists():
        raise FileExistsError(key)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        dest = Path(tmp)/key
        dest.mkdir()
        for name,value in bundle.items():
            (dest/name).write_text(value)
        tables(dest)
        dest.rename(BASE/key)
if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", choices=keys())
    mode.add_argument("--ingest", choices=keys())
    mode.add_argument("--refresh", action="store_true")
    mode.add_argument("--pairs", action="store_true")
    mode.add_argument("--transfer", action="store_true")
    cli.add_argument("--complete", action="store_true")
    args = cli.parse_args()
    if args.collect:
        print(json.dumps(collect(args.collect)))
    elif args.ingest:
        ingest(args.ingest, json.load(sys.stdin))
    else:
        present = [k for k in keys() if (BASE / k).is_dir()]
        if not present or (args.complete and len(present) != 30):
            raise ValueError("incomplete S6")
        runs = [tables(BASE / k) for k in present]
        data = [[r for run in runs for r in run[i]] for i in range(3)]
        if args.refresh:
            with tempfile.TemporaryDirectory(dir=BASE) as tmp:
                for name, records in zip(("scores", "pairs", "transfer"), data):
                    if not records:
                        continue
                    path = Path(tmp) / (name + ".csv")
                    with path.open("x", newline="") as f:
                        write_csv(f, records)
                    path.replace(BASE / path.name)
        else:
            if args.transfer and not data[2]:
                cli.error("no reverse endpoints verified yet")
            write_csv(sys.stdout, data[2 if args.transfer else int(args.pairs)])

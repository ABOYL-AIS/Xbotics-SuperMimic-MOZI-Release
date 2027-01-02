import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
from s6_plan import HERE, digest, encode, jobs, keys, mx_steps, plan, select, TRAIN, TEST


class S6Tests(unittest.TestCase):
    def test_frozen(self):
        protocol = HERE/'s6_calibration.json'
        record = HERE/'evidence/s6/calibration.json'
        self.assertEqual(protocol.read_bytes(), encode(plan()))
        self.assertEqual(digest(HERE/'locks/test.json'), TEST)
        self.assertEqual(digest(HERE/'locks/train.json'), TRAIN)
        rows = json.loads(record.read_text())
        self.assertEqual((HERE/'s6_frozen.json').read_bytes(), encode(dict(
            protocol=digest(protocol), trials=digest(record), selected=select(rows))))
        rows[0]['engine'] = "wrong"
        with self.assertRaises(ValueError):
            select(rows)

    def test_switches(self):
        counts = [mx_steps(i) for i in range(24577)]
        self.assertEqual(counts[-1]*2048, 25165824)
        self.assertTrue(all(b-a == (i%256 >= 128) for i,(a,b) in enumerate(
            zip(counts, counts[1:]))))
        self.assertEqual(len(set(keys())), 30)
        self.assertEqual(len(jobs()), 6)

    def test_receipt_and_mix(self):
        from s6_endpoint import validate
        key = 'dual-sm-123'
        folder = HERE/'evidence/s6/train_dual-sm-123'
        receipt = json.loads((folder/'receipt.json').read_text())['scheduler']
        history = validate(key, folder, receipt, [])
        with self.assertRaisesRegex(ValueError, 'job receipt'):
            validate(key, folder, dict(receipt, exit_code=1), [])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/'git_commit.txt').write_bytes((folder/'git_commit.txt').read_bytes())
            for rows, error in [(history[:-1], 'budget'), (history, 'counters')]:
                if error == 'counters':
                    rows[-1]['mx_substeps'] -= 1
                (run/'train.jsonl').write_bytes(b''.join((json.dumps(r)+'\n').encode() for r in rows))
                with self.assertRaisesRegex(ValueError, error):
                    validate(key, run, receipt, [])

    def test_archived_interruption(self):
        from s6_endpoint import dispatch
        from s6_tables import tables, BASE
        folder = BASE/'train_dual-sm-42'
        self.assertEqual(len(tables(folder)[2]), 30)
        spec = dispatch('dual-sm-42')
        for change in [None, dict(train_prefix_sha256='0'*64), dict(id='jbad'),
                       dict(exit_code=2), dict(result_sha256='0'*64),
                       dict(run_log_sha256='0'*64), dict(step=10368), dict(transitions=1)]:
            edited = dict(spec)
            if change is None:
                del edited['interruptions']
            else:
                edited['interruptions'] = [dict(spec['interruptions'][0], **change)]
            with self.subTest(change=change), patch('s6_endpoint.dispatch', return_value=edited):
                with self.assertRaises(ValueError):
                    tables(folder)
        meta = json.loads((folder/'receipt.json').read_text())
        with patch('s6_tables.read', return_value=dict(meta, interruptions=[])):
            with self.assertRaisesRegex(ValueError, 'interruption'):
                tables(folder)

    def test_endpoint_segments(self):
        from s6_endpoint import dispatch, endpoint
        key = 'dual-sm-42'
        source = HERE/'evidence/s6/train_dual-sm-42'
        spec = dispatch(key)
        stop = spec['interruptions'][0].copy()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, LAB_OUT_ROOT=tmp):
            run = Path(tmp)/'xbotics-supermimic/sci-bench/s6/jobs'/key
            failed, success = run/'gpuq-first', run/'gpuq-second'
            for path, job, code in [(failed, stop['id'], 1), (success, spec['id'], 0)]:
                path.mkdir(parents=True)
                (path/'result.json').write_bytes(encode(dict(job_id=job, exit_code=code)))
            for name in ('train.jsonl', 'git_commit.txt'):
                (run/name).write_bytes((source/name).read_bytes())
            for name in ('latest.pt', 'policy.onnx'):
                (run/name).write_bytes(b'test')
            names = ('latest.pt','policy.onnx','train.jsonl','git_commit.txt')
            (run/'done.sha256').write_text(''.join(f'{digest(run/n)}  {n}\n' for n in names))
            rows = [repr(json.loads(x))+'\n' for x in (run/'train.jsonl').read_text().splitlines()]
            (failed/'run.log').write_text(''.join(rows[:80]))
            (success/'run.log').write_text(''.join(rows[80:]))
            stop.update(result_sha256=digest(failed/'result.json'), run_log_sha256=digest(failed/'run.log'))
            with patch('s6_endpoint.dispatch', return_value=dict(spec, interruptions=[stop])):
                self.assertEqual(endpoint(key), run/'policy.onnx')
                for change in [dict(id='jbad'), dict(train_prefix_sha256='0'*64),
                               dict(exit_code=0), dict(exit_code=2), dict(result_sha256='0'*64),
                               dict(run_log_sha256='0'*64)]:
                    with self.subTest(change=change), patch.dict(stop, change):
                        with self.assertRaises(ValueError):
                            endpoint(key)
                (success/'run.log').write_text(''.join(rows[79:]))
                with self.assertRaisesRegex(ValueError, 'segment'):
                    endpoint(key)
                (failed/'run.log').write_text('shortened')
                with self.assertRaisesRegex(ValueError, 'digest'):
                    endpoint(key)
            with patch('s6_endpoint.dispatch', return_value={k:v for k,v in spec.items() if k!='interruptions'}):
                with self.assertRaisesRegex(ValueError, 'interruption'):
                    endpoint(key)

    def test_first_batch(self):
        from s6_tables import tables, BASE
        for seed in (42,123,456):
            scores, paired, matrix = tables(BASE/f'combo_sm-{seed}')
            self.assertEqual((len(scores), len(paired), matrix), (10,10,[]))
            for r in paired:
                self.assertEqual(r['new_total_failures']-r['base_total_failures'],
                                 r['new_failures']-r['recovered'])

    def test_reverse_pairs_use_same_seed_s5_survivors(self):
        import csv
        from s6_tables import tables, BASE
        for seed in (42, 123, 456):
            old = HERE/'evidence/s5'/f'rev-sm-{seed}'
            new = BASE/f'combo_rev-sm-{seed}'
            _, paired, _ = tables(new)
            self.assertEqual(len(paired), 10)
            for label, folder in [('base', old), ('new', new)]:
                with (folder/'trials.csv').open() as stream:
                    trials = list(csv.DictReader(stream))
                marked = set()
                for tag, clip, case, engine, ref, xy, *_ in json.loads(
                        (folder/'survivors.json').read_text()):
                    if tag == 'new' and ref > 1 and xy < ref/2:
                        marked.add((case, engine, clip))
                for row in paired:
                    self.assertEqual((row['baseline'], row['seed']), ('rev-sm', seed))
                    group = row['case'], row['engine']
                    subset = [r for r in trials if (r['case'], r['engine']) == group]
                    self.assertEqual(len(subset), 13)
                    self.assertEqual(row[label+'_total_failures'],
                                     sum(int(r['failed']) for r in subset))
                    flagged = sorted(r['clip'] for r in subset if r['failed'] == '0'
                                     and (float(r['g_mpjpe_mm']) > 500 or
                                          (*group, r['clip']) in marked))
                    self.assertEqual(row[label+'_flagged_clips'], '|'.join(flagged))

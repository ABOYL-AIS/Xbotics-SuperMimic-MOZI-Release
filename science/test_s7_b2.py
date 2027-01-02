import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from s7_b2_ledger import CAPACITY_KEY, FORMAL_KEY, Ledger, PROBE_KEY, TRAIN_KEY, check_slot, claim, digest, schedule
from s7_b2_gpu import A100, GPU, exclusive, target, validate_admission

SUPER = "NVIDIA GeForce RTX 4080 SUPER"


def admission():
    s = dict(name=GPU, total_mib=24564, used_mib=4, utilization=0, processes=0)
    return dict(host="node4090", card=7, idle=[s, s])


class FormalAdmissionTest(unittest.TestCase):
    @patch.dict("os.environ", CUDA_VISIBLE_DEVICES="4")
    @patch("s7_uni_train.time.sleep")
    @patch("s7_uni_train.subprocess.check_output")
    @patch("builtins.print")
    def test_physical_card_and_rejections(self, log, query, sleep):
        from s7_uni_train import exclusive
        model = "NVIDIA A100 80GB PCIe"
        idle = [model + ", 319, 0", ""]
        query.side_effect = idle*2
        exclusive()
        sleep.assert_called_once_with(2)
        self.assertEqual(log.call_count, 2)
        log.assert_called_with("UNI IDLE", model, "319", "0", flush=True)
        for name, used, busy, pids in [
            ("NVIDIA A100-SXM4-80GB", 4, 0, ""),
            (model, 320, 0, ""), (model, 4, 1, ""), (model, 4, 0, "12345"),
            (model, 75017, 97, "12345\n67890\n"),
        ]:
            for n in (1, 2):
                with self.subTest(sample=n, used=used, busy=busy, name=name):
                    log.reset_mock()
                    sleep.reset_mock()
                    query.side_effect = idle*(n-1) + [f"{name}, {used}, {busy}", pids]
                    self.assertRaisesRegex(ValueError, "not an idle exclusive A100", exclusive)
                    self.assertEqual(sleep.call_count, n-1)
                    self.assertEqual(log.call_count, n)
                    fields = dict(name=name, sample=n, used_mib=used, utilization=busy,
                                  processes=len(pids.splitlines()))
                    log.assert_called_with("UNI IDLE_REJECT", json.dumps(fields, sort_keys=True), flush=True)
        for call in query.call_args_list:
            self.assertEqual(call.args[0][:3], ["nvidia-smi", "-i", "4"])
        query.reset_mock()
        for invalid in ("", "4,0", "-1"):
            with patch.dict("os.environ", CUDA_VISIBLE_DEVICES=invalid):
                self.assertRaises(ValueError, exclusive)
        query.assert_not_called()

    def test_run3_slot_and_seal(self):
        from s7_b2_audit import read, seal
        self.assertEqual(TRAIN_KEY, "b2-run3-42")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            slot = d/"jobs"/TRAIN_KEY
            slot.parent.mkdir()
            for key in ("b2-42", PROBE_KEY, "b2-run2-42", "b2-run3-123", CAPACITY_KEY):
                self.assertRaisesRegex(ValueError, "fixed slot", check_slot, d, "train", slot.parent/key)
            check_slot(d, "train", slot)
            lease = d/"lease"/"example"/"jobs"/TRAIN_KEY
            lease.mkdir(parents=True)
            job = "j"+"2"*16
            log, meta = lease/"run.log", lease/f"job_meta-{job}.json"
            meta.write_text(json.dumps(dict(job_id=job, start_ts=1, end_ts=2, exit_code=1)))
            self.assertRaisesRegex(ValueError, "previous job", check_slot, d, "train", slot)
            s = dict(sample=2, name="NVIDIA A100 80GB PCIe", used_mib=4, utilization=0, processes=1)
            device = "B2 DEVICE nodeA100 81920\n"
            first = device + "UNI IDLE NVIDIA A100 80GB PCIe 4 0\n" + device
            reject = "UNI IDLE_REJECT "
            reason = "ValueError: not an idle exclusive B2 device\n"
            for bad in (dict(s, pid=123), dict(s, sample=1), dict(s, processes=0), dict(s, processes=True),
                        dict(s, name="user=private"), dict(s, utilization=101)):
                log.write_text(first + reject + json.dumps(bad))
                self.assertRaises(ValueError, seal, d, TRAIN_KEY, job)
            log.write_text(reason)
            self.assertRaises(ValueError, seal, d, TRAIN_KEY, job)
            log.write_text(reject + json.dumps(s) + "\n" + first)
            self.assertRaises(ValueError, seal, d, TRAIN_KEY, job)
            log.write_text(first + reject + json.dumps(s) + "\n" + reason)
            before = digest(log), digest(meta)
            seal(d, TRAIN_KEY, job)
            self.assertEqual(read(lease/"failure.json"), dict(job=job, log=before[0], receipt=before[1],
                             rejected=[s], files={}, resume=False))
            self.assertRaises(FileExistsError, seal, d, TRAIN_KEY, job)
            self.assertFalse(slot.exists())
            self.assertEqual(before, (digest(log), digest(meta)))
            slot.mkdir()
            self.assertRaisesRegex(ValueError, "occupied slot", check_slot, d, "train", slot)


class ProbeTest(unittest.TestCase):
    def test_gpu_archive_digest(self):
        from s7_b2_gpu_audit import archived, RECEIPT
        archived(RECEIPT)
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "changed.json"
            copy.write_bytes(RECEIPT.read_bytes() + b" ")
            self.assertRaisesRegex(ValueError, "archive digest", archived, copy)

    def test_gpu_probe_identity_and_parity(self):
        from s7_b2_gpu_audit import read, validate, RECEIPT
        for path, value in [
            (("scheduler", "job_id"), "j2aa2e3b8250e4cac"),
            (("scheduler", "exit_code"), False),
            (("metrics", "wall", "final_sample", "processes"), 2),
            (("updates", 5, "interactions"), 589823),
            (("parity", "snapshots", 0, "adam"), 19),
            (("parity", "snapshots", 1, "normalizer_count"), 98304),
            (("parity", "snapshots", 1, "onnx"), "0"*64),
            (("parity", "engines", "mj", "steps"), 63),
            (("parity", "engines", "mj", "action_A", 18), 1.01e-4),
            (("parity", "engines", "mx", "target_C", 0), 1e-5),
            (("parity", "engines", "mx", "target_C", 18), float("nan")),
        ]:
            with self.subTest(path=path):
                report = read(RECEIPT)
                node = report
                for field in path[:-1]:
                    node = node[field]
                node[path[-1]] = value
                self.assertRaises(ValueError, validate, report)

    @patch("s7_b2_gpu.socket.gethostname")
    @patch.dict("os.environ", CUDA_VISIBLE_DEVICES="4")
    def test_routes(self, host):
        with patch("s7_b2_gpu.Path.exists", return_value=False):
            for host.return_value in ("nodeA100", "node4090"):
                self.assertEqual(target("train"), (host.return_value, "4"))
                self.assertRaises(ValueError, target, "gpu-probe")
            host.return_value = "nodeA100"
            for bad in ("5", "04", "4,3", "-1", ""):
                with patch.dict("os.environ", CUDA_VISIBLE_DEVICES=bad):
                    self.assertRaises(ValueError, target, "train")
            host.return_value = "other"
            self.assertRaises(ValueError, target, "train")
        host.return_value = "a"*12
        with patch("s7_b2_gpu.Path.is_file", return_value=True):
            for server in ("leaseA", "leaseB", "other"):
                with patch.dict("os.environ", AIS242_B2_SERVER=server, AIS242_B2_CONTAINER="a"*12):
                    self.assertRaises(ValueError, target, "train")
                    if server == "other":
                        self.assertRaises(ValueError, target, "gpu-probe")
                    else:
                        self.assertEqual(target("gpu-probe"), (server, "4"))
                    with patch.dict("os.environ", AIS242_B2_CONTAINER="b"*12):
                        self.assertRaises(ValueError, target, "gpu-probe")

    @patch("s7_b2_gpu.time.sleep")
    @patch("s7_b2_gpu.subprocess.check_output")
    @patch("s7_b2_gpu.target")
    def test_path_a(self, route, query, sleep):
        import io
        from s7_b2_audit import rejected_samples
        for host, model, total, key in (
            ("nodeA100", A100, 81920, TRAIN_KEY), ("node4090", GPU, 24564, TRAIN_KEY),
            ("node4090", GPU+" D", 24564, TRAIN_KEY), ("node4090", GPU+"D", 24564, TRAIN_KEY),
            ("leaseB", SUPER, 16376, CAPACITY_KEY), ("leaseA", SUPER.removesuffix(" SUPER"), 16376, CAPACITY_KEY)
        ):
            mode = "train" if key == TRAIN_KEY else "gpu-probe"
            route.return_value = host, "2"
            good = [f"{model}, {total}, 319, 0", ""]
            uuid = "12345678-0000-0000-0000-123456789abc"
            cuda = Mock()
            cuda.device_count.return_value = 1
            props = cuda.get_device_properties.return_value
            props.name, props.uuid = model, uuid
            device = ["GPU-"+uuid]
            query.side_effect = device + good*2 + device
            sleep.reset_mock()
            with patch("sys.stdout", new=io.StringIO()) as log:
                record = exclusive(mode, cuda)
                self.assertEqual(log.getvalue().count("UNI IDLE "), 2)
            sleep.assert_called_once_with(2)
            self.assertNotIn(uuid, json.dumps(record) + log.getvalue())
            self.assertEqual(record["host"], host)
            with patch("builtins.print"):
                for n, actual in [(2, uuid), (1, "other")]:
                    cuda.device_count.return_value, props.uuid = n, actual
                    query.side_effect = device + good*2 + device
                    self.assertRaises(ValueError, exclusive, mode, cuda)
            self.assertEqual(record["idle"][1]["name"], model)
            for bad in (dict(record, card=True), dict(record, idle=record["idle"][:1]),
                        dict(record, host="other")):
                self.assertRaises(ValueError, validate_admission, mode, bad)
            for name, mem, used, util, pid in (
                (SUPER if mode == "train" else GPU, total, 0, 0, ""),
                (GPU if host == "nodeA100" else A100, total, 0, 0, ""),
                (model, total//2, 0, 0, ""), (model, total, 320, 0, ""),
                (model, total, 4, 1, ""), (model, total, 4, 0, "12345"),
                ("user=private", total, 4, 0, "")):
                for n in (1, 2):
                    query.side_effect = device + good*(n-1) + [f"{name}, {mem}, {used}, {util}", pid]
                    with patch("sys.stdout", new=io.StringIO()) as log:
                        self.assertRaisesRegex(ValueError, "not an idle", exclusive, mode, cuda)
                    lines = log.getvalue().splitlines()
                    self.assertNotIn("12345", log.getvalue())
                    self.assertNotIn("private", log.getvalue())
                    self.assertEqual(rejected_samples(lines, key), [dict(sample=n,
                        name="unknown" if "=" in name else name, used_mib=used,
                        utilization=util, processes=int(bool(pid)))])
        for call in query.call_args_list:
            self.assertEqual(call.args[0][:3], ["nvidia-smi", "-i", "2"])

    def test_wrong_failure_origin(self):
        from s7_b2_audit import seal
        job = "j"+"3"*16
        valid = "gpuq-" + "c"*20
        for key, parents in ((CAPACITY_KEY, [""]), (FORMAL_KEY, [""]), (TRAIN_KEY, [valid]),
                             (CAPACITY_KEY, [valid[:-1]]), (CAPACITY_KEY, [valid, ""])):
            with self.subTest(key=key, parents=parents), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                for parent in parents:
                    path = root/"lease"/"batch"/"jobs"/key/parent
                    path.mkdir(parents=True, exist_ok=True)
                    meta = path/("result.json" if parent else f"job_meta-{job}.json")
                    meta.write_text(json.dumps(dict(job_id=job, exit_code=1, start_ts=1, end_ts=2)))
                    (path/"run.log").write_text("stopped")
                self.assertRaises(ValueError, seal, root, key, job)
                self.assertFalse(list(root.rglob("failure.json")))

    def test_lease_a_formal_only(self):
        from s7_b2_capacity import archived
        wall = archived()["metrics"]["wall"]
        observed = {k:wall[k] for k in ("host", "card", "idle")}
        validate_admission("train4080", observed)
        for bad in (admission(), dict(observed, host="leaseB"), dict(observed, card=4),
                    dict(observed, idle=[dict(s, name=SUPER.removesuffix(" SUPER")) for s in wall["idle"]])):
            self.assertRaises(ValueError, validate_admission, "train4080", bad)
        self.assertRaises(ValueError, validate_admission, "train", observed)
        with patch.dict("os.environ", AIS242_B2_SERVER="leaseA", AIS242_B2_CONTAINER="a"*12,
                        CUDA_VISIBLE_DEVICES="1"), patch("s7_b2_gpu.Path.is_file", return_value=True), \
                patch("s7_b2_gpu.socket.gethostname", return_value="a"*12):
            self.assertEqual(target("train4080"), ("leaseA", "1"))
            for bad in ("0,1", "4", ""):
                with patch.dict("os.environ", CUDA_VISIBLE_DEVICES=bad):
                    self.assertRaises(ValueError, target, "train4080")

    def test_capacity_proof(self):
        from s7_b2_capacity import archived, validate
        for path, value in (
            (("scheduler", "exit_code"), False), (("scheduler", "job_id"), "j"+"0"*16),
            (("memory", "max_processes"), 2), (("memory", "board_mib"), 16376),
            (("adaptive_lr", "batches"), 3), (("adaptive_lr", "lr", 2, 1), float("nan")),
            (("metrics", "wall", "estimated_wall_seconds"), 1),
            (("metrics", "wall", "idle", 1, "used_mib"), 320),
            (("parity", "snapshots", 1, "adam"), 119), (("parity", "engines", "mj", "steps"), 63),
            (("parity", "engines", "mx", "target_C", 0), 1e-5),
        ):
            report = node = archived()
            for field in path[:-1]:
                node = node[field]
            node[path[-1]] = value
            self.assertRaises(ValueError, validate, report)

    def test_formal_mutex(self):
        from s7_b2_ledger import LIVE
        self.assertEqual(FORMAL_KEY, "b2-run4080-42")
        for first, second in (("train", "train4080"), ("train4080", "train")):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                jobs = root/"jobs"
                jobs.mkdir()
                self.assertRaises(ValueError, claim, root, first, jobs/LIVE[second], "a"*40)
                claim(root, first, jobs/LIVE[first], "a"*40)
                self.assertRaises(ValueError, claim, root, second, jobs/LIVE[second], "b"*40)
                self.assertRaises(FileExistsError, claim, root, first, jobs/LIVE[first], "a"*40)
                self.assertFalse((jobs/("."+LIVE[second]+".claim")).exists())

    def test_capacity_slot_and_seal(self):
        from s7_b2_audit import read, seal
        self.assertEqual(CAPACITY_KEY, "b2-probe4080-42")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            slot = d/"jobs"/CAPACITY_KEY
            slot.parent.mkdir()
            for key in (TRAIN_KEY, PROBE_KEY, "b2-run2-42", "b2-probe4080-123"):
                self.assertRaises(ValueError, check_slot, d, "gpu-probe", slot.parent/key)
            slot.symlink_to(slot.parent/"missing")
            self.assertRaises(ValueError, check_slot, d, "gpu-probe", slot)
            slot.unlink()
            claim(d, "gpu-probe", slot, "a"*40)
            self.assertRaises(FileExistsError, claim, d, "gpu-probe", slot, "b"*40)
            lease = d/"lease"/"example"/"jobs"/CAPACITY_KEY/("gpuq-"+"a"*20)
            lease.mkdir(parents=True)
            job = "j"+"a"*16
            meta, log = lease/"result.json", lease/"run.log"
            reject = dict(sample=1, name=SUPER, used_mib=320, utilization=0, processes=0)
            log.write_text("B2 DEVICE leaseA 16376\nUNI IDLE_REJECT "+json.dumps(reject))
            for rc in (None, 0, False, 1):
                meta.write_text(json.dumps(dict(job_id=job, start_ts=1, end_ts=2, exit_code=rc)))
                if rc != 1:
                    self.assertRaises(ValueError, seal, d, CAPACITY_KEY, job)
            self.assertRaisesRegex(ValueError, "previous job", check_slot, d, "gpu-probe", slot)
            self.assertRaises(ValueError, seal, d, CAPACITY_KEY, "j"+"b"*16)
            seal(d, CAPACITY_KEY, job)
            self.assertEqual(read(lease/"failure.json")["rejected"], [reject])
            self.assertFalse(slot.exists())
            self.assertRaises(FileExistsError, seal, d, CAPACITY_KEY, job)

    def test_wall_includes_cold_once_and_61_exports(self):
        from s7_b2_gpu import estimate
        estimate_30k = estimate(120, [1, 2, 3, 2, 2], [1, 3])
        self.assertEqual(estimate_30k["estimated_wall_seconds"], 120+29999*2+61*2)
        self.assertEqual(estimate_30k["hot_sps"], 49152)
        for times in ([1]*4, [1]*4+[float("nan")], [1]*4+[0]):
            self.assertRaises(ValueError, estimate, 120, times, [1, 3])

    def test_probe_accounting_rejects_drift(self):
        from s7_b2_gpu import estimate, GPU
        from s7_b2_gpu_audit import timing
        idle = dict(name=GPU, used_mib=4, utilization=0, processes=0)
        wall = dict(card=1, idle=[idle, idle], final_sample={"name": GPU},
                    cold_seconds=100, hot_seconds=[1]*5, save_seconds=[2, 2],
                    **estimate(100, [1]*5, [2, 2]))
        metrics = dict(mode="gpu-probe", envs=4096, updates=6, wall=wall,
                       cold_seconds=90, estimated_compute_seconds=30089,
                       peak_allocated=1, peak_reserved=2, hot_sps=98304)
        rows = [dict(iteration=i, interactions=98304*(i+1), seconds=1) for i in range(6)]
        timing(metrics, rows)
        self.assertRaises(ValueError, timing, metrics, rows[:-1])
        self.assertRaises(ValueError, timing, dict(metrics, mode="train"), rows)
        self.assertRaises(ValueError, timing, dict(metrics, peak_allocated=3), rows)
        self.assertRaises(ValueError, timing, dict(metrics, wall=dict(wall, idle=[idle])), rows)
        wall["estimated_wall_seconds"] += 1
        self.assertRaises(ValueError, timing, metrics, rows)

    def test_collector_requires_success_before_readback(self):
        from s7_b2_gpu_audit import collect, JOB, KEY, LEASE
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.check_output") as invoke:
            root = Path(tmp).resolve()
            logs = root / "lease" / LEASE / "jobs" / KEY
            logs.mkdir(parents=True)
            self.assertEqual(KEY, "b2-probe2-42")
            old = logs / "job_meta-j2aa2e3b8250e4cac.json"
            old.write_text(json.dumps(dict(job_id="j2aa2e3b8250e4cac", exit_code=0)))
            self.assertRaisesRegex(ValueError, "scheduler originals", collect, root)
            old.rename(logs / f"job_meta-{JOB}.json")
            self.assertRaisesRegex(ValueError, "missing matched success", collect, root)
            for code in (None, False, 1):
                (logs / f"job_meta-{JOB}.json").write_text(json.dumps(dict(job_id=JOB, exit_code=code)))
                self.assertRaises(ValueError, collect, root)
            (root/"lease"/LEASE).rename(root/"lease"/"other")
            self.assertRaisesRegex(ValueError, "scheduled lease", collect, root)
            invoke.assert_not_called()


class LedgerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/"job"

    def run_once(self, mode="cpu"):
        return Ledger(self.folder, mode, 42, "a"*40, "b"*64)

    def test_full_schedule(self):
        self.assertEqual(len(schedule(30000)), 61)
        self.assertEqual(schedule(30000)[-2:], [29500, 29999])
        self.assertRaises(ValueError, schedule, 29999)
        self.assertRaises(ValueError, Ledger, self.folder, "train", 123, "a"*40, "b"*64)
        self.assertRaises(ValueError, Ledger, self.folder, "resume", 42, "a"*40, "b"*64)

    def test_lease_a_formal_budget_and_kl(self):
        with self.assertRaises(InterruptedError), self.run_once("train4080") as book:
            self.assertEqual(book.updates * book.envs * book.start["rollout"], 2949120000)
            self.assertEqual(schedule(book.updates)[-1], 29999)
            self.assertRaisesRegex(ValueError, "missing KL", book.log, 0, 98304, {"loss":1.}, 1.)
            row = dict(count=20, mean=.125, minibatches=[.125]*20)
            book.log(0, 98304, {"loss":1.}, 1., kl=row)
            self.assertEqual(json.loads((self.folder/"updates.jsonl").read_text())["kl"], row)
            raise InterruptedError()

    def test_kl_required_in_formal_log_and_audit(self):
        from s7_b2_audit import audit, LOCK
        valid = dict(count=20, mean=.125, minibatches=[.125]*20)
        invalid = [None, {}, dict(valid, count=True), dict(valid, count=19),
                   dict(valid, minibatches=[.125]*19), dict(valid, mean=.25),
                   dict(valid, mean=float("inf")), dict(valid, minibatches=[.125]*19+[float("nan")])]
        with self.assertRaises(InterruptedError), self.run_once("train") as book:
            for bad in invalid:
                with self.assertRaises(ValueError):
                    book.log(0, 98304, {"entropy": 1.}, 1., kl=bad)
            self.assertFalse((self.folder/"updates.jsonl").exists())
            book.log(0, 98304, {"entropy": 1.}, 1., kl=valid)
            self.assertEqual(json.loads((self.folder/"updates.jsonl").read_text())["kl"], valid)
            raise InterruptedError()

        # Recompute outer hashes on each malformed synthetic record, so the
        # negative control must fail at the semantic guard, not a stale hash.
        dst = self.folder.parent/TRAIN_KEY
        dst.mkdir()
        (dst/"git_commit.txt").write_text("a"*40+"\n")
        (dst/"start.json").write_text(json.dumps(dict(book.start, lock=LOCK, admission=admission())))
        (dst/"metrics.json").write_text(json.dumps(dict(mode="train", envs=4096, updates=30000, saved=[])))
        for bad in invalid:
            data = dict(iteration=0, interactions=98304, losses={"entropy": 1.}, seconds=1.)
            if bad is not None:
                data["kl"] = bad
            (dst/"updates.jsonl").write_text(json.dumps(data)+"\n"+"{}\n"*29999)
            (dst/"complete.json").write_text(json.dumps(dict(start=digest(dst/"start.json"),
                updates=digest(dst/"updates.jsonl"), saved=[])))
            with self.assertRaisesRegex(ValueError, "KL"):
                audit(dst, "train", "a"*40)

    def test_61_distinct_files(self):
        # Fixture bytes only. The real runner checks the embedded iteration and weights.
        with self.assertRaises(InterruptedError), self.run_once("train") as book:
            for it in schedule(30000):
                book.count = it
                book.log(it, (it+1)*4096*24, {"value": .1}, .1,
                         kl=dict(count=20, mean=.125, minibatches=[.125]*20))
                book.export(it, lambda p:p.write_bytes(f"pt-{it}".encode()),
                            lambda p:p.write_bytes(f"onnx-{it}".encode()), lambda p,o: 0.)
            self.assertEqual(len({r["onnx"] for r in book.saved}), 61)
            self.assertEqual(book.saved[-1]["interactions"], 2949120000)
            raise InterruptedError()
        self.assertFalse((self.folder/"complete.json").exists())

    def test_failure_and_no_resume(self):
        with self.assertRaises(InterruptedError), self.run_once() as book:
            book.log(0, 192, {"value": 0.}, .1)
            raise InterruptedError()
        self.assertFalse(json.loads((self.folder/"stopped.json").read_bytes())["resume"])
        before = digest(self.folder/"updates.jsonl")
        with self.assertRaises(FileExistsError), self.run_once():
            self.fail()
        self.assertEqual(before, digest(self.folder/"updates.jsonl"))

    def test_export_must_exist(self):
        with self.assertRaises(ValueError), self.run_once() as book:
            book.log(0, 192, {"value":0.}, 1.)
            book.export(0, lambda p:p.write_bytes(b"model"), lambda p:None, lambda p,o:0.)
        self.assertFalse((self.folder/"step_0/receipt.json").exists())
        self.assertFalse((self.folder/"complete.json").exists())

    def test_fail_on_drift(self):
        with self.assertRaises(ValueError), self.run_once() as book:
            for it, n, loss in [(0,191,0.), (1,384,0.), (0,192,float("nan"))]:
                self.assertRaises(ValueError, book.log, it, n, {"loss":loss}, .1)
            book.log(0, 192, {"loss":0.}, .1)
            book.export(0, lambda p:p.write_bytes(b"model"), lambda p:p.write_bytes(b"graph"),
                        lambda p,o:1.01e-4)

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError), self.run_once() as book:
            book.log(0, 192, {"loss":0.}, .1)
            (book.folder/"step_0").mkdir()
            book.export(0, lambda p:None, lambda p:None, lambda p,o:0.)

    def test_bound_physics(self):
        from s7_b2_audit import read, validate, RECEIPT
        validate(read(RECEIPT))
        for path, value in (
            (("metrics","ends"), 578), (("metrics","contact","slots"), 2),
            (("metrics","schedule","final"), 30000), (("parity","sha256"), "a"*64),
            (("metrics","saved",0,"max_abs"), float("nan")),
            (("parity","engines","mj","steps"), 63), (("parity","engines","mx","target_C"), [0.]*18),
            (("parity","engines","mj","action_A",1), 1.1e-4),
        ):
            obj = target = read(RECEIPT)
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path):
                self.assertRaises(ValueError, validate, obj)

    def test_rejected_before_ledger(self):
        from s7_b2_audit import read, seal
        self.assertEqual(PROBE_KEY, "b2-probe2-42")
        root, job = self.folder.resolve(), "j"+"1"*16
        lease = root/"lease"/"example"/"jobs"/PROBE_KEY
        lease.mkdir(parents=True)
        meta, log = lease/f"job_meta-{job}.json", lease/"run.log"
        meta.write_text(json.dumps(dict(job_id=job, start_ts=1, end_ts=2, exit_code=1)))
        sample = dict(used_mib=320, utilization=0, processes=1)
        log.write_text("B2 IDLE_REJECT "+json.dumps(dict(sample, pid=123)))
        self.assertRaises(ValueError, seal, root, PROBE_KEY, job)
        log.write_text("B2 IDLE_REJECT "+json.dumps(sample))
        original = digest(log), digest(meta)
        seal(root, PROBE_KEY, job)
        self.assertEqual(read(lease/"failure.json"), dict(job=job, receipt=original[1],
                         log=original[0], files={}, rejected=[sample], resume=False))
        self.assertRaises(FileExistsError, seal, root, PROBE_KEY, job)
        self.assertFalse((root/"jobs"/PROBE_KEY).exists())
        self.assertEqual(original, (digest(log), digest(meta)))

    def test_seal_failure_only(self):
        from s7_b2_audit import read, seal
        key, job = "b2-probe-42", "j"+"0"*16
        root = self.folder.resolve()
        slot = root/"jobs"/key
        lease = root/"lease"/"example"/"jobs"/key
        slot.mkdir(parents=True)
        lease.mkdir(parents=True)
        (slot/"partial").write_bytes(b"first")
        (lease/"run.log").write_bytes(b"partial")
        meta = lease/f"job_meta-{job}.json"
        for rc in [0, None, False, 137]:
            meta.write_text(json.dumps(dict(job_id=job, start_ts=1, end_ts=2, exit_code=rc)))
            if rc != 137:
                self.assertRaises(ValueError, seal, root, key, job)
        seal(root, key, job)
        failed = read(slot/"failure.json")
        self.assertFalse(failed["resume"])
        self.assertEqual(failed["files"]["partial"], digest(slot/"partial"))
        self.assertRaises(ValueError, seal, root, key, job)


class FormalReceiptTest(unittest.TestCase):
    def test_exact_endpoint_and_coverage(self):
        from s7_b2_final import ARCHIVE, read, validate
        validate(read(ARCHIVE))
        for path, replacement in [
            (("scheduler", "job_id"), "j0f9d3adb5e5944c3"),
            (("scheduler", "exit_code"), 1),
            (("start", "parent"), "probe"),
            (("kl", "count"), 599999),
            (("kl", "curve", 59, "count"), 9999),
            (("kl", "curve", 0, "kl_mean"), float("nan")),
            (("metrics", "saved", 60, "iteration"), 29500),
            (("parity", "normalizers", "critic"), 98304),
            (("parity", "adam", 16), 599999),
            (("parity", "reference"), "test"),
            (("parity", "engines", "mj", "steps"), 63),
            (("parity", "engines", "mx", "target_C", 18), 1e-5),
            (("parity", "engines", "mj", "action_A", 0), 1.1e-4),
        ]:
            with self.subTest(path=path):
                data = read(ARCHIVE)
                obj = data
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = replacement
                self.assertRaises(ValueError, validate, data)

    def test_coordinated_substitution(self):
        from s7_b2_final import ARCHIVE, read, validate
        for kind, key in (("checkpoint", "sha256"), ("onnx", "onnx")):
            data = read(ARCHIVE)
            saves = data["metrics"]["saved"]
            saves[-1][kind] = data["parity"][key] = saves[-2][kind]
            self.assertRaises(ValueError, validate, data)

"""Fail-closed S7-B2 run ledger. No loading or appending to previous runs."""
import hashlib
import json
import math
from pathlib import Path

PROBE_KEY = "b2-probe2-42"
CAPACITY_KEY = "b2-probe4080-42"
TRAIN_KEY = "b2-run3-42"
FORMAL_KEY = "b2-run4080-42"
LIVE = {"train": TRAIN_KEY, "gpu-probe": CAPACITY_KEY, "train4080": FORMAL_KEY}
FORMAL = {"train", "train4080"}
BUDGET = {"cpu": 2, "gpu-probe": 6, "train": 30000, "train4080": 30000}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def receipts(root, key):
    for path in (root / "lease").glob(f"*/jobs/{key}"):
        yield from path.glob("job_meta-*.json")
        yield from path.glob("gpuq-*/result.json")


def check_slot(root, mode, folder):
    key = LIVE[mode]
    check(folder == root / "jobs" / key, "fixed slot")
    check(not folder.exists() and not folder.is_symlink(), "occupied slot")
    check(folder.parent.resolve() == folder.parent, "redirected slot")
    check(not list(receipts(root, key)), "previous job")


def claim(root, mode, folder, revision):
    check_slot(root, mode, folder)
    if mode in FORMAL:
        # Formal routes share one fresh-start allowance, irrespective of device.
        for other in FORMAL - {mode}:
            other_slot = root / "jobs" / LIVE[other]
            check_slot(root, other, other_slot)
            prior = other_slot.with_name("." + other_slot.name + ".claim")
            check(not prior.exists() and not prior.is_symlink(), "prior formal claim")
        write(folder.parent / ".b2-path-a-formal.claim", dict(mode=mode, revision=revision))
    # One atomic NFS claim before even the first sample. Never remove on failure.
    write(folder.with_name("." + folder.name + ".claim"), dict(mode=mode, revision=revision))


def validate_kl(item):
    """One adaptive-LR observation per PPO minibatch, in optimizer order."""
    check(type(item) is dict and set(item) == {"count", "mean", "minibatches"}, "missing KL")
    values = item["minibatches"]
    check(type(item["count"]) is int and item["count"] == 20
          and type(values) is list and len(values) == item["count"], "KL batch count")
    check(all(type(v) is float and math.isfinite(v) for v in [*values, item["mean"]])
          and math.fsum(values) / 20 == item["mean"], "KL value or mean")


def schedule(updates):
    check(updates in (2, 6, 30000), "unregistered duration")
    return [*range(0, updates, 500), updates - 1]


def digest(file):
    check(file.is_file() and not file.is_symlink() and file.stat().st_size > 0, "empty/missing file")
    return hashlib.sha256(file.read_bytes()).hexdigest()


def write(file, record):
    with file.open("x") as stream:
        print(json.dumps(record, sort_keys=True, allow_nan=False), file=stream)


class Ledger:
    def __init__(self, folder, mode, seed, revision, lock):
        check(seed == 42 and mode in BUDGET, "seed or mode")
        self.folder = Path(folder)
        self.updates = BUDGET[mode]
        self.envs = 8 if mode == "cpu" else 4096
        self.start = dict(mode=mode, seed=seed, revision=revision, lock=lock, envs=self.envs,
                          updates=self.updates, rollout=24, parent=None)
        self.saved = []
        self.count = 0

    def __enter__(self):
        self.folder.mkdir()
        write(self.folder / "start.json", self.start)
        return self

    def __exit__(self, kind, exc, trace):
        if kind is not None:
            write(self.folder / "stopped.json", dict(reason=kind.__name__, completed=self.count,
                                                    saved=self.saved, resume=False))
        elif not (self.folder / "complete.json").is_file():
            write(self.folder / "stopped.json", dict(reason="incomplete", completed=self.count, resume=False))
            raise ValueError("missing completion")

    def log(self, iteration, measured, losses, seconds, *, kl=None):
        check(iteration == self.count and iteration < self.updates and
              measured == (iteration+1)*self.envs*24, "update or interaction drift")
        check(math.isfinite(seconds) and seconds > 0 and losses and
              all(math.isfinite(v) for v in losses.values()), "invalid update")
        row = dict(iteration=iteration, interactions=measured, losses=losses, seconds=seconds)
        if self.start["mode"] in FORMAL:
            validate_kl(kl)
            row["kl"] = kl
        else:
            check(kl is None, "historical probe schema")
        with (self.folder / "updates.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False, sort_keys=True), file=f)
        self.count += 1

    def export(self, iteration, save, export, verify):
        check(self.count == iteration+1 and iteration == schedule(self.updates)[len(self.saved)],
              "wrong checkpoint")
        folder = self.folder / f"step_{iteration}"
        folder.mkdir()
        model = folder / f"model_{iteration}.pt"
        onnx = model.with_suffix(".onnx")
        save(model)
        weights = digest(model)
        check(not onnx.exists(), "unexpected export")
        export(onnx)
        graph = digest(onnx)
        error = verify(model, onnx)
        check(0 <= error <= 1e-4 and digest(model) == weights and digest(onnx) == graph, "export drift")
        row = dict(iteration=iteration, interactions=self.count*self.envs*24,
                   checkpoint=weights, onnx=graph, max_abs=error)
        write(folder / "receipt.json", row)
        self.saved.append(row)

    def finish(self):
        check(self.count == self.updates and [x["iteration"] for x in self.saved] == schedule(self.updates),
              "incomplete sequence")
        check(any(f.stat().st_size for f in self.folder.glob("events.out.tfevents.*")), "local writer")
        write(self.folder / "complete.json", dict(start=digest(self.folder / "start.json"),
              updates=digest(self.folder / "updates.jsonl"), saved=self.saved))

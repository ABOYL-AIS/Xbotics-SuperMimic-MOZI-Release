"""One fixed B2 test pass. Preflight uses only the first training reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import s7_b2_final as final
from s7_b2_ledger import FORMAL_KEY, check, digest
from s7_sm512_eval import TEST

KEY = "b2-42"
POLICIES = {42: final.ONNX}


def endpoint(root):
    check(digest(final.ARCHIVE) == final.SHA, "approved training receipt")
    report = final.read(final.ARCHIVE)
    final.validate(report)
    slot = root/"jobs"/FORMAL_KEY
    path = slot/"step_29999/model_29999.onnx"
    check(path.resolve() == path and digest(path) == final.ONNX
          and digest(slot/"complete.json") == report["digests"]["complete.json"]
          and final.read(path.parent/"receipt.json") == report["metrics"]["saved"][-1], "fixed endpoint")
    manifest = root/"refs-v1/test.json"
    check(manifest.resolve() == manifest and digest(manifest) == TEST
          and digest(final.ROOT/"s7locks/test.json") == TEST, "test manifest")
    return path


def fresh(root):
    check(root.resolve() == root and not any(root.glob("eval-b2*")), "prior B2 attempt/output")


@lru_cache(maxsize=1)
def session(path):
    import onnxruntime as ort
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == final.ONNX, "ONNX bytes")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    net = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
    check(net.get_providers() == ["CPUExecutionProvider"], "CPU execution only")
    return net


def workers(default, **kwargs):
    # Same ordered job list as the locked benchmark. Only vary CPU concurrency.
    return ProcessPoolExecutor(min(64, len(os.sched_getaffinity(0))), **kwargs)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["preflight", "evaluate", "verify"])
    mode = cli.parse_args().mode
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not any(Path("/dev").glob("nvidia*"))
          and multiprocessing.get_start_method() == "fork", "isolated CPU runtime")
    from s7_eval import D, PLAN, b, diagnostics, inputs, verify_trials
    path = endpoint(D)
    plan, rows = inputs()
    check(plan["locks"]["test.json"] == TEST and len(plan["cases"]) == 5, "test population")
    print(json.dumps(dict(test=TEST, policies=POLICIES), sort_keys=True), flush=True)
    dest = D/("eval-"+KEY)
    if mode == "verify":
        verify_trials(rows, dest, {42: path}, 531826)
        check(diagnostics(dest, rows, 42) == final.read(dest/"survivors.json"), "survivor mismatch")
        print("S7 VERIFIED", KEY, PLAN)
        return

    from s7_b2_parity import A, C, SCALE, Player, make_bundle
    check(SCALE == final.read(final.ARCHIVE)["metrics"]["scale"], "action scale")

    def bundle(policy, ref):
        return make_bundle(ref, session(policy))

    def contract(actor, _):
        check(actor.action_joint_names == A == b.robot.JOINTS and actor.tree_joint_names == C == b.robot.TREE_JOINTS
              and actor.anchor_body_idx == 0 and actor.history_length == 1 and actor.action_dim == 19
              and actor.joint_vel_source == "simulation", "B2 adapter")

    def player(*args, **kwargs):
        return Player(*args, gyro_frame="trunk", action_clip=0., **kwargs)

    with patch.object(b, "SuperMimicOnnxBundle", bundle), patch.object(b, "contract", contract), \
            patch.object(b, "XYPlayer", player), patch.object(b, "ProcessPoolExecutor", workers):
        if mode == "preflight":
            fresh(D)
            row = final.read(final.ROOT/"s7locks/train.json")[0]
            ref = D/"refs-v1"/row["file"]
            check(row["name"] == "Aeroplane_BR.bvh" and ref.resolve() == D/"refs-v1/train"/ref.name
                  and digest(ref) == row["npz"], "training fixture")
            fixture = dict(row, file=str(ref.relative_to(b.ROOT)), e7_windows=[])
            b.init_worker()
            with tempfile.TemporaryDirectory() as tmp:
                for engine in plan["engines"]:
                    b.trial((Path(tmp), 42, path, fixture, "nominal", engine, 64))
            return
        # The outer batch owns the exclusive directory; this second marker
        # remains even if the process exits before the first trial is written.
        (D/"eval-b2.once"/KEY).mkdir()
        b.run(dest, {42: path}, rows=rows)
        b.save(dest/"survivors.json", diagnostics(dest, rows, 42))


if __name__ == "__main__":
    main()

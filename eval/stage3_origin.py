"""Capture a Stage-1b replay at exactly step 2048 and compare it with the frozen export."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


ORIGIN = "38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca"


def capture(argv):
    from rl.tasks.supermimic.runners.supermimic_runner import SuperMimicRunner
    from rl.tasks.supermimic.train import main

    save = SuperMimicRunner.save_checkpoint

    def save_through_2048(self, *, export_onnx=True, step=None):
        paths = save(self, export_onnx=export_onnx, step=step)
        if step == 2048:
            # The launcher's finally block saves the same state once more.
            raise SystemExit(0)
        return paths

    SuperMimicRunner.save_checkpoint = save_through_2048
    main(argv)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(reference, replay, report):
    if digest(reference) != ORIGIN:
        raise ValueError("Unexpected reference policy")
    models = [onnx.load(p) for p in (reference, replay)]
    tensors = []
    for m in models:
        tensors.append({t.name: onnx.numpy_helper.to_array(t) for t in m.graph.initializer})
        del m.graph.initializer[:]
    if tensors[0].keys() != tensors[1].keys():
        raise ValueError("Different initializer names")
    errors = {}
    for name, a in tensors[0].items():
        b = tensors[1][name]
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError(f"Different initializer type or shape: {name}")
        errors[name] = float(np.max(np.abs(a.astype(float) - b.astype(float))))
    sessions = [ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                for p in (reference, replay)]
    rng = np.random.default_rng(42)
    action_errors = []
    for frame in np.linspace(0, 199, 32, dtype=int):
        obs = rng.standard_normal((1, 944)).astype(np.float32)
        inputs = {"obs": obs, "time_step": np.array([[frame]], dtype=np.float32)}
        outputs = [s.run(["actions"], inputs)[0] for s in sessions]
        action_errors.append(float(np.max(np.abs(outputs[0] - outputs[1]))))
    result = {
        "reference_sha256": ORIGIN, "replay_sha256": digest(replay),
        "graph_equal_excluding_initializers": models[0].graph == models[1].graph,
        "initializer_max_abs": errors,
        "action_max_abs_32_seed42_probes": max(action_errors),
        "replayed_training_files_sha256": {
            n: digest(replay.parents[1] / n) for n in ("actor.pt", "critic.pt", "world_model.pt")
        },
    }
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result["graph_equal_excluding_initializers"] and not any(errors.values())


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(sys.argv[2:])
    elif sys.argv[1] == "compare" and len(sys.argv) == 5:
        if not compare(*map(Path, sys.argv[2:])):
            sys.exit("Recovered export differs from the frozen iteration 2048")
    else:
        sys.exit("Use capture TRAIN_ARGS or compare REFERENCE REPLAY REPORT")

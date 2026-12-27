"""Single-factor nominal replay against the archived S2 SM-456 endpoints."""
import csv
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import benchmark as b
import stage2_backend as backend

VARIANTS = ("mx_integrator", "mx_ls_iterations", "mx_iter40", "mj_euler", "mj_ls50")
DEST = b.ROOT / "s4/solver"


def replay(args):
    variant, row, baseline, policy = args
    engine = variant[:2]
    dest = DEST / variant
    compile_model = backend.build_scene_model
    setup = b.setup

    def compile_variant(scene, sim):
        if sim.solver_iterations != 20:
            raise ValueError("unexpected solver")
        if variant == "mx_iter40":
            sim = backend.SimCfg(dt=sim.dt, solver_iterations=40,
                                 solver_tolerance=sim.solver_tolerance)
        else:
            xml = ET.parse(scene.file)
            opt = xml.find("option")
            # Remove only one ignored MJCF option. Leave the actual solver intact.
            del opt.attrib[variant[3:]]
            xml.write(scene.file, encoding="utf-8")
        return compile_model(scene, sim)

    def setup_variant(sim, case, mx):
        setup(sim, case, mx)
        opt = sim.model.opt
        if opt.integrator != b.mj.mjtIntegrator.mjINT_IMPLICITFAST or opt.ls_iterations != 10:
            raise ValueError("unexpected player options")
        if variant == "mj_euler":
            opt.integrator = b.mj.mjtIntegrator.mjINT_EULER
        if variant == "mj_ls50":
            opt.ls_iterations = 50

    with patch.object(backend, "build_scene_model", compile_variant), patch.object(
        b, "setup", setup_variant
    ):
        result = b.trial((dest, 456, policy, row, "nominal", engine, None))
    filename = f"456-{result['clip']}-nominal-{engine}.npz"
    origin = b.ROOT / "eval-sm-456" / filename
    if b.sha(origin) != baseline["trace"] or result["policy"] != baseline["policy"]:
        raise ValueError("baseline mismatch")
    with np.load(origin) as old, np.load(dest / filename) as new:
        q = old["qpos"]
        delta = np.abs(new["qpos"] - q)
        diverged = np.flatnonzero(delta.max(axis=1) > 0)
        i = int(baseline["first"] or len(q)) - 1
        with np.load(b.ROOT / row["file"]) as ref:
            dz = q[i, 2] - ref["body_pos_w"][i+1, 0, 2]
            qr = ref["body_quat_w"][i+1, 0]
            tilt = 2 * ((qr[1:3]**2).sum() - (q[i, 4:6]**2).sum())
    return dict(variant=variant, baseline_first=baseline["first"],
                baseline_dz_m=dz, baseline_up_delta=tilt,
                first_delta=int(diverged[0]+1) if len(diverged) else None,
                max_abs_q=float(delta.max()), **result)


if __name__ == "__main__":
    policy = b.final_policy("sm-456")[456]
    rows = b.locked("test")
    archive = Path(__file__).parent / "evidence/s2/sm-456/trials.csv"
    with archive.open() as f:
        orig = {(t["engine"], t["clip"]): t for t in csv.DictReader(f)
                if t["case"] == "nominal"}
    DEST.mkdir()
    for variant in VARIANTS:
        (DEST / variant).mkdir()
    jobs = [(v, r, orig[v[:2], Path(r["file"]).stem], policy)
            for v in VARIANTS for r in rows]
    with ProcessPoolExecutor(40, initializer=b.init_worker) as pool:
        data = list(pool.map(replay, jobs))
    with (DEST / "diagnosis.csv").open("x") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    for v in VARIANTS:
        group = [r for r in data if r["variant"] == v]
        print(v, "changed", sum(bool(r["first_delta"]) for r in group),
              "failed", sum(r["failed"] for r in group))

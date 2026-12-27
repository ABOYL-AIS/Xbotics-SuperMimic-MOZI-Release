"""Read-only verification of both original and controlled nominal trajectories."""
import csv

import numpy as np
import benchmark as b
from s4_solver import DEST, VARIANTS


def read_trace(folder, row, ref, model, scratch):
    trace = folder / f"456-{row['clip']}-nominal-{row['engine']}.npz"
    if b.sha(trace) != row["trace"]:
        raise ValueError(trace.name)
    with np.load(trace) as data:
        q = data["qpos"]
        np.testing.assert_array_equal(data["lag"], b.schedule("nominal", len(q)))
        np.testing.assert_array_equal(data["bodies"], ref["body_names"])
        bodies = [model.body(name).id for name in ref["body_names"]]
        xyz = np.empty_like(data["xyz"])
        for i, pose in enumerate(q):
            scratch.qpos[:] = pose
            b.mj.mj_kinematics(model, scratch)
            xyz[i] = scratch.xpos[bodies]
        np.testing.assert_allclose(xyz, data["xyz"], atol=1e-8)
    score = b.score(xyz, ref["body_pos_w"][1:], q[:,3:7], ref["body_quat_w"][1:,0])
    for k,v in score.items():
        if v is None:
            if row[k]:
                raise ValueError(k)
        else:
            np.testing.assert_allclose(v,float(row[k]),atol=1e-8)
    return q


if __name__ == "__main__":
    archive = b.REPO / "science/evidence"
    if b.sha(DEST / "diagnosis.csv") != b.sha(archive / "s4/diagnosis.csv"):
        raise ValueError("diagnosis changed")
    with (archive / "s4/diagnosis.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (archive / "s2/sm-456/trials.csv").open() as f:
        orig = {(t["engine"], t["clip"]): t for t in csv.DictReader(f)
                if t["case"] == "nominal"}
    model = b.mj.MjModel.from_xml_path(str(b.robot.XML))
    scratch = b.mj.MjData(model)
    refs = {r["name"][:-4]: r for r in b.locked("test")}
    todo = {(v,c) for v in VARIANTS for c in refs}
    policy = b.sha(b.final_policy("sm-456")[456])
    traces = {}
    for row in rows:
        v, c, e = row["variant"], row["clip"], row["engine"]
        todo.remove((v,c))
        old = orig[e,c]
        if (e != v[:2] or row["case"] != "nominal" or row["seed"] != "456"
                or row["policy"] != policy or row["baseline_first"] != old["first"]
                or int(row["n_steps"]) != refs[c]["steps"]):
            raise ValueError("mispaired")
        with np.load(b.ROOT / refs[c]["file"]) as ref:
            if (e,c) not in traces:
                traces[e,c] = read_trace(b.ROOT/"eval-sm-456",old,ref,model,scratch)
            q = traces[e,c]
            i = int(old["first"] or len(q))-1
            dz = q[i,2]-ref["body_pos_w"][i+1,0,2]
            up = 2*((ref["body_quat_w"][i+1,0,1:3]**2).sum()-(q[i,4:6]**2).sum())
            np.testing.assert_allclose([dz, up], [float(row["baseline_dz_m"]),
                                                  float(row["baseline_up_delta"])])
            delta = np.abs(read_trace(DEST/v,row,ref,model,scratch) - q)
            first = np.flatnonzero(delta.max(axis=1))
            if (float(row["max_abs_q"]) != delta.max()
                    or row["first_delta"] != (str(first[0]+1) if len(first) else "")):
                raise ValueError("divergence")
    if todo:
        raise ValueError("incomplete")
    print("PASS", len(traces), "originals", len(rows), "controls")

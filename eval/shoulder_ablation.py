"""Isolate the Stage-0 left shoulder discrepancy with the original torque sequence."""

import argparse
import csv
import gzip
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import motrixsim as mtx
import mujoco as mj
import numpy as np

from open_loop_parity import NAMES, STEPS, Motrix, Mujoco, dump, robot, save_scene, sine_wave

SHOULDER = NAMES.index("left_shoulder_pitch")


@dataclass(frozen=True)
class Case:
    name: str
    ground: bool = True
    self_contact: bool = True
    limits: bool = True
    frictionloss: bool = True
    mx_tol: float | None = None
    mj_tol: float = 1e-8


CASES = [
    Case("original"),
    Case("no_ground", ground=False),
    Case("no_self", self_contact=False),
    Case("no_contacts", ground=False, self_contact=False),
    Case("no_contacts_limits", ground=False, self_contact=False, limits=False),
    Case("unconstrained", ground=False, self_contact=False, limits=False, frictionloss=False),
    Case("matched_loose", mj_tol=1e-4),
    Case("matched_tight", mx_tol=1e-8),
    Case("tight_no_ground", ground=False, mx_tol=1e-8),
    Case("tight_no_self", self_contact=False, mx_tol=1e-8),
    Case("tight_no_contacts", ground=False, self_contact=False, mx_tol=1e-8),
]


def scene_variant(scene, original, case):
    tree = ET.fromstring(original)
    if not case.ground:
        tree.find("./worldbody/geom[@name='floor']").set("pos", "0 0 -7")
    if not case.self_contact:
        for geom in tree.findall(".//geom"):
            if geom.get("contype", "1") != "0":
                # Robot meshes still collide with the plane, never each other.
                floor = geom.get("name") == "floor"
                geom.set("contype", "2" if floor else "1")
                geom.set("conaffinity", "1" if floor else "2")
    for joint in tree.findall(".//joint[@range]"):
        if not case.limits:
            joint.set("limited", "false")
            del joint.attrib["range"]
        if not case.frictionloss:
            joint.set("frictionloss", "0")
    scene.write_bytes(ET.tostring(tree) if not all(
        (case.ground, case.self_contact, case.limits, case.frictionloss)
    ) else original)


def compare_parameters(a, b):
    errors = {}

    def compare(field, left, right):
        errors.setdefault(field, []).append(float(np.max(np.abs(np.asarray(left) - right))))

    for j, k in zip(a.joints, b.joints):
        idx = int(j.dofadr[0])
        compare("axis", j.axis, k.axis)
        compare("range_rad", j.range, k.range)
        for field in ("damping", "armature", "frictionloss"):
            compare(field, getattr(a.model, "dof_" + field)[idx], getattr(k, field))
        motor = b.model.get_actuator(j.name)
        src = a.model.actuator(j.name)
        assert src.trnid[0] == j.id and motor.target_name == j.name
        assert not src.ctrllimited[0] and motor.ctrl_range is None
        assert not src.forcelimited[0] and motor.force_range is None
        np.testing.assert_equal(src.gear, [1, 0, 0, 0, 0, 0])
        compare("drive_gain", src.gainprm[0], motor.get_gain_override(b.data))
        compare("drive_bias", src.biasprm[0], motor.get_bias_override(b.data))
    for i in range(1, a.model.nbody):
        body = a.model.body(i)
        link = b.model.get_link(body.name)
        compare("mass_kg", body.mass, link.mass)
        compare("com_m", body.ipos, link.center_of_mass)
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, body.iquat)
        rot = rot.reshape(3, 3)
        tensor = rot @ np.diag(body.inertia) @ rot.T
        compare("inertia_kg_m2", tensor[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)],
                link.get_inertia_override(b.data))
    for i in range(a.model.ngeom):
        geom = a.model.geom(i)
        if geom.contype[0]:
            other = b.model.get_geom(geom.name)
            compare("geom_friction", geom.friction, other.friction)
            assert (geom.contype[0], geom.conaffinity[0]) == (
                other.collision_group, other.collision_affinity)
    return {field: max(values) for field, values in errors.items()}


class ContactPairs:
    """Report active geometry pairs from each actual or counterfactual endpoint."""

    def __init__(self, a, b):
        names = [a.model.geom(i).name for i in range(a.model.ngeom) if a.model.geom_contype[i]]
        self.pairs = list(combinations(sorted(names), 2))
        self.read = b.model.compile_query(
            {"hits": mtx.query.GeomPairCollision(self.pairs)}
        ).allocate(b.contact_data)

    def motrix(self, b, pos):
        b.contact_data.set_dof_pos(pos, b.model)
        b.model.forward_kinematic(b.contact_data)
        self.read.execute(b.contact_data)
        return {self.pairs[i] for i in np.flatnonzero(self.read["hits"].ravel())}

    def mujoco(self, a):
        return {tuple(sorted(a.model.geom(int(i)).name for i in pair)) for pair in a.data.contact.geom}


def encoded(pairs):
    return "|".join("+".join(pair) for pair in sorted(pairs))


def run_case(scene, case, writer, reference):
    a, b = Mujoco(scene), Motrix(scene, solver_tolerance=case.mx_tol)
    a.model.opt.tolerance = case.mj_tol
    for eng in (a, b):
        eng.pose(robot.HOME_POLICY, [0, 0, robot.home_height()], np.array([0., 0., 0., 1.]))
    pairs = ContactPairs(a, b)
    shoulder, all_joint_errors = [], []
    same_pose_mismatches = ground_steps = self_steps = 0
    for k in range(STEPS):
        torque = 0.08 * sine_wave(k)
        for eng in (a, b):
            eng.step(torque)
        qa, va, xa, ra = a.state()
        qb, vb, xb, rb = b.state()
        if case.name == "original":
            np.testing.assert_allclose(qa, reference[k, :, 0], atol=1e-11, rtol=0)
            np.testing.assert_equal(qb, reference[k, :, 1].astype(np.float32))
        hits_a = pairs.mujoco(a)
        hits_b = pairs.motrix(b, b.data.dof_pos)
        at_a = b.data.dof_pos.copy()
        at_a[0, :7], at_a[0, b.qids] = np.r_[xa, ra], qa
        hits_at_a = pairs.motrix(b, at_a)
        same_pose_mismatches += hits_at_a != hits_a
        contacts = hits_a | hits_b
        ground_steps += any("floor" in p for p in contacts)
        self_steps += any("floor" not in p for p in contacts)
        delta = np.asarray_chkfinite(qb - qa)
        all_joint_errors.append(delta)
        shoulder.append(delta[SHOULDER])
        writer.writerow([case.name, k+1, (k+1)*robot.DT, torque[SHOULDER],
                         qa[SHOULDER], qb[SHOULDER], va[SHOULDER], vb[SHOULDER],
                         *xa, *ra, *xb, *rb, encoded(hits_a), encoded(hits_b), encoded(hits_at_a)])
    if (not case.ground and ground_steps) or (not case.self_contact and self_steps):
        raise RuntimeError(f"{case.name}: contact mask or floor isolation failed")
    return {
        "mj_mx_tolerance": [a.model.opt.tolerance, b.model.options.solver_tolerance],
        "mj_mx_iterations": [a.model.opt.iterations, b.model.options.max_iterations],
        "shoulder_mx_minus_mj_step244_rad": shoulder[243],
        "peak_abs_shoulder_rad": max(abs(x) for x in shoulder),
        "all_joints_rmse_rad": np.sqrt(np.mean(np.square(all_joint_errors))),
        "ground_steps_either_engine": ground_steps, "self_steps_either_engine": self_steps,
        "pair_mismatch_steps_at_mj_pose": same_pose_mismatches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    dest = parser.parse_args().output / "shoulder"
    dest.mkdir()
    archive = Path(__file__).parent / "records/stage0-1b5653c/sine_torque.csv.gz"
    with gzip.open(archive, "rt") as f:
        rows = list(csv.DictReader(f))
    assert [r["joint"] for r in rows] == list(NAMES) * STEPS
    reference = np.array([[float(r["mj_q_rad"]), float(r["mx_q_rad"])] for r in rows]).reshape(STEPS, 19, 2)
    with tempfile.TemporaryDirectory() as tmp, gzip.open(dest / "endpoints.csv.gz", "wt", newline="") as f:
        scene = save_scene(Path(tmp) / "mjcf")
        original = scene.read_bytes()
        a, b = Mujoco(scene), Motrix(scene)
        dump(dest / "parameters.json", compare_parameters(a, b))
        writer = csv.writer(f)
        writer.writerow(["case", "step", "time_s", "shoulder_tau_Nm", "mj_q", "mx_q", "mj_v", "mx_v",
                         *(f"{e}_{n}" for e in ("mj", "mx") for n in ("x","y","z","qx","qy","qz","qw")),
                         "mj_pairs", "mx_pairs", "mx_pairs_at_mj_pose"])
        results = {}
        for case in CASES:
            scene_variant(scene, original, case)
            results[case.name] = run_case(scene, case, writer, reference)
        dump(dest / "results.json", results)


if __name__ == "__main__":
    main()

"""Locked, single-use SM-512 evaluation. No legacy control keys or output paths."""
import argparse
import json

import s7_sm512_final as final
from s7_sm512_final import require

TEST = "3ab897713584f445add71734b9552231a4ed09e6116d5be0dae955133dccccd2"
POLICIES = {
    42: "fc4154ece0de4f4e7b9f33590a214724d432da0a2b89f1afac9c517512cbde68",
    123: "5a2676efd9a2d69319d20e8ca16263826664fff54fedae043899eda70b99eed3",
    456: "6c2663638bbd91fa9a08ce7f64e0bf6d4cf024e52db07237a10e901a5dc2547f",
}


def approved():
    report = json.loads(final.ARCHIVE.read_bytes())
    final.validate(report)
    jobs = report["jobs"]
    require({int(s): r["files"]["policy.onnx"] for s, r in jobs.items()} == POLICIES,
            "released policy set")
    require(final.digest(final.HERE / "s7locks/test.json") == TEST, "test lock")
    return jobs


def fresh(root):
    require(not any(root.glob("eval-sm512*")), "SM-512 output or attempt exists")


def endpoints(root):
    jobs = approved()
    paths = {}
    for seed, sha in POLICIES.items():
        folder, logs, row = final.receipt(root, seed)
        job = jobs[str(seed)]
        require(all(job[k] == v for k, v in row.items()) and row["files"]["policy.onnx"] == sha,
                "released endpoint mismatch")
        sizes = {k: v for k, v in job["shapes"].items() if k != "world_hidden"}
        final.account((logs / "run.log").read_text().splitlines(),
                      (folder / "train.jsonl").read_bytes(), job["job"], sizes)
        paths[seed] = folder / "policy.onnx"
    return paths


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("preflight", "evaluate", "verify"))
    cli.add_argument("seed", nargs="?", type=int, choices=POLICIES)
    args = cli.parse_args()
    seed = args.seed
    require((seed is None) == (args.mode == "preflight"), "seed required only for evaluate/verify")
    from s7_eval import D, PLAN, b, diagnostics, inputs, verify_trials

    if seed is None:
        fresh(D)
    paths = endpoints(D)
    plan, rows = inputs()
    require(plan["locks"]["test.json"] == TEST and list(paths) == plan["seeds"]
            and len(plan["cases"]) == 5, "population")
    for s, path in paths.items():
        actor = b.SuperMimicOnnxBundle(path, b.ROOT / rows[0]["file"])
        b.contract(actor, "PGA")
        require(actor.meta["run_name"] == f"sm512-{s}" and actor.meta["motion_sha256"] == final.MOTION
                and actor.num_frames == rows[0]["steps"] + 1 and b.sha(path) == POLICIES[s],
                "actor identity")
    print(json.dumps(dict(test=TEST, policies=POLICIES), sort_keys=True), flush=True)
    if seed is None:
        return
    key = f"sm512-{seed}"
    dest = D / ("eval-" + key)
    policies = {seed: paths[seed]}
    if args.mode == "evaluate":
        # Keep the attempt marker on every exit, including partial failures.
        (D / "eval-sm512.once" / key).mkdir()
        b.run(dest, policies, rows=rows)
        b.save(dest / "survivors.json", diagnostics(dest, rows, seed))
    else:
        verify_trials(rows, dest, policies, 531826)
        require(diagnostics(dest, rows, seed) == json.loads((dest / "survivors.json").read_bytes()),
                "survivor mismatch")
        print("S7 VERIFIED", key, PLAN)


if __name__ == "__main__":
    main()

"""Match complete S3 arms to the prior S2 policies without pooling seeds."""

import argparse
import sys
from statistics import mean

from report import CONDITIONS, E
from s2 import indexed, scores, write_csv


def compare(before, after):
    """Both tables have passed scores(), including the shared test manifest."""
    if before.keys() != after.keys() or len(before) != 130:
        raise ValueError("unpaired trials")
    for case in CONDITIONS:
        for engine in ("mj", "mx"):
            pairs = [
                (before[k], after[k]) for k in before if k[:2] == (case, engine)
            ]
            if len(pairs) != 13 or any(
                a["seed"] != b["seed"] or a["n_steps"] != b["n_steps"]
                for a, b in pairs
            ):
                raise ValueError("unpaired seed or horizon")
            outcomes = [(a["failed"], b["failed"]) for a, b in pairs]
            yield {
                "case": case,
                "engine": engine,
                "n": len(pairs),
                "new_failures": outcomes.count(("0", "1")),
                "recovered": outcomes.count(("1", "0")),
                "both_failed": outcomes.count(("1", "1")),
                "both_survived": outcomes.count(("0", "0")),
                **{
                    "delta_" + metric: mean(
                        float(b[metric]) - float(a[metric]) for a, b in pairs
                    )
                    for metric in (
                        "survival_s", "g_mpjpe_mm", "mpjpe_mm", "vel_mm_s", "acc_mm_s2"
                    )
                },
            }


def contrasts(arm):
    def verified(phase, policy, seed):
        base = E / phase
        list(scores(base / f"{policy}-{seed}", base))
        return indexed(base, policy, seed)

    for seed in (42, 123, 456):
        after = verified("s3", arm, seed)
        for baseline in (("sm", "mx") if arm == "kl" else ("sm",)):
            before = verified("s2", baseline, seed)
            for row in compare(before, after):
                yield {"arm": arm, "baseline": baseline, "seed": seed, **row}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=("kl", "dr", "short"))
    args = cli.parse_args()
    # Emit nothing until all three seeds and their baselines have passed.
    write_csv(sys.stdout, list(contrasts(args.arm)))

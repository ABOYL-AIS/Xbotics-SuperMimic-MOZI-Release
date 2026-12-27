"""Join on the frozen clip/delay keys and plot deployment metrics from the paired reports."""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

VERSIONS = ("v1", "v2")
ENGINES = {"mj": "MuJoCo", "mx": "MotrixSim"}
COLORS = {"v1": "#385780", "v2": "#008072"}


def compare(out):
    joined, summary = [], []
    for suite, size in (("base", 15), ("held", 12)):
        cases = {}
        for version in VERSIONS:
            report = json.loads((out / version / suite / "paired.json").read_text())
            trials = report["trials"]
            if len(trials) != size or report["verified_mj_frames"] != size * 200:
                raise ValueError("Missing trials")
            for trial in trials:
                key = (trial["clip"], trial["delay_ms"])
                row = cases.setdefault(key, dict(suite=suite, clip=key[0], delay_ms=key[1]))
                if f"{version}_mj_success" in row:
                    raise ValueError("Duplicate case")
                for engine in ENGINES:
                    for metric, value in trial[engine].items():
                        row[f"{version}_{engine}_{metric}"] = value
                for foot, count in zip(("right", "left"), trial["contact_xor_RL_of_1000"], strict=True):
                    row[f"{version}_contact_xor_{foot}"] = count
            for engine in ENGINES:
                summary.append(dict(suite=suite, version=version, engine=engine, trials=size,
                                    survived=sum(t[engine]["survived"] for t in trials),
                                    success=sum(t[engine]["success"] for t in trials)))
        if len(cases) != size:
            raise ValueError("Unpaired clip or delay")
        joined.extend(cases.values())
    for name, rows in (("comparison.csv", joined), ("summary.csv", summary)):
        with (out / name).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return joined, summary


def plot(out, joined, summary):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), width_ratios=[4, 6])
    fig.subplots_adjust(left=.085, right=.97, top=.81, bottom=.16, hspace=.5, wspace=.22)
    fig.text(.055, .935, "SuperMimic  /  27 paired cases per engine", size=19, weight="bold")
    fig.text(.055, .883, "Five base clips and four held-out clips   •   4 seconds per rollout", size=11)
    for (engine, label), (counts, walk) in zip(ENGINES.items(), axes, strict=True):
        counts.set_title(label + "   /   Trials", loc="left", weight="bold")
        walk.set_title(label + "   /   Horizontal root RMSE (m)", loc="left", weight="bold")
        for ax in (counts, walk):
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dae3e7")
            ax.tick_params(length=0, pad=6)
        for version, offset in zip(VERSIONS, (-.18, .18), strict=True):
            totals = [r for r in summary if r["engine"] == engine and r["version"] == version]
            heights = [r[metric] for r in totals for metric in ("survived", "success")]
            bars = counts.bar(np.arange(4) + offset, heights, .34, color=COLORS[version], label=version.upper())
            counts.bar_label(bars, padding=2)
            xy = [r[f"{version}_{engine}_xy_rmse_m"] for r in joined
                  if r["clip"] in ("02_slow_walk", "h02_walk")]
            walk.bar(np.arange(6) + offset, xy, .34, color=COLORS[version])
        counts.set_ylim(0, 17)
        counts.set_yticks([0, 5, 10, 15])
        counts.set_xticks(range(4), ["Survive\n/15", "Track\n/15", "Survive\n/12", "Track\n/12"])
        walk.axhline(.08, color="#ad4a26", ls="--", lw=1.5)
        walk.set_xticks(range(6), ["16", "24", "32", "16", "24", "32"])
        walk.axvline(2.5, lw=1, color="#bdcace")
        walk.set_xlabel("Base slow walk (ms)                 Held-out walk (ms)")
    top = max(a.get_ylim()[1] for a in axes[:, 1])
    for ax in axes[:, 1]:
        ax.set_ylim(0, top)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(.97, .965), fontsize=12)
    fig.text(.055, .035, "Dashed line: 0.08 m XY goal. Tracking requires survival, 3D root RMSE ≤ 0.08 m and joint RMSE ≤ 0.30 rad.",
             fontsize=10, color="#3a4e60")
    fig.savefig(out / "comparison.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    plot(folder, *compare(folder))

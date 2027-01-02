"""100STYLE source lock and selection rules. Standard library only."""
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = "2c3b4017f8e2397ee6904c9b9f43551d8b426d39ddc3558d121fee9e55cb2d58"
MOVES = ("BR", "BW", "FR", "FW", "ID", "SR", "SW", "TR1")
LIMITS = {
    "mean_ik_deg": 25, "p95_ik_deg": 65, "peak_rad_s": 32,
    "p999_rad_s": 15, "fk_m": 1e-5, "fk_quat": 1e-5,
    "sole_m": 1e-5, "limit_rad": 1e-6, "unsupported": 0.5,
    "inverted": 0, "short": 0,
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def assignment(styles):
    styles = set(styles)
    if len(styles) != 100:
        raise ValueError("expected 100 styles")
    ordered = sorted(styles, key=lambda s: sha(("AIS-242/S7/v1/" + s).encode()))
    return {s: "test" if i < 20 else "train" for i, s in enumerate(ordered)}


def pilot(splits):
    train = [s for s in splits if splits[s] == "train"]
    train.sort(key=lambda s: sha(("pilot/" + s).encode()))
    return {s + "_" + MOVES[i % len(MOVES)] for i, s in enumerate(train[:50])}


def catalog(z):
    def csv_rows(name):
        return list(csv.DictReader(z.read("100STYLE/" + name).decode("utf-8-sig").splitlines()))

    styles = [r["Style Name"] for r in csv_rows("Dataset_List.csv")]
    cuts = {r["STYLE_NAME"]: r for r in csv_rows("Frame_Cuts.csv")}
    if len(styles) != 100 or set(styles) != set(cuts):
        raise ValueError("inconsistent style labels")
    splits = assignment(styles)
    samples = pilot(splits)
    rows = []
    for path in sorted(z.namelist()):
        if not path.startswith("100STYLE/") or not path.endswith(".bvh"):
            continue
        style, movement = Path(path).stem.split("_")
        if (not re.fullmatch(r"[A-Za-z0-9-]+", style)
                or movement not in (*MOVES, "TR2", "TR3")
                or path != f"100STYLE/{style}/{style}_{movement}.bvh"):
            raise ValueError(path)
        start, stop = (int(cuts[style][movement + suffix]) for suffix in ("_START", "_STOP"))
        rows.append(dict(name=Path(path).name, style=style, split=splits[style], path=path,
                         start=start, stop=stop, pilot=Path(path).stem in samples))
    if (len(rows) != 810 or len({r["name"] for r in rows}) != 810
            or sum(r["pilot"] for r in rows) != 50):
        raise ValueError("invalid source inventory")
    return rows


def reject(metrics):
    import math
    if set(metrics) != set(LIMITS) or not all(math.isfinite(v) and v >= 0 for v in metrics.values()):
        raise ValueError("incomplete or nonfinite metrics")
    return sorted(k for k, v in metrics.items() if v > LIMITS[k])


def manifests(records):
    """Refuse omissions, split leakage and duplicates before emitting accepted clips."""
    splits = assignment(r["style"] for r in records)
    samples = pilot(splits)
    for key in ("name", "sha256", "npz", "trajectory"):
        if len({r[key] for r in records}) != 810 or len(records) != 810:
            raise ValueError("duplicate or missing " + key)
    out = {"train": [], "test": []}
    for r in sorted(records, key=lambda x: x["name"]):
        style, name = r["style"], r["name"]
        split = splits[style]
        if (r["split"] != split or r["pilot"] != (Path(name).stem in samples)
                or not name.startswith(style + "_") or r["path"] != f"100STYLE/{style}/{name}"
                or not re.fullmatch(r"[A-Za-z0-9-]+_(BR|BW|FR|FW|ID|SR|SW|TR[123])\.bvh", name)
                or not 0 <= r["start"] < r["stop"] <= r["frames"]
                or r["steps"] != round(((r["stop"]-r["start"]-1)/60)*50)
                or any(not re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("sha256","npz","trajectory"))
                or r["reject"] != reject(r["metrics"])):
            raise ValueError("invalid lock row " + name)
        if not r["reject"]:
            out[split].append({k: r[k] for k in ("name", "style", "sha256", "npz", "steps",
                                                 "start", "stop", "frames", "split")} |
                              {"file": f"{split}/{Path(name).stem}.npz"})
    if sum(r["pilot"] for r in records) != 50 or not all(out.values()):
        raise ValueError("incomplete split")
    return out

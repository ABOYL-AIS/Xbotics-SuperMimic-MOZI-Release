"""Offline archive, timing and evidence checks. Optional raw check needs lab NumPy."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
REC = HERE.parent
ROOT = REC.parents[1]
SILENT = "showcase_e7.mp4"
VOICED = "showcase_e7_voiced.mp4"
AUDIO = "showcase_e7_audio.m4a"
SRT = "showcase_e7_voiced.srt"
PREVIEW = "preview_e7.mp4"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def raw_check(out, shots):
    import numpy as np
    double_support = {"mj": [], "mx": []}
    for shot in shots.values():
        if shot.get("phase") in (None, "v1"):
            continue
        src = out/shot["phase"]/"evaluation"/shot["key"]/shot["suite"]
        assert sha(src/"frames.csv.gz") == shot["frames"]
        assert sha(src/"refs"/(shot["clip"]+".npz")) == shot["reference"]
    split = json.loads((REC/"e7/split.json").read_text())
    total = over = 0
    peak = (0,)
    for key in ("PGA-42", "PGA-123", "PGAH-42", "PGAH-123"):
        for suite in ("base", "held", "video"):
            base = out/"e7/evaluation"/key/suite
            refs = {}
            for entry in split[suite]["clips"]:
                clip = entry["clip"]
                f = base/"refs"/(clip+".npz")
                assert sha(f) == entry["npz_sha256"]
                with np.load(f) as data:
                    refs[clip] = data["body_pos_w"][:, 0, :]
            with gzip.open(base/"frames.csv.gz", "rt") as f:
                for x in csv.DictReader(f):
                    step = int(x["step"])
                    if (key, suite, x["clip"], x["delay_ms"]) == ("PGA-42", "video", "single_leg", "24"):
                        double_support[x["backend"]].append(x["right_contact"] == x["left_contact"] == "1")
                    xyz = np.array([float(x["root_"+n]) for n in "xyz"])
                    mm = 1000*np.linalg.norm(xyz-refs[x["clip"]][step])
                    peak = max(peak, (float(mm), key, x["clip"], x["delay_ms"], x["backend"], step))
                    total += 1
                    over += int(mm > 80)
    assert (total, over, round(peak[0], 3)) == (57600, 1583, 112.975)
    assert peak[1:] == ("PGA-123", "h04_run", "32", "mx", 61)
    assert {k: (sum(v), len(v)) for k, v in double_support.items()} == {"mj": (149, 200), "mx": (199, 200)}
    print("Raw frames, above 80 mm, peak:", total, over, peak)


def check_shots(shots):
    assert sha(REC/"stage0c-1f20906/sine_torque.csv.gz") == shots["pulse"]["frames"]
    assert sha(REC/"stage0c-1f20906/sine_torque-base.csv") == shots["pulse"]["base"]
    v1 = rows(REC/"wp3-df3f1fd/v1.csv")
    assert len(v1) == 36 and sum(t["mj_success"] == t["mx_success"] == "1" for t in v1) == 18
    for name, s in shots.items():
        assert max(s["bounds"]) < .93
        if name == "pulse":
            continue
        assert s["delay"] == (32 if name == "peak" else 24)
        phase = s["phase"]
        if phase == "v1":
            folder = REC/("stage2-2bc2d70" if name == "slow" else "stage4-1ae55bd")
            assert sha(folder/"frames.csv.gz") == s["frames"]
            assert json.loads((folder/"paired.json").read_text())["policy_sha256"] == s["policy"]
            t, = [r for r in v1 if r["clip"] == s["clip"] and r["delay_ms"] == "24"]
        else:
            t, = [r for r in rows(REC/phase/"trials.csv") if r["key"] == s["key"]
                  and r["clip"] == s["clip"] and int(r["delay"]) == s["delay"]]
            u, = [r for r in rows(REC/phase/"summary.csv") if r["key"] == s["key"] and r["suite"] == s["suite"]]
            assert u["policy_sha256"] == s["policy"]
        lock = json.loads((REC/"e7/split.json").read_text())[s["suite"]]["clips"]
        assert [r["npz_sha256"] for r in lock if r["clip"] == s["clip"]] == [s["reference"]]
        for b in ("mj", "mx"):
            a = s[b]
            assert abs(a["root"]-float(t[b+"_root_rmse_m"])) < 1e-9
            assert abs(a["joint"]-float(t[b+"_joint_rmse_rad"])) < 1e-9
            assert a["success"] == (t[b+"_success"] in ("1", "True"))
            assert a["fall"] == ({"mj": 57, "mx": 44}[b] if name == "fall" else None)
            if "cm" in a:
                assert abs(a["cm"]-float(t[b+"_cm"])) < 1e-4
    mx = shots["peak"]["mx"]
    assert (mx["peak_step"], round(mx["peak_mm"], 3), round(mx["root"]*1000, 3)) == (61, 112.975, 55.222)
    scores = {r["key"]: int(r["success"]) for r in rows(REC/"e7/comparison.csv")}
    for arm, wanted in {"C": [30, 33], "YL": [33, 30], "PGA": [36, 36], "PGAH": [36, 36]}.items():
        assert [scores[f"{arm}-{seed}"] for seed in (42, 123)] == wanted
    t = rows(REC/"e7/trials.csv")
    assert len(t) == 144 and all(r["both_success"] == "True" for r in t)
    assert round(1000*(.08-max(float(r[b+"_root_rmse_m"]) for r in t for b in ("mj", "mx"))), 3) == 11.164
    assert round(.3-max(float(r[b+"_joint_rmse_rad"]) for r in t for b in ("mj", "mx")), 5) == .02268


def check_subtitles(cuts, script):
    def millis(stamp):
        h, m, s, ms = map(int, re.fullmatch(r"(\d\d):([0-5]\d):([0-5]\d),(\d{3})", stamp).groups())
        return ((h*60 + m)*60 + s)*1000 + ms

    spoken = re.findall(r"^\| \d\d:\d\d–\d\d:\d\d \| [^|]+ \| ([^|]+) \|$", script, re.M)
    cues = (HERE/SRT).read_text(encoding="utf-8").strip().split("\n\n")
    for i, (cue, cut, line) in enumerate(zip(cues, cuts, spoken, strict=True), 1):
        number, interval, *body = cue.splitlines()
        start, end = map(millis, interval.split(" --> "))
        assert cut["start"]*1000 <= start < end <= cut["end"]*1000, interval
        assert number == str(i) and "".join(body) == line, i
    assert "缩幅单腿参考" in spoken[19] and "没验证持续单脚支撑" in spoken[20]


def check_streams(ffmpeg, media, mux):
    def extract(name, stream, *flags):
        return subprocess.check_output([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
                                        "-i", str(media/name), "-map", "0:"+stream+":0", *flags, "-"])

    for kind, original, field in (("v", SILENT, "video_stream_sha256"), ("a", AUDIO, "audio_stream_sha256")):
        for name in (original, VOICED):
            # Hash packet payloads directly, independent of FFmpeg's streamhash output format.
            packets = extract(name, kind, "-c", "copy", "-f", "data")
            assert hashlib.sha256(packets).hexdigest() == mux[field], name
    # FFmpeg adds a blank separator after the final cue.
    sub = extract(VOICED, "s", "-f", "srt").decode().rstrip("\r\n")
    assert sub.splitlines() == (HERE/SRT).read_text(encoding="utf-8").splitlines()
    frames = extract(SILENT, "v", "-fps_mode", "passthrough", "-f", "framemd5")
    assert sum(not line.startswith(b"#") for line in frames.splitlines()) == mux["framemd5_equal_frames"]
    assert frames == extract(VOICED, "v", "-fps_mode", "passthrough", "-f", "framemd5")
    print("Matched H.264 and AAC packets, embedded subtitles and 7600 decoded frames")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", type=Path)
    parser.add_argument("--ffmpeg", help="FFmpeg executable for stream and frame comparisons with --media")
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    if args.ffmpeg and not args.media:
        parser.error("--ffmpeg requires --media")
    if not __debug__:
        raise RuntimeError("Run without -O")
    v = json.loads((HERE/"video.json").read_text())
    cuts = v["cuts"]
    docs = ["README.md", "docs/ONE_PAGE_SUMMARY.md", "docs/PRESENTATION_SCRIPT_3MIN.md"]
    def stamp(t):
        return f"{t//60:02}:{t%60:02}"
    script = (ROOT/docs[-1]).read_text()
    assert re.findall(r"^\| (\d\d:\d\d–\d\d:\d\d) \|", script, re.M) == [
        stamp(c["start"])+"–"+stamp(c["end"]) for c in cuts]
    assert len(cuts) == 23 and cuts[0]["start"] == 0 and cuts[-1]["end"] == 152
    assert all(a["end"] == b["start"] for a, b in zip(cuts, cuts[1:]))
    assert [next(c["start"] for c in cuts if c["act"] == act) for act in range(1, 5)] == [0, 24, 72, 136]
    for c in cuts:
        if c["act"] < 4:
            dt = .004 if c["name"] == "pulse" else .02
            assert c["steps"]*dt == (c["end"]-c["start"])*c["speed"]
            assert c["view"] < len(v["inputs"][c["name"]]["views"])
    check_shots(v["inputs"])
    for path in docs:
        body = (ROOT/path).read_text()
        for token in ("36/36", "946", "944", "11.164", "0.02268", "112.975", "历史留出", "真机",
                      "L1", "L2", "L3", "L4"):
            assert token in body, (path, token)
        for url in re.findall(r"\]\(([^)]+)\)", body.split("### 分阶段复跑")[0]):
            if "://" not in url:
                assert ((ROOT/path).parent/url.split("#")[0]).is_file(), url
    for line in (HERE/"manifest.sha256").read_text().splitlines():
        digest, path = line.split("  ")
        assert sha(ROOT/path) == digest, path
    check_subtitles(cuts, script)
    files = v["files"]
    assert set(files) == {SILENT, VOICED, PREVIEW, AUDIO, SRT}
    assert files[SRT]["cues"] == len(cuts) and sha(HERE/SRT) == files[SRT]["sha256"]
    assert files[AUDIO]["seconds"] == 152 and files[AUDIO]["codec"] == files[VOICED]["audio"] == "aac"
    assert files[VOICED]["subtitles"] == "mov_text" and files[VOICED]["language"] == files[SRT]["language"] == "zho"
    assert v["mux"]["framemd5_equal_frames"] == 7600
    for name, rate in ((SILENT, 50), (VOICED, 50), (PREVIEW, 25)):
        rec = files[name]
        assert rec["size"] == ([1600, 900] if rate == 50 else [1024, 576])
        assert rec["fps"] == rate and rec["frames"] == rate*152 and rec["seconds"] == 152
        assert rate == 50 or rec["bytes"] < 10_000_000
    for name, rec in files.items():
        assert re.fullmatch("[0-9a-f]{64}", rec["sha256"]), name
        if args.media:
            p = args.media/name
            if name == PREVIEW and not p.exists():
                print("Optional silent preview absent, checking the four master archive files")
                continue
            assert p.stat().st_size == rec["bytes"] and sha(p) == rec["sha256"], name
    if args.ffmpeg:
        check_streams(args.ffmpeg, args.media, v["mux"])
    if args.raw:
        raw_check(args.raw, v["inputs"])
    print("Verified 23 cuts and cues, 152 seconds, paired scores, 13 sources and three documents",
          "+ media digests" if args.media else "(metadata only)")


if __name__ == "__main__":
    main()

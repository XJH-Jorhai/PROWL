"""Nominal 10 m RG142 sensitivity check, for the 35-point survey only.
HUBER+SUHNER RG_142_B/U, item 22510037, DOC-0000177741 AW p.2.
The model is representative. Neither the assembly nor the antenna was calibrated.
"""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def loss(mhz):
    ghz = mhz / 1000
    return 10 * (0.3956 * math.sqrt(ghz) + 0.0645 * ghz)


def check(dest):
    src = json.loads((ROOT / "data/manifests/u200_lab_35tiles_v1.json").read_bytes())

    def read(key):
        path = ROOT / src["analysis_dir"] / key
        assert hashlib.sha256(path.read_bytes()).hexdigest() == src["sources"][key]
        with path.open(encoding="utf-8-sig", newline="") as fp:
            return list(csv.DictReader(fp))

    pts = {int(x["segment"]): x for x in read("gemini/points.csv")}
    frames = read("gemini/frames.csv")
    assert len(pts) == 140 and len(frames) == 3259
    rows = []
    worst = 0.0
    factors = {}
    pairs = 0
    for f in frames:
        p = pts[int(f["segment"])]
        ch = int(p["ch"])
        mhz = float(p["center_mhz"])
        gain = float(p["gain_db"])
        assert mhz == 2407 + 5 * ch
        rel = float(f["rel_db"])
        assert abs(float(f["power_dbfs"]) - gain - rel) < 2e-6
        L = loss(mhz)
        factors[ch] = (mhz, gain, L, gain - L)
        rows.append((f["frame"], f["segment"], ch, rel, L, rel + L))
    for ch in (1, 5, 6, 11):
        # All unordered same-channel pairs of segment medians with detections.
        vals = [
            float(p["rel_db"])
            for p in pts.values()
            if int(p["ch"]) == ch and int(p["preambles"])
        ]
        d = factors[ch][2]
        for i, u in enumerate(vals):
            for v in vals[:i]:
                pairs += 1
                worst = max(worst, abs((u - v) - ((u + d) - (v + d))))
    assert worst < 1e-11
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "feedline.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "frame",
                "segment",
                "ch",
                "rel_db",
                "nominal_loss_db",
                "nominal_input_rel_db",
            ]
        )
        writer.writerows(rows)
    return {
        "channels": {
            str(ch): dict(
                zip(
                    ["MHz", "readback_db", "nominal_loss_db", "effective_gain_db"],
                    v,
                    strict=True,
                )
            )
            for ch, v in factors.items()
        },
        "pairs": pairs,
        "max_pair_change_db": worst,
        "frames": len(rows),
    }


def compare():
    """Refit all five source variants with the same training set and CFO gate."""
    import numpy as np
    from lab_refit import build_maps, ev, lab

    room, _, xy, channels, _, _ = lab.load(False)
    ap = np.array(room.center(room.aps["AP-2"]))
    y = np.array([ev.reduce_frames(f, ev.CH1_BAND) for f in channels[1]])
    a, b = [build_maps(xy, y + d, np.arange(35), ap) for d in (0.0, loss(2412))]
    out = {}
    for key in a:
        assert np.array_equal(a[key]["covered"], b[key]["covered"])
        out[key] = {
            k: float(np.max(np.abs(a[key][k] - b[key][k])))
            for k in ("ap", "Classic_RTI", "Pixel_TV")
        }
    domain = np.logical_and.reduce([r["covered"] for r in a.values()])
    cells = np.indices((12, 25))
    cabinet = (
        (cells[1] >= 17) & (cells[1] <= 18) & (cells[0] >= 2) & (cells[0] <= 9)
    ).ravel()
    assert domain.sum() == 82 and (cabinet & domain).sum() == 13
    for k in a:
        for t in ("Classic_RTI", "Pixel_TV"):
            out[k][t + "_auc82_original_and_corrected"] = []
            for fields in (a, b):
                score = fields[k][t]
                positive = score[cabinet & domain][:, None]
                negative = score[(~cabinet) & domain][None, :]
                auc = (positive > negative).mean() + 0.5 * (positive == negative).mean()
                out[k][t + "_auc82_original_and_corrected"].append(float(auc))
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    dest = ROOT / "outputs/feedline"
    result = check(dest)
    if args.refit:
        result["ch1_refit"] = compare()
    print(json.dumps(result, indent=2))
    (dest / "check.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )

"""Read-only verification of the course edition. Run with Python 3.11+ and NumPy."""

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if not __debug__:
    raise RuntimeError("Run without -O. Verification uses assertions.")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_bytes())


def csv_data(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def unpack(source, all_packages):
    inventory = load("audit/files.json")
    for name, d in inventory["packages"].items():
        if not all_packages and name != "core":
            continue
        path = source / (name + ".zip")
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == d, name
        want = {n: h for n, (k, h, _) in inventory["members"].items() if k == name}
        # Check everything before extracting. Never replace a divergent local file.
        with zipfile.ZipFile(path) as z:
            assert sorted(z.namelist()) == sorted(want)
            for n, h in want.items():
                target = (ROOT / n).resolve()
                assert target.is_relative_to(ROOT) and n.startswith(
                    ("outputs/", "data/lab/")
                )
                assert digest(z.read(n)) == h, n
                if target.exists() and digest(target.read_bytes()) != h:
                    raise FileExistsError(target)
            for n in want:
                target = ROOT / n
                target.parent.mkdir(exist_ok=True, parents=True)
                if not target.exists():
                    target.write_bytes(z.read(n))
        print(name, len(want), "files OK")


def check_files(full):
    audit = load("audit/files.json")
    count = 0
    for name, (k, h, size) in audit["members"].items():
        if not full and k != "core":
            continue
        p = ROOT / name
        assert p.stat().st_size == size and digest(p.read_bytes()) == h, name
        count += 1
    print(count, "archived numerical files verified")


def stage(key, f="metrics.json"):
    return ROOT / load("audit/runs.json")[key]["directory"] / f


def final_controls(full):
    from course_sampling_check import evaluate

    result = evaluate(stage("cabinet", "fields.npz"), ROOT / "results/lab_sequence.csv")
    expected = load("results/sampling_check.json")
    for method in ("density", "farther", "rti"):
        assert result[method] == expected[method], method
    assert result["sha256"] == expected["sha256"]
    for pool in ("all", "exclude_visited"):
        assert result[pool]["n"] == expected[pool]["n"]
        for method in ("density", "rti"):
            got, want = result[pool][method], expected[pool][method]
            assert got["exact"] == want["exact"]
            np.testing.assert_allclose(got["error_m"], want["error_m"], atol=1e-10, rtol=0)
    print("5.5 post-hoc controls:", result)

    survey = json.loads(stage("course_replay", "u200.json").read_bytes())
    east = np.array(survey["tiles"])[:, 0] >= 20
    assert east.sum() == 14
    for view, printed in (("raw", "85.3"), ("clean", "66.5")):
        trial = survey["replay"][view]["budgets"]["10"]
        active, random, matched = (
            np.mean(np.asarray(trial[key]["by_tile_db"])[east])
            for key in ("Active-Legacy", "Random", "Random-MatchedQuota")
        )
        reduction = (matched - random) / (active - random)
        assert f"{100 * reduction:.1f}" == printed
        print(f"5.3 {view}: MAE gap {active-random:.4f} -> {active-matched:.4f} dB,"
              f" reduced by {100*reduction:.1f}%")

    if full:
        # 15 dBm transmit power. The reference sums direct and transmission-only
        # path powers and is not the power of the earliest arrival.
        with np.load(stage("wide", "C/channels.npz"), allow_pickle=False) as z:
            ref = z["ref"]
        with np.load(stage("wide", "C/estimates.npz"), allow_pickle=False) as z:
            assert z["variants"][0] == "ideal" and z["bw"][2] == 320
            peak = z["fp"][0, 2]
        mask = ref > 0
        error = peak[mask] - (15 + 10 * np.log10(ref[mask]))
        assert ref.shape == peak.shape == (1967, 6)
        assert (mask.sum(), (error > 6).sum()) == (9806, 2396)
        print("4.7 ideal 320 MHz: 2396/9806 links above the reference by >6 dB")


def table(key, rows):
    s = (ROOT / "tables" / (key + ".tex")).read_text(encoding="utf8")
    printed = re.findall(r"\d+\.\d{3}", s)
    expected = [f"{v:.3f}" for row in rows for v in row]
    assert expected == printed, (key, expected, printed)
    print(key, len(expected), "numeric cells OK")
    return len(expected)


def lab():
    import tempfile

    from course_feedline import check

    with tempfile.TemporaryDirectory() as tmp:
        g = check(Path(tmp))
        ref = load("results/check.json")
        assert g["pairs"] == ref["pairs"] == 1757 and g["max_pair_change_db"] < 1.0e-10
        old = np.loadtxt(ROOT / "results/feedline.csv", skiprows=1, delimiter=",")
        new = np.loadtxt(Path(tmp) / "feedline.csv", skiprows=1, delimiter=",")
        np.testing.assert_allclose(old, new, rtol=0, atol=1e-11)
    seg = csv_data("data/lab/gemini/points.csv")
    frames = csv_data("data/lab/gemini/frames.csv")
    assert len({(p["ix"], p["iy"]) for p in seg}) == 35
    assert len(seg) == 140 and len(frames) == 3259
    values = {}
    for i, p in enumerate(seg, 1):
        x = [f for f in frames if int(f["segment"]) == i]
        assert len(x) == int(p["preambles"])
        if x:
            assert (
                abs(np.median([float(f["rel_db"]) for f in x]) - float(p["rel_db"]))
                < 2e-6
            )
        ch = int(p["ch"])
        if ch not in (1, 11):
            continue
        center, width = (9000, 2000) if ch == 1 else (25000, 4000)
        good = [
            float(f["rel_db"]) for f in x if abs(float(f["cfo_hz"]) - center) <= width
        ]
        values[ch, int(p["ix"]), int(p["iy"])] = good
    for ch, n, diff in [(1, 1936, 11.75), (11, 360, 9.21)]:
        assert sum(len(v) for k, v in values.items() if k[0] == ch) == n
        row = [np.median(values[ch, x, 7]) for x in (16, 17, 20, 21, 22)]
        assert round(np.mean(row[:2]) - np.mean(row[2:]), 2) == diff
    with np.load(ROOT / "data/lab/cfr.npz", allow_pickle=False) as c:
        assert c["cfr"].shape == (3259, 52)
        np.testing.assert_allclose(
            (20 * np.log10(abs(c["cfr"]))).std(axis=1),
            [float(r["cfr_std_db"]) for r in frames],
            atol=2.2e-5,
        )
    print("140 segments, 3259 preambles, 52 bins and same-channel compensation OK")
    with np.load(stage("cabinet", "fields.npz"), allow_pickle=False) as a:
        models = [
            "given_ap2",
            "blind_prowl_n20",
            "blind_prowl_n15",
            "blind_l2_n20",
            "blind_l2_n15",
        ]
        mask = np.logical_and.reduce([a["all_" + k + "_covered"] for k in models])
        assert mask.sum() == 82 and a["positive"][mask].sum() == 13

        def auc(u):
            pos = u[mask & a["positive"]][:, None]
            neg = u[mask & ~a["positive"]][None, :]
            return (pos > neg).mean() + 0.5 * (pos == neg).mean()

        rows = []
        for k in models:
            prefix = "all_" + k + "_"
            row = (
                []
                if k == models[0]
                else [np.linalg.norm(a[prefix + "ap"] - a["all_given_ap2_ap"])]
            )
            rows.append(row + [auc(a[prefix + t]) for t in ("Classic_RTI", "Pixel_TV")])
        count = table("cabinet", rows)
    loo = load(stage("course_replay", "u200.json"))["loo"]
    assert len(loo) == 35
    folds = load(stage("lab"))
    held = load(stage("cabinet"))["conditions"]["all"]["blocked"]
    methods = ("IDW", "Distance", "Classic_RTI", "Pixel_TV")
    rows = [
        [
            np.mean([abs(z["prediction_db"][k] - z["truth_db"]) for z in loo])
            for k in methods
        ]
    ]
    for group in [folds[k]["folds"] for k in ("x", "y", "time")] + [[held]]:
        errors = {k: [] for k in methods}
        for fold in group:
            assert not set(fold["train"]) & set(fold["test"])
            for k in methods:
                pred = fold["rows"][models[1]]["pred"][k]
                errors[k].extend(abs(np.array(pred) - fold["observed"]))
        rows.append([np.mean(errors[k]) for k in methods])
    return count + table("blocked", rows)


def simulations():
    models = load(stage("arena"))
    names = (
        "rti",
        "ikv",
        "pixel_tv",
        "masked_inr",
        "first",
        "pnp_prior",
        "pnp_prior_los",
    )
    rows = []
    tags = sorted(k for k in models if k[0] in "DEF")
    assert len(tags) == 9
    for name in names:
        stats = [
            models[k]["external" if name in names[:2] else "models"][name] for k in tags
        ]
        rows.append(
            np.mean(
                [[s["auc"], s["f1"], s["rmse_db"], s["power"]["ate_m"]] for s in stats],
                axis=0,
            )
        )
    count = table("tomography", rows)
    wins = [0, 0]
    for key, data in load(stage("routes")).items():
        with np.load(stage("routes", key + ".npz"), allow_pickle=False) as a:
            for j, row in enumerate(data["rows"]):
                prefix = f"j{j}_"
                truth = a[prefix + "truth"]
                assert truth.shape == (97, 2)
                scores = {}
                for name, s in row["scores"].items():
                    e = np.linalg.norm(a[prefix + name] - truth, axis=1)
                    scores[name] = np.sqrt(np.mean(e**2))
                    np.testing.assert_allclose(
                        scores[name], s["ate_m"], rtol=0, atol=1.0e-9
                    )
                if key in tags and scores["act_power"] < scores["off"]:
                    wins[int(j != 0)] += 1
    assert wins == [9, 79]
    print("Routes with smaller ATE in D-F", wins, "of 9 and 90")
    series = []
    for tag in tags:
        with (
            np.load(stage("course_diagnosis", tag + ".npz")) as d,
            np.load(stage("course_motion", tag + ".npz")) as m,
            np.load(stage("trials", tag + "/act.npz")) as a,
        ):
            p = a["prediction"][tuple(m["cells"].T)]
            residual = m["loop_obs"] - p
            base = residual[:, 1:]
            corrected = base - residual[:, :1]
            if tag == "D101":
                print(
                    "D101 first AP start, turn, corrected turn residuals (dB)",
                    residual[0, 0, 0],
                    base[0, 11, 0],
                    corrected[0, 11, 0],
                )

            def power(v):
                return np.sqrt((v * v).mean(axis=(1, 2)))

            def pos(key):
                delta = d["loop_biased_" + key] - m["loop_truth"]
                return np.sqrt((delta**2).sum(axis=2).mean(axis=1))

            series.extend(
                zip(
                    power(base),
                    power(corrected),
                    *(pos(k) for k in ("base", "anchor", "map_only", "noise_only")),
                    strict=True,
                )
            )
    result = np.array(series)
    assert result.shape == (90, 6) and np.all(result[:, 3] > result[:, 2])
    print("Power RMSE (dB) and position RMSE (m)", result.mean(0).round(3))
    np.testing.assert_allclose(
        result.mean(0), [5.015, 7.420, 0.538, 2.207, 2.186, 0.558], atol=0.0005
    )
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archives", type=Path, help="directory containing downloaded release archives"
    )
    parser.add_argument(
        "--all", action="store_true", help="also verify historical and full-band caches"
    )
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        h, n = line.split("  ", 1)
        assert digest((ROOT / n).read_bytes()) == h, n
    if args.archives:
        unpack(args.archives, args.all)
    check_files(args.all)
    final_controls(args.all)
    assert simulations() + lab() == 62
    print(
        "PASS - 62 cells in three course tables. No raw IQ decoding, RF capture or training performed."
    )

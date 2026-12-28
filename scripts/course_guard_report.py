"""Verify the three localization archives and rederive the printed paired comparison."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "experiments/course-guard-index.json"
FINAL = ROOT / "outputs/experiments/guard_v11/final1"
OUT = ROOT / "outputs/paper_course"
METHODS = ("raw", "off", "old", "matched", "guard")
ALL = (*METHODS, "anchor", "motion", "radio", "joint", "open")
LAYOUT = [
    ("原定点", "original_hold"),
    ("原方形", "original_loop"),
    ("预设长程", "original_preset"),
    ("追加长程", "original_extra"),
    ("新增长程", "original_new"),
    ("交替步长", "original_variable"),
    ("复核定点", "fresh_hold"),
    ("复核方形", "fresh_loop"),
    ("复核长程", "fresh_long"),
    ("随机步长", "fresh_variable"),
]
MODES = ("biased", "jitter")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def unpack(directory):
    manifest = read(ROOT / "audit/revisit.json")
    archive = directory / "revisit.zip"
    assert digest(archive) == manifest["sha256"]
    with ZipFile(archive) as z:
        files = manifest["files"]
        assert sorted(z.namelist()) == sorted(files)
        for rel, sha in files.items():
            path = (ROOT / rel).resolve()
            assert (
                path.is_relative_to(FINAL.parent.resolve())
                and path.as_posix() == ROOT.as_posix() + "/" + rel
            )
            if not path.exists():
                data = z.read(rel)
                assert hashlib.sha256(data).hexdigest() == sha
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(data)
            assert digest(path) == sha, rel


def verify_sources(hook=None):
    # The public package has shortened legacy indices. All original bytes for
    # the simulations themselves have the SAME digest as in the local receipt.
    manifest = ROOT / "audit/revisit.json"
    public = read(manifest)["repacked"] if manifest.exists() else {}
    checked = {}

    def check(p, h):
        if p in checked:
            assert checked[p] == h
        elif hook:
            hook(p, h)
        else:
            assert digest(p) == h, p
        checked[p] = h

    check(INDEX, digest(INDEX))
    for stage, rec in read(INDEX).items():
        d = ROOT / rec["directory"]
        assert d == FINAL.parent / stage
        check(d / "receipt.json", rec["sha256"])
        receipt = read(d / "receipt.json")
        assert receipt["ok"]
        for k, h in receipt["outputs"].items():
            check(d / k, h)
        info = read(d / "input.json")
        assert info["commit"] == rec["commit"]
        for k, h in info["inputs"].items():
            if k in public:
                assert k in {
                    "experiments/" + s
                    for s in [
                        "WO06-run-index.json",
                        "course-motion-index.json",
                        "course-anchor-index.json",
                    ]
                }
                assert public[k]["source"] == h
                h = public[k]["public"]
            check(ROOT / k, h)
    return len(checked)


def prefix(row, mode):
    return (
        ("fresh_" if row["set"] == "fresh" else "")
        + row["kind"]
        + "_"
        + row["repeat"]
        + "_"
        + mode
        + "_"
    )


def recompute():
    with (FINAL / "pairs.csv").open(encoding="utf8", newline="") as f:
        items = list(csv.DictReader(f))
    index = {(r["tag"], prefix(r, r["condition"])): r for r in items}
    assert len(index) == len(items) == 1638
    tags = {r["tag"] for r in items}
    assert len(tags) == 9
    for tag in sorted(tags):
        with np.load(FINAL / (tag + ".npz"), allow_pickle=False) as file:
            data = {k: file[k] for k in file}
        for (name, key), row in index.items():
            if name != tag:
                continue
            truth = data[key + "truth"]
            if row["condition"] == "biased":
                for m in ("truth", "obs"):
                    np.testing.assert_array_equal(
                        data[key + m], data[prefix(row, "jitter") + m]
                    )
            for m in ALL:
                track = data[key + m]
                assert track.shape == truth.shape and np.array_equal(track[0], truth[0])
                err = np.linalg.norm(track - truth, axis=1)
                for col, num in zip(
                    ("rmse", "last", "max"),
                    (np.sqrt(np.mean(err**2)), err[-1], err.max()),
                    strict=True,
                ):
                    assert abs(float(row[m + "_" + col]) - num) < 1e-10, (
                        name,
                        key,
                        m,
                        col,
                    )
    return items


def build(hook=None, full=True):
    n = verify_sources(hook)
    metrics = read(FINAL / "metrics.json")
    info = {"files": n}
    if full:
        items = recompute()
        diffs = {m: [] for m in MODES}
        transitions = []
        for k, t in metrics.items():
            rows = [
                r
                for r in items
                if "_".join(r[c] for c in ("set", "kind", "condition")) == k
            ]
            assert len(rows) == t["n"] == (9 if "_preset_" in k else 90)
            vals = {m: np.array([float(r[m + "_rmse"]) for r in rows]) for m in ALL}
            for m, v in vals.items():
                assert abs(v.mean() - t[m]["mean"]) < 1e-10
                for a, u in vals.items():
                    assert (v < u - 1e-10).sum() == t[m]["better"][a] and (
                        v > u + 1e-10
                    ).sum() == t[m]["worse"][a]
            diffs[k.split("_")[-1]].extend(vals["guard"] - vals["raw"])
            for baseline in ("raw", "off"):
                ref, old, new = vals[baseline], vals["old"], vals["guard"]
                wins = old < ref - 1e-10
                losses = old > ref + 1e-10
                transitions.append(
                    {
                        "group": k,
                        "reference": baseline,
                        "n": len(rows),
                        "old_better": int(wins.sum()),
                        "still_better": int((wins & (new < ref - 1e-10)).sum()),
                        "old_worse": int(losses.sum()),
                        "now_no_worse": int((losses & (new <= ref + 1e-10)).sum()),
                        "new_better_than_old": int((new < old - 1e-10).sum()),
                        "new_worse_than_old": int((new > old + 1e-10).sum()),
                        "new_worse_than_reference": int((new > ref + 1e-10).sum()),
                        "worst_delta_m": float((new - ref).max()),
                    }
                )
        for mode, s in diffs.items():
            a = np.asarray(s)
            assert len(a) == 819
            info[mode] = {
                "improved": int((a < -1e-10).sum()),
                "worse": int((a > 1e-10).sum()),
                "over_2cm": int((a > 0.02).sum()),
                "worst_delta": float(a.max()),
            }
        info["tracks"] = len(items) * len(ALL)
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "guard_transitions.csv").open(
            "w", newline="", encoding="utf8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=transitions[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(transitions)
        routes = [
            r
            for r in transitions
            if r["group"] in ("original_preset_biased", "original_extra_biased")
            and r["reference"] == "off"
        ]
        info["original_long_vs_off"] = {
            field: sum(r[field] for r in routes)
            for field in (
                "n",
                "old_better",
                "still_better",
                "old_worse",
                "now_no_worse",
                "new_worse_than_old",
            )
        }
    out = []
    values = []
    for label, key in LAYOUT:
        if key == "fresh_hold":
            out.append(r"\midrule")
        count = metrics[key + "_biased"]["n"]
        row = [label, str(count)]
        numbers = []
        for mode in MODES:
            group = metrics[key + "_" + mode]
            nums = [f"{group[m]['mean']:.3f}" for m in METHODS]
            numbers.extend(nums)
            row.extend(
                r"\textbf{" + s + "}" if s == min(nums, key=float) else s for s in nums
            )
        out.append(" & ".join(row) + r" \\")
        values.append(numbers)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "guard.tex").write_text("\n".join(out) + "\n", encoding="utf8", newline="\n")
    info["rows"] = values
    return info


def check_table(page, info):
    rows = [re.findall(r"\d+\.\d{3}", line) for line in page.splitlines()]
    assert [r for r in rows if len(r) == 10] == info["rows"], rows[:18]
    assert page.count("↓") >= 2 and "Ours" in page
    return sum(map(len, info["rows"]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path)
    cfg = parser.parse_args()
    if cfg.archives:
        unpack(cfg.archives)
    report = build()
    if (ROOT / "tables/guard.tex").exists():
        assert (OUT / "guard.tex").read_bytes() == (
            ROOT / "tables/guard.tex"
        ).read_bytes()
    print(
        "Verified 100 table entries", {k: v for k, v in report.items() if k != "rows"}
    )

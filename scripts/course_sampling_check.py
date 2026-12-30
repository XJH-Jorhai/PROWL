"""Reproduce the post-hoc measurement-layout controls in Section 5.5.

After unpacking core.zip with public_checks.py: python scripts/course_sampling_check.py
Requires NumPy. Inputs are the original figure 8 archive and the figure 7 tile list.
Uses no ground truth for window scoring. The target dimensions ARE supplied.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def evaluate(fields_path, sequence_path):
    with sequence_path.open(encoding="utf-8-sig", newline="") as f:
        tiles = np.array([(int(r["column"]), int(r["row"])) for r in csv.DictReader(f)])
    if tiles.shape != (35, 2) or len(np.unique(tiles, axis=0)) != 35:
        raise ValueError("Expected 35 distinct measurement sites")
    grid = np.arange(300).reshape(12, 25)
    xy = np.column_stack(
        [(grid.ravel() % 25 + 0.5) * 0.55, (grid.ravel() // 25 + 0.5) * 0.55]
    )
    sites = (tiles - 0.5) * 0.55
    visited = np.isin(grid.ravel(), grid[tiles[:, 1] - 1, tiles[:, 0] - 1])
    density = np.exp(-np.linalg.norm(xy[:, None] - sites[None, :], axis=2) / 1.30).sum(
        axis=1
    )
    with np.load(fields_path, allow_pickle=False) as data:
        keys = (
            "given_ap2",
            "blind_prowl_n20",
            "blind_prowl_n15",
            "blind_l2_n20",
            "blind_l2_n15",
        )
        common = np.logical_and.reduce(
            [data["all_" + k + "_covered"].ravel().astype(bool) for k in keys]
        )
        ap = data["all_blind_prowl_n20_ap"]
        rti = data["all_blind_prowl_n20_Classic_RTI"].ravel()
        label = data["positive"].ravel().astype(bool)
    if (common & visited).any() or common.sum() != 82 or (common & label).sum() != 13:
        raise ValueError("Incorrect common evaluation domain")

    def ranks(scores):
        diff = scores[common & label, None] - scores[common & ~label][None, :]
        strict, ties = int((diff > 0).sum()), int((diff == 0).sum())
        return dict(
            strict=strict,
            ties=ties,
            total=diff.size,
            auc=(strict + ties / 2) / diff.size,
        )

    # No coverage mask and no AP estimate enter the density window search.
    windows = np.array(
        [
            grid[y : y + h, x : x + w].ravel()
            for h, w in [(2, 8), (8, 2)]
            for y in range(13 - h)
            for x in range(26 - w)
        ]
    )

    def localize(field, candidates):
        s = field[candidates].mean(axis=1)
        best = candidates[s.max() - s <= 1e-8]
        if len(best) != 1:
            raise ValueError("Nonunique winner")
        center = xy[best[0]].mean(0)
        return dict(
            exact=bool(label[best[0]].all()),
            error_m=float(np.linalg.norm(center - xy[label].mean(0))),
        )

    result = dict(
        sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [fields_path, sequence_path]
        },
        density=ranks(density),
        farther=ranks(np.linalg.norm(xy - ap, axis=1)),
        rti=ranks(rti),
    )
    for key, w in [
        ("all", windows),
        ("exclude_visited", windows[~visited[windows].any(1)]),
    ]:
        result[key] = dict(n=len(w), density=localize(density, w), rti=localize(rti, w))
    return result


def check_printed(result, text):
    full, eligible = result["all"], result["exclude_visited"]
    if not (
        full["n"] == 318
        and eligible["n"] == 93
        and eligible["density"]["exact"]
        and full["rti"]["exact"]
        and eligible["rti"]["exact"]
        and result["farther"]["total"] == 897
        and result["farther"]["ties"] == 0
    ):
        raise ValueError("Template diagnostic changed")
    for value in [
        f"{result['density']['auc']:.3f}",
        f"{result['rti']['auc']:.3f}",
        f"{full['density']['error_m']:.2f}",
        str(full["n"]),
        str(eligible["n"]),
        str(result["farther"]["total"]),
        str(result["farther"]["strict"]),
    ]:
        if value not in text:
            raise ValueError(f"Missing diagnostic in printed text: {value}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    runs = json.loads((root / "audit/runs.json").read_bytes())
    fields = root / runs["cabinet"]["directory"] / "fields.npz"
    print(json.dumps(evaluate(fields, root / "results/lab_sequence.csv"), indent=2))

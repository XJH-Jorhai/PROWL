"""Paired rerun of grouped drift estimates and additional, separately scored routes."""

import argparse
import csv
import subprocess
from concurrent.futures import ProcessPoolExecutor

import course_guard as g
import numpy as np
import scipy

from prowl_tomo.revisit_grouped import grouped_stats, posterior

METHODS = g.METHODS + ["matched", "open", "guard"]
ORIGINAL = ("hold", "loop", "preset", "extra", "new", "variable")
FRESH = ("hold", "loop", "long", "variable")


def variations(truth, steps, sd):
    rng = np.random.default_rng(sd)
    theta = rng.uniform(0, 2 * np.pi)
    bias = np.array([np.cos(theta), np.sin(theta)]) * steps / (len(truth) - 1)
    e = rng.normal(0, 0.008, (len(truth) - 1, 2))
    return {
        label: truth + np.vstack(([0.0, 0.0], d.cumsum(0)))
        for label, d in (("biased", e - e.mean(0) + bias), ("jitter", e))
    }


def supplement(tag, pred):
    with np.load(g.file("bank", tag[0] + "0.npz")) as f:
        mask = f["free_space_mask"]
        bank = f["rssi_dbm"]
    with np.load(g.file("motion", tag + ".npz")) as f:
        old = f["cells"]
    graph = g.FlightGraph(mask, g.CFG["step_m"])
    rng = np.random.default_rng([291230, int(tag[1:]), 7])
    cells = np.argwhere(mask)
    holds = cells[(cells != old[0]).any(axis=1)]
    holds = holds[rng.choice(len(holds), 10, replace=False)]
    squares = []
    for q in cells:
        p = old - old[0] + q
        if (
            not np.array_equal(q, old[0])
            and (p < mask.shape).all()
            and mask[tuple(p.T)].all()
        ):
            squares.append(p)
    selected = rng.choice(len(squares), 10, replace=False)
    for i, j in enumerate(selected):
        turn = np.roll(squares[j][:-1], 12 * int(rng.integers(4)), axis=0)
        turn = np.vstack((turn, turn[:1]))
        if rng.integers(2):
            turn = turn[::-1]
        sd = [291230, int(tag[1:]), i]
        noise = np.random.default_rng([*sd, 13]).normal(0, 1, (49, len(bank)))
        for kind, path in (
            ("hold", np.repeat(holds[i : i + 1], 49, axis=0)),
            ("loop", turn),
        ):
            truth = (path[:, ::-1] + 0.5) * 0.25
            obs = bank[:, path[:, 0], path[:, 1]].T + noise
            yield kind, i, truth, obs, variations(truth, 1.0, [*sd, 14]), [*sd, 15]
        truth, obs, odoms, seed = g.long_data(tag, 21 + i, None, pred, bank, graph)
        yield "long", i, truth, obs, odoms, seed
        sub = np.r_[0, rng.permutation(np.repeat([1, 2], 32)).cumsum()]
        yield (
            "variable",
            i,
            truth[sub],
            obs[sub],
            variations(truth[sub], 2.0, [*sd, 16]),
            [*sd, 17],
        )


def add(prefix, d, row, pred):
    def id(name):
        return prefix + "_" + name

    x, obs, truth = (d[id(name)] for name in ("raw", "obs", "truth"))
    stats = grouped_stats(x, obs, pred)
    y, info = posterior(stats)
    matched = posterior(grouped_stats(x), weight=0)[0]
    np.testing.assert_allclose(
        matched, posterior(stats, weight=0)[0], atol=1e-10, rtol=0
    )
    unlocked = posterior(stats, threshold=0)[0]
    for method, path in (("guard", y), ("matched", matched), ("open", unlocked)):
        assert np.array_equal(path[0], x[0]) and np.isfinite(path).all()
        d[id(method)] = path
        for f, val in zip(("rmse", "last", "max"), g.score(path, truth), strict=True):
            row[method + "_" + f] = val
    for k, v in info.items():
        d[id("guard_" + k)] = v
    end = 3 + (int(row["repeat"]) * 7) % (len(x) - 3)
    np.testing.assert_allclose(
        posterior(grouped_stats(x[:end], obs[:end], pred))[0],
        y[:end],
        rtol=0,
        atol=1e-10,
    )
    row["guard_holds"] = int(info["stop"].sum())
    row["guard_updates"] = int(info["steps_used"].sum())
    row["guard_multi"] = int((info["groups"] > 1).sum())
    row["guard_none"] = int((info["groups"] == 0).sum())


def one(job):
    tag, dest, base = job
    pred = g.load_map(tag)
    with np.load(base / (tag + ".npz")) as f:
        traces = {n: f[n] for n in f.files}
    rows = []
    with (base / "pairs.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["tag"] != tag:
                continue
            key = f"{r['kind']}_{r['repeat']}_{r['condition']}"
            add(key, traces, r, pred)
            rows.append({"set": "original", **r})
    paths = {
        traces[
            f"{'preset' if j == 0 else 'extra' if j < 11 else 'new'}_{j}_biased_truth"
        ].tobytes()
        for j in range(21)
    }
    for kind, i, truth, obs, odoms, seed in supplement(tag, pred):
        if kind == "long":
            assert truth.tobytes() not in paths
            paths.add(truth.tobytes())
        for mode, x in odoms.items():
            key = f"fresh_{kind}_{i}_{mode}"
            prev = g.record(key, truth, obs, x, seed, pred, (0.12, False), {}, traces)
            r = dict(tag=tag, kind=kind, repeat=i, condition=mode, **prev)
            add(key, traces, r, pred)
            rows.append({"set": "fresh", **r})
    assert len(rows) == 182
    np.savez_compressed(dest / (tag + ".npz"), **traces)
    return rows


def summary(rows):
    out = {}
    for cohort, kinds in (("original", ORIGINAL), ("fresh", FRESH)):
        for kind in kinds:
            for mode in ("biased", "jitter"):
                group = [
                    x
                    for x in rows
                    if x["set"] == cohort
                    and x["kind"] == kind
                    and x["condition"] == mode
                ]
                assert len(group) == (9 if kind == "preset" else 90)
                name = f"{cohort}_{kind}_{mode}"
                a = {
                    m: np.array([float(x[m + "_rmse"]) for x in group]) for m in METHODS
                }
                item = {"n": len(group)}
                for key, v in a.items():
                    item[key] = {
                        "mean": float(v.mean()),
                        "median": float(np.median(v)),
                        "p95": float(np.quantile(v, 0.95)),
                        "worst": float(v.max()),
                        "maxpoint": max(float(x[key + "_max"]) for x in group),
                        "gt2": int((v > 2).sum()),
                        "better": {k: int((v < w - 1e-10).sum()) for k, w in a.items()},
                        "worse": {k: int((v > w + 1e-10).sum()) for k, w in a.items()},
                    }
                old = (a["off"] - a["old"]).mean()
                item["retention"] = (
                    float((a["off"] - a["guard"]).mean() / old) if old > 0 else None
                )
                out[name] = item
    return out


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--base", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    assert 1 <= args.workers <= 12
    base = g.DIR / f"run{args.base}"
    dest = g.DIR / f"final{args.attempt}"
    receipt = g.read(base / "receipt.json")
    assert receipt["ok"]
    old = g.read(base / "input.json")
    choice = g.DIR / f"dev{old['args']['dev']}" / "choice.json"
    assert g.read(choice)["selected"] == [0.12, False]

    def inputs():
        paths = [
            *g.BASIS,
            "experiments/course-guard-extension.md",
            "src/prowl_tomo/revisit_grouped.py",
            "scripts/course_guard_extension.py",
            choice,
            base / "receipt.json",
        ]
        for f, h in receipt["outputs"].items():
            assert g.sha(base / f) == h
            paths.append(base / f)
        for k in g.IDS[9:]:
            paths.extend(
                [
                    g.file("bank", k[0] + "0.npz"),
                    g.file("motion", k + ".npz"),
                    g.file("trials", k + "/act.npz"),
                ]
            )
        return {(g.ROOT / p).relative_to(g.ROOT).as_posix(): g.sha(p) for p in paths}

    src = inputs()
    dest.mkdir(parents=True, exist_ok=False)
    commit = (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=g.ROOT, text=True
        ).strip()
        if (g.ROOT / ".git").exists()
        else None
    )
    g.save(
        dest / "input.json",
        {
            "commit": commit,
            "inputs": src,
            "args": vars(args),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    )
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(one, [(k, dest, base) for k in g.IDS[9:]]):
            rows.extend(batch)
    with (dest / "pairs.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    q = summary(rows)
    g.save(dest / "metrics.json", q)
    assert src == inputs()
    g.save(
        dest / "receipt.json",
        {"ok": True, "outputs": {f.name: g.sha(f) for f in sorted(dest.iterdir())}},
    )
    for k, m in q.items():
        print(
            k,
            *[
                round(m[n]["mean"], 4)
                for n in ("raw", "old", "joint", "matched", "guard")
            ],
            m["guard"]["worse"]["raw"],
        )


if __name__ == "__main__":
    main()

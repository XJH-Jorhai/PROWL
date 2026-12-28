"""Offline controlled hold/loop test and sequential laboratory RTI fits."""

import json
from datetime import datetime

import numpy as np
from wo06_evidence import PLAN, ROOT, cli, evidence, save, sha
from wo06_lab import ev, lab, m, window

from prowl_tomo.localization import correct

INDEX = ROOT / "experiments/WO06-run-index.json"
RUNS = json.loads(INDEX.read_bytes())["runs"]
CFG = json.loads((ROOT / "configs/experiments_wo03e.yaml").read_bytes())
SCENES = "DEF"
COUNTS = (10, 15, 20, 25, 30, 35)
N = 10


def source(stage, name):
    entry = RUNS[stage]
    base = ROOT / entry["directory"]
    receipt = base / "receipt.json"
    assert sha(receipt) == entry["receipt"]
    meta = json.loads(receipt.read_bytes())
    assert meta["ok"] and sha(base / name) == meta["outputs"][name]
    return base / name


def inputs():
    meta = lab.read(lab.MANIFEST)
    files = [
        INDEX,
        ROOT / "experiments/course-motion.md",
        ROOT / "paper/tables/illustrated_metrics.json",
        lab.MANIFEST,
        ROOT / meta["geometry"],
        source("cabinet", "fields.npz"),
    ]
    files += [ROOT / meta["analysis_dir"] / n for n in meta["sources"]]
    for stage in ("trials", "bank", "cabinet", "lab"):
        files.append(ROOT / RUNS[stage]["directory"] / "receipt.json")
        inputs = source(stage, "input.json")
        files.append(inputs)
        for rel, digest in json.loads(inputs.read_bytes())["inputs"].items():
            if rel in (
                "src/prowl_tomo/localization.py",
                "src/prowl_tomo/real_lab_eval.py",
                "configs/experiments_wo03e.yaml",
            ):
                assert sha(ROOT / rel) == digest
    for room in SCENES:
        files.append(source("bank", room + "0.npz"))
        for seed in PLAN["seeds"][room]:
            files.append(source("trials", f"{room}{seed}/act.npz"))
    files.extend(
        ROOT / "scripts" / s
        for s in (
            "wo06_lab.py",
            "run_wo05b_blind_closure.py",
            "run_wo04b2_real_lab.py",
            "run_wo03d_unified.py",
            "run_wo03e_long_horizon.py",
        )
    )
    return files


def square(free):
    side = 12
    edge = np.repeat([[0, 1], [1, 0], [0, -1], [-1, 0]], side, axis=0)
    path = np.vstack([[0, 0], edge.cumsum(0)])
    center = (np.array(free.shape) - 1) / 2
    candidates = []
    for y, x in np.argwhere(free):
        q = path + [y, x]
        if np.all(q < free.shape) and free[tuple(q.T)].all():
            candidates.append((np.sum(([y + 6, x + 6] - center) ** 2), int(y), int(x)))
    _, y, x = min(candidates)
    return path + [y, x]


def trial(room, seed, run, bank, pred, grid):
    def rng(j):
        return np.random.default_rng([20261229, seed, run, j])

    theta = rng(1).uniform(0, 2 * np.pi)
    drift = CFG["endpoint_bias_m"] / 96 * np.array([np.cos(theta), np.sin(theta)])
    noise = rng(2).normal(0, CFG["odom_increment_sd_m"], (48, 2))
    errors = rng(3).normal(0, CFG["noise_sd_db"], (49, pred.shape[-1]))
    rows = []
    archive = {}
    for kind, cells in (("hold", np.repeat(grid[:1], 49, axis=0)), ("loop", grid)):
        truth = (cells[:, ::-1] + 0.5) * CFG["step_m"]
        ideal = bank["rssi_dbm"][:, cells[:, 0], cells[:, 1]].T
        obs = ideal + errors
        assert np.isfinite(obs).all() and np.array_equal(truth[0], truth[-1])
        archive[kind + "_truth"] = truth
        archive[kind + "_obs"] = obs
        for setname, inc in (
            ("biased", noise - noise.mean(0) + drift),
            ("jitter", noise),
        ):
            odom = truth + np.vstack([[0, 0], inc.cumsum(0)])
            if setname == "biased":
                assert np.isclose(np.linalg.norm(odom[-1] - truth[-1]), 1)
            prefix = kind + "_" + setname + "_"
            archive[prefix + "odom"] = odom
            result = {
                "room": room,
                "seed": seed,
                "draw": run,
                "motion": kind,
                "error_model": setname,
            }
            for key, values, radio in (
                ("off", np.zeros((49, 1)), np.zeros((*pred.shape[:2], 1))),
                ("power", obs, pred),
            ):
                track = correct(odom, values, radio, CFG, rng(4))
                err = np.linalg.norm(track - truth, axis=1)
                assert err[0] == 0 and np.isfinite(err).all()
                result[key + "_rmse_m"] = float(np.sqrt(np.mean(err**2)))
                result[key + "_last_m"] = float(err[-1])
                result[key + "_max_m"] = float(err.max())
                archive[prefix + key] = track
            rows.append(result)
    return rows, archive


def motion(out):
    results = []
    assert (
        CFG["step_m"] == 0.25 and CFG["particles"] == 1600 and CFG["noise_sd_db"] == 1
    )
    for room in SCENES:
        with np.load(source("bank", room + "0.npz")) as f:
            bank = {k: f[k] for k in ("free_space_mask", "rssi_dbm")}
        grid = square(bank["free_space_mask"])
        for seed in PLAN["seeds"][room]:
            with np.load(source("trials", f"{room}{seed}/act.npz")) as a:
                pred = a["prediction"]
            batch = []
            for j in range(N):
                rows, record = trial(room, seed, j, bank, pred, grid)
                batch.append(record)
                results.extend(rows)
            np.savez_compressed(
                out / f"{room}{seed}.npz",
                cells=grid,
                **{k: np.stack([z[k] for z in batch]) for k in batch[0]},
            )
            print("hold and square complete", room, seed, flush=True)
    assert len(results) == 360
    return results


def lab_prefixes(out):
    meta = lab.read(lab.MANIFEST)
    snapshot = lab.read(ROOT / meta["analysis_dir"] / "measurements.json")
    room, tiles, xy, frames, _, _ = lab.load(False)
    raw = snapshot["recordings"]
    assert len(raw) == 140
    for q in raw:
        r = q["readback"]
        assert r["antenna"] == "RX2" and r["rate"] == r["bandwidth_hz"] == 20000000
        assert r["received_samples"] == 10000000 and r["gain_db"] == q["gain_db"]
        assert abs(r["center_hz"] - q["center_hz"]) < 1
        assert not any(
            r[k]
            for k in (
                "timestamp_gap_samples",
                "overflow_count",
                "out_of_sequence_count",
            )
        )
        assert q["clip_fraction"] == 0
    stats = []
    for ch in (1, 5, 6, 11):
        group = [q for q in raw if q["channel"] == ch]
        assert (
            len(group) == 35
            and len({(r["center_hz"], r["gain_db"]) for r in group}) == 1
        )
        # lab.load checks all 140 frame counts but returns only selected channels.
        if ch in frames:
            counts = {tuple(r["tile_xy"]): r["frames"] for r in group}
            assert [counts[tuple(t)] for t in tiles] == [len(f) for f in frames[ch]]
        stats.append(
            {
                "ch": ch,
                "mhz": group[0]["center_hz"] / 1e6,
                "gain": group[0]["gain_db"],
                "detections": sum(r["frames"] for r in group),
                "points": sum(r["frames"] > 0 for r in group),
            }
        )
    times = {
        tuple(q["tile_xy"]): q["elapsed_s"]
        for q in raw
        if q["channel"] == 1
    }
    assert len(set(times.values())) == len(times) == 35
    elapsed = np.array(
        [(times[tuple(t)] - min(times.values())) / 60 for t in tiles]
    )
    order = elapsed.argsort()
    given = np.array(room.center(room.aps["AP-2"]))
    with np.load(source("cabinet", "fields.npz")) as saved:
        positive = saved["positive"].reshape(ev.SHAPE)
        final = saved["all_given_ap2_Classic_RTI"].reshape(ev.SHAPE)
    fits = []
    images = []
    for n in COUNTS:
        seen = order[:n]
        band, obs = window([frames[1][j] for j in seen], np.arange(n))
        assert np.isfinite(obs).all()
        x, d, w, cov = ev.links(xy[seen], [given])
        used = np.zeros(ev.SHAPE, bool)
        used[tiles[seen, 1] - 1, tiles[seen, 0] - 1] = True
        fit = m.fit_maps(x, d, w, obs, used.ravel(), cov)
        field = fit["Classic_RTI"].reshape(ev.SHAPE)
        assert np.isfinite(field).all() and np.all(field >= 0)
        coverage = (d > 0).any(0).reshape(ev.SHAPE)
        images.append(field)
        peak = np.unravel_index(field.argmax(), ev.SHAPE)
        fits.append(
            {
                "n": n,
                "elapsed_min": float(elapsed[seen[-1]]),
                "window": vars(band),
                "cabinet_cells": int((coverage & positive).sum()),
                "coverage": int(coverage.sum()),
                "peak_xy": [int(peak[1] + 1), int(peak[0] + 1)],
                "peak_db_m": float(field.max()),
            }
        )
    np.testing.assert_allclose(images[-1], final, rtol=0, atol=1e-9)
    np.savez_compressed(
        out / "prefixes.npz",
        tiles=tiles[order],
        elapsed_min=elapsed[order],
        fields=images,
        main_cabinet=positive,
    )
    return {
        "stats": stats,
        "prefixes": fits,
        "format": snapshot["config"]["format"],
        "ap_tiles": {k: list(v) for k, v in room.aps.items()},
    }


if __name__ == "__main__":
    with evidence("course_motion", cli().parse_args().attempt, inputs()) as dest:
        lab_data = lab_prefixes(dest)
        save(dest / "lab.json", lab_data)
        print("RF playback complete", flush=True)
        save(dest / "metrics.json", {"pairs": motion(dest)})

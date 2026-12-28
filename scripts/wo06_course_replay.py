"""Recover intermediate maps and replay U200 analyses without changing WO-06."""

import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
from run_wo06 import sha
from wo06_evidence import PLAN, ROOT, cli, evidence, save

INDEX = ROOT / "experiments/WO06-run-index.json"
RUNS = json.loads(INDEX.read_bytes())["runs"]
KEYS = [room + str(seed) for room in "DEF" for seed in PLAN["seeds"][room]]
TRIALS = ROOT / RUNS["trials"]["directory"]
BANK = ROOT / RUNS["bank"]["directory"]
CAB = ROOT / RUNS["cabinet"]["directory"]


def inputs():
    """Verify historical dependencies; only used artifacts are read."""
    from wo06_lab import lab

    files = [INDEX, ROOT / "experiments/course-replay.md"]
    for stage, names in [
        ("bank", [r + str(i) + ".npz" for r in "DEF" for i in (0, 1)]),
        (
            "trials",
            [f"{key}/{mode}.npz" for key in KEYS for mode in ("act", "act_dual")]
            + ["D101/test.npz", "D101/baseline.npz", "metrics.json"],
        ),
        ("cabinet", ["fields.npz", "metrics.json"]),
        ("lab", ["metrics.json"]),
    ]:
        row = RUNS[stage]
        base = ROOT / row["directory"]
        assert sha(base / "receipt.json") == row["receipt"]
        assert sha(base / "input.json") == row["input"]
        files.extend([base / "receipt.json", base / "input.json"])
        rec = json.loads((base / "receipt.json").read_bytes())
        assert rec["ok"]
        for name in names:
            assert sha(base / name) == rec["outputs"][name]
            files.append(base / name)
        if stage in ("trials", "lab", "cabinet"):
            for rel, h in json.loads((base / "input.json").read_bytes())[
                "inputs"
            ].items():
                src = ROOT / rel
                if src.suffix in (".py", ".yaml"):
                    assert sha(src) == h, rel
                    files.append(src)
    meta = lab.read(lab.MANIFEST)
    files.extend(
        [
            lab.MANIFEST,
            ROOT / meta["geometry"],
            ROOT / "paper/tables/illustrated_metrics.json",
        ]
    )
    files.extend(ROOT / meta["analysis_dir"] / s for s in meta["sources"])
    files.extend(
        ROOT / "scripts" / f"wo06_{name}.py" for name in ("trials", "lab", "cabinet")
    )
    return sorted(set(files))


def checkpoints(args):
    """Recreate the exact trials paths and final tensors, keeping every registered checkpoint."""
    import torch
    import wo06_trials as nav

    from prowl_tomo.metrics import binary_auc, position_rmse

    torch.set_num_threads(1)
    key, dest = args
    seed = int(key[1:])
    data = []
    for i in (0, 1):
        with np.load(BANK / f"{key[0]}{i}.npz") as archive:
            data.append(
                {
                    k: archive[k]
                    for k in ("free_space_mask", "rssi_dbm", "cfr_freq_std_db")
                }
            )
            if i == 0:
                wall = archive["internal_obstacle_mask"]
                ap = archive["ap_xyz_m"][:, :2]
    with np.load(TRIALS / key / "act.npz") as a:
        path = list(map(tuple, a["path"]))

    def fixed_route(graph, flown, *args):
        return list(path[len(flown) :])

    keep = np.ones_like(wall)
    keep[[0, -1], :] = keep[:, [0, -1]] = False
    keep[tuple(np.array(path).T)] = False
    records = []
    arrays = {"path": np.asarray(path), "domain": keep}
    for bands, name in [(1, "act"), (2, "act_dual")]:
        with patch.object(
            nav.on, "goal_route", nav.STRATEGY if bands == 1 else fixed_route
        ):
            run = nav.orig.flight(data, path[0], seed, f"online_blind_active{bands}")
        with np.load(TRIALS / key / f"{name}.npz") as expected:
            for field in ("path", "samples", "initial_xy", "initial_p0"):
                np.testing.assert_array_equal(run[field], expected[field])
            for field in ("ap_hat", "p0", "sigma", "prediction"):
                np.testing.assert_array_equal(run["frames"][-1][field], expected[field])
        assert run["path"] == path and [f["edge"] for f in run["frames"]] == [
            60,
            120,
            240,
            360,
            480,
        ]
        for frame in run["frames"]:
            edge = frame["edge"]
            z = frame["sigma"].reshape(bands, *wall.shape)
            assert np.all(z >= 0) and np.isfinite(z).all()
            assert not z.mean(0)[tuple(np.asarray(path[: edge + 1]).T)].any()
            arrays[f"{name}_{edge}_sigma"] = z
            arrays[f"{name}_{edge}_ap_hat"] = frame["ap_hat"]
            records.append(
                {
                    "seed": seed,
                    "bands": bands,
                    "distance_m": edge / 4,
                    "ap_rmse_m": position_rmse(frame["ap_hat"], ap),
                    "fixed_auc": binary_auc(wall[keep], z.mean(0)[keep]),
                    "n": int(keep.sum()),
                    "n_positive": int(wall[keep].sum()),
                }
            )
    np.savez_compressed(dest / (key + ".npz"), **arrays)
    print(key, "verified both final maps and paths", flush=True)
    return key, records


def trace_filter():
    """Instrument the power-only update. Omit one receiver likelihood term locally, never carry it forward."""
    from scipy.ndimage import map_coordinates

    from prowl_tomo.localization import correct

    cfg = json.loads((ROOT / "configs/experiments_wo03e.yaml").read_bytes())
    with np.load(TRIALS / "D101/test.npz") as f, np.load(TRIALS / "D101/act.npz") as a:
        truth, odom, seed, obs = f["truth"], f["odom"], int(f["seed"]), f["obs"][:, :3]
        radio, expected = a["prediction"], a["power"]
    reference = correct(odom, obs, radio, cfg, np.random.default_rng([seed, 6]))
    np.testing.assert_allclose(reference, expected, atol=1e-10, rtol=0)
    n, step = cfg["particles"], cfg["step_m"]
    extent = np.array(radio.shape[:2][::-1]) * step
    rng = np.random.default_rng([seed, 6])
    xy = np.broadcast_to(odom[0], (n, 2)).copy()
    bias = rng.normal(0, cfg["particle_bias_sd_m_per_edge"], (n, 2))
    logw = np.zeros(n)

    def weights(values):
        w = np.exp(values - values.max())
        return w / w.sum()

    result = []
    for j, (motion, measured) in enumerate(
        zip(np.diff(odom, axis=0), obs[1:], strict=True), 1
    ):
        xy = xy + motion - bias + rng.normal(0, 0.015, (n, 2))
        bias += rng.normal(0, 0.001, (n, 2))
        coords = xy[:, ::-1].T / step - 0.5
        pred = np.column_stack(
            [
                map_coordinates(layer, coords, order=1, mode="nearest")
                for layer in radio.transpose(2, 0, 1)
            ]
        )
        prior = logw.copy()
        terms = 2 * np.log1p(((measured - pred) / cfg["rf_scale_db"]) ** 2 / 3)
        bounds = 12 * np.any((xy < 0) | (xy > extent), axis=1)
        logw -= terms.sum(axis=1)
        logw -= bounds
        logw -= logw.max()
        w = weights(logw)
        pre = weights(prior)
        pos = w @ xy
        np.testing.assert_allclose(pos, expected[j], atol=1e-10, rtol=0)
        ess = 1 / (w @ w)
        right = xy[:, 0] > 11

        def error(q, goal=truth[j]):
            return float(np.linalg.norm(q - goal))

        row = {
            "step": j,
            "distance_m": j * step,
            "true_x_m": truth[j, 0],
            "true_y_m": truth[j, 1],
            "prior_x_m": (pre @ xy)[0],
            "posterior_x_m": pos[0],
            "posterior_y_m": pos[1],
            "prior_error_m": error(pre @ xy),
            "boundary_only_error_m": error(weights(prior - bounds) @ xy),
            "error_m": error(pos),
            "ess": ess,
            "resample_after": bool(ess < 0.6 * n),
            "prior_mass_x_gt11": pre[right].sum(),
            "post_mass_x_gt11": w[right].sum(),
        }
        for idx in range(3):
            omitted = weights(
                prior - bounds - np.delete(terms, idx, axis=1).sum(axis=1)
            )
            row[f"obs_ap{idx + 1}_dbm"] = measured[idx]
            row[f"omit_ap{idx + 1}_error_m"] = error(omitted @ xy)
            for tag, mask in (("left", xy[:, 0] < 10.5), ("right", right)):
                v = pre[mask]
                row[f"{tag}_ap{idx + 1}_dbm"] = (
                    float(np.average(pred[mask, idx], weights=v))
                    if v.sum() > 0
                    else None
                )
        result.append(row)
        offset = rng.random()
        if ess < 0.6 * n:
            ids = np.searchsorted(w.cumsum(), (offset + np.arange(n)) / n).clip(
                max=n - 1
            )
            xy, bias = xy[ids], bias[ids]
            logw.fill(0)
    assert np.diff([0.0] + [r["error_m"] for r in result]).argmin() + 1 == 41
    return result


def survey():
    """Recompute pair-gated playback, 35 leave-one-out folds and check the archived full-data fields."""
    from wo06_cabinet import build_maps
    from wo06_lab import ev, lab, m, window

    room, tiles, xy, channels, old, _ = lab.load(False)
    given = np.array(room.center(room.aps["AP-2"]))
    c = channels[1]
    gate, values = window(c, np.arange(35))
    assert gate == ev.CH1_BAND
    repeat = ev.reduce_frames(old, gate)
    summary = {
        "tiles": tiles,
        "power_db": values,
        "repeated_abs_db": abs(repeat - values[tiles.tolist().index([10, 2])]),
        "shadow": ev.shadow(tiles, xy, values, given),
        "cfo": {},
        "replay": {},
    }
    for ch in (1, 11):
        frames = np.vstack(channels[ch])
        summary["cfo"][str(ch)] = ev.describe(frames, ev.dominant(frames[:, 0]))
    for view in ("raw", "clean"):
        summary["replay"][view] = ev.replay(tiles, xy, c, view == "clean")
        print("U200", view, "replay complete", flush=True)
    folds = []
    for j in range(35):
        training = np.delete(np.arange(35), j)
        band, obs = window(c, training)
        assert band == gate
        fit = m.refit(xy, obs, j, m.INPUTS["blind_prowl_n20"])
        np.testing.assert_array_equal(fit["train_indices"], training)
        fit.update(truth_db=obs[j], gate=vars(band))
        folds.append(fit)
    summary["loo"] = folds
    fits = build_maps(xy, values, np.arange(35), given)
    with np.load(CAB / "fields.npz") as check:
        for name, rec in fits.items():
            for key, arr in rec.items():
                np.testing.assert_allclose(
                    arr, check[f"all_{name}_{key}"], rtol=0, atol=1e-9
                )
    print("35 folds and five full-data maps checked", flush=True)
    return summary


def plain(obj):
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main():
    with evidence("course_replay", cli().parse_args().attempt, inputs()) as dest:
        trace = trace_filter()
        save(dest / "trace.json", plain(trace))
        jobs = [(key, dest) for key in KEYS]
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(checkpoints, job) for job in jobs]
            measured = survey()
            save(dest / "u200.json", plain(measured))
            curves = dict(q.result() for q in futures)
        save(
            dest / "metrics.json",
            plain(
                {
                    "checkpoints": curves,
                    "verified_endpoints": 2 * len(curves),
                    "j0_updates": len(trace),
                    "loo_folds": len(measured["loo"]),
                }
            ),
        )


if __name__ == "__main__":
    main()

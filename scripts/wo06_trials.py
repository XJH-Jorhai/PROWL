"""WO-06. All estimation stays blind unless the run label specifies known APs."""

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch

import numpy as np
import run_wo03e_long_horizon as orig
import torch
from wo06_evidence import DEFAULT, PLAN, ROOT, cli, evidence, save, verified

from prowl_tomo import online as on
from prowl_tomo.localization import correct
from prowl_tomo.metrics import binary_auc, position_rmse, rmse
from prowl_tomo.planner import FlightGraph

CFG = orig.CFG
rng = on.rng
STRATEGY = on.goal_route


def data_files():
    verified(DEFAULT)
    files = list(DEFAULT.glob("*.npz")) + [DEFAULT / "receipt.json"]
    for name in ["sim_scenes_v1.json", "sim_scenes_5ghz_v1.json"]:
        f = ROOT / "data/manifests" / name
        files += [f] + [
            ROOT / e["npz"] for e in json.loads(f.read_bytes())["scenes"].values()
        ]
    return files + [
        ROOT / "simulation/scene_specs.py",
        ROOT / "scripts/run_wo03d_unified.py",
        ROOT / "scripts/run_wo03e_long_horizon.py",
    ]


def load(k):
    if k in "ABC":
        return orig.base.load(orig.NAMES["ABC".index(k)])
    data = []
    for b in range(2):
        with np.load(DEFAULT / f"{k}{b}.npz") as f:
            data.append({key: f[key] for key in f.files if key != "cfr_complex"})
    return data


def test_route(graph, seed):
    # Persistent self-avoiding walk. Restarts are geometry-only.
    g = rng(seed, 901)
    for _ in range(1024):
        path = [graph.nodes[g.integers(len(graph.nodes))]]
        while len(path) < 97:
            options = [q for q in graph.edges[path[-1]] if q not in path]
            if not options:
                break
            if len(path) > 1:
                straight = tuple(2 * a - b for a, b in zip(path[-1], path[-2]))
                if straight in options and g.random() < 0.77:
                    path.append(straight)
                    continue
            path.append(options[g.integers(len(options))])
        if len(path) == 97:
            assert not graph.collisions(path) and len(set(path)) == 97
            return path
    raise ValueError("geometry-only test route not found")


def test_inputs(data, graph, seed):
    cells = test_route(graph, seed)
    truth = graph.xy(cells)
    g = rng(seed, 4)
    angle = g.uniform(0, 2 * np.pi, 2)
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    eps = g.normal(0, CFG["odom_increment_sd_m"], (96, 2))
    eps -= eps.mean(axis=0)
    eps += direction[0] * CFG["endpoint_bias_m"] / 96
    odom = truth + np.vstack(([0.0, 0.0], eps.cumsum(0)))
    assert np.isclose(np.linalg.norm((odom - truth)[-1]), 2.0)
    z = []
    y, x = np.array(cells).T
    for i, d in enumerate(data):
        v = d["rssi_dbm"][:, y, x].T
        z.append(v + rng(seed, 5 + 100 * i).normal(0, CFG["noise_sd_db"], v.shape))
    return {
        "seed": seed,
        "test": cells,
        "truth": truth,
        "odom": odom,
        "offset": 0.5 * direction[1],
        "obs": np.column_stack(z),
    }


def random_route(graph, path, xy, model, spreads, gen):
    # Same stratified reachable set as online.goal_route.
    p, d = graph.tree(path[-1])
    t = len(path) - 1
    goals = sorted(q for q, l in d.items() if 0 < l <= 480 - t and (t + l) % 2 == 0)
    if not goals:
        return [graph.edges[path[-1]][0]]
    n = min(len(goals), CFG["nbv_candidates"])
    idx = ((np.arange(n) + gen.random(n)) * len(goals) / n).astype(int)
    return graph.path(p, goals[idx[gen.integers(n)]])


def coverage(graph, path, xy, model, spreads, gen):
    with patch.dict(model.cfg, coverage_edges=481):
        return STRATEGY(graph, path, xy, model, spreads, gen)


def budget(signals, path, seed, bands):
    # Replay observations at their original time indices, then decimate.
    read, _ = orig.base.sensors(signals[:bands], seed)
    stream = [read(cell) for cell in path[::2]]
    samples = path[0 : 480 : 2 * bands]
    y, s = map(np.asarray, zip(*stream[:240:bands]))
    shape = signals[0]["free_space_mask"].shape
    n = len(y[0]) // bands
    initial = rng(seed, 3).uniform(0.5, np.array(shape[::-1]) * 0.25 - 0.5, (n, 2))
    span = CFG["unknown_p0_offset_db"]
    p0 = np.repeat(CFG["p0_prior_dbm"][:bands], n) + rng(seed, 8).uniform(
        -span, span, n * bands
    )
    model = on.RadioField(
        shape, initial, CFG, seed, "cpu", unknown=True, initial_p0=p0, bands=bands
    )
    model.prior.copy_(model.tensor(p0))
    xy = (np.array(samples)[:, ::-1] + 0.5) * 0.25
    for edge in range(12, 481, 12):
        last = min(edge // (2 * bands) + 1, len(samples))
        cp = edge in CFG["checkpoints_edges"]
        if edge <= 60 or cp or edge % 24 == 0:
            on.envelope(model, xy[:last], y[:last])
        if edge >= 60:
            steps = CFG["checkpoint_steps"] if cp else CFG["field_steps"]
            model.fit(
                xy[:last], y[:last], s[:last], steps, visited_cells=path[: edge + 1]
            )
    grid = (np.indices(shape)[::-1].reshape(2, -1).T + 0.5) * 0.25
    frame = {
        "edge": 480,
        "ap_hat": model.ap.detach().mean(0).numpy(),
        "p0": model.power.detach().mean(0).numpy(),
        "sigma": model.sigma(),
        "prediction": model.predict(grid).mean(0).reshape(*shape, -1),
    }
    return {
        "path": path,
        "samples": samples,
        "initial_xy": initial,
        "initial_p0": p0,
        "frames": [frame],
    }


def filter_result(test, pred, sigma, offset=0, off=False):
    odom = test["odom"] + offset * test["offset"]
    if off:
        pred = np.zeros((*pred.shape[:2], 1))
        obs = np.zeros((97, 1))
    else:
        obs = test["obs"][:, : pred.shape[2]]
    return correct(odom, obs, pred, CFG, rng(test["seed"], 6), sigma=sigma)


def error(track, test):
    d = np.linalg.norm(track - test["truth"], axis=1)
    assert np.isfinite(d).all()
    return {
        "ate_m": rmse(d),
        "n_over_2m": int((d > 2).sum()),
        "max_m": float(d.max()),
        "p95_m": float(np.quantile(d, 0.95)),
    }


def score(test, frame, mask, data):
    wall = data[0]["internal_obstacle_mask"]
    air = mask & data[0]["free_space_mask"]
    n = len(data[0]["ap_xyz_m"])
    pred = frame["prediction"]
    sigma = frame["sigma"].reshape(-1, *wall.shape).mean(0)
    p = sigma[mask] >= 4
    t = wall[mask]
    ref = data[0]["rssi_dbm"][:, air].T
    output = {
        "auc": binary_auc(t, sigma[mask]),
        "f1": float(2 * (p & t).sum() / (p.sum() + t.sum())),
        "rmse_low_db": rmse(pred[air, :n] - ref),
    }
    if pred.shape[-1] > n:
        output["rmse_high_db"] = rmse(pred[air, n:] - data[1]["rssi_dbm"][:, air].T)
    tracks = {}
    for key, m in [("power", None), ("wall", sigma)]:
        tracks[key] = filter_result(test, pred, m)
        if pred.shape[-1] > n:
            tracks["low_" + key] = filter_result(test, pred[:, :, :n], m)
    tracks["shift"] = filter_result(test, pred, sigma, 1)
    output.update({k: error(v, test) for k, v in tracks.items()})
    return output, tracks


def trial(dest, k, seed):
    torch.set_num_threads(1)
    data = load(k)
    graph = FlightGraph(data[0]["free_space_mask"], 0.25)
    starts = [q for q in graph.nodes if sum(q) % 2 == 0]
    start = starts[rng(seed, 0).integers(len(starts))]
    test = test_inputs(data, graph, seed + 1000 * ("ABCDEF".index(k) + 1))
    signals = [
        {
            field: d[field]
            for field in ("free_space_mask", "rssi_dbm", "cfr_freq_std_db")
        }
        for d in data
    ]
    folder = dest / f"{k}{seed}"
    folder.mkdir()
    np.savez(folder / "test.npz", **test)
    ap = data[0]["ap_xyz_m"][:, :2]
    runs = {}

    def add(key, bands=1, known=False, selector=STRATEGY, fixed=None, **kw):
        if fixed:
            route = runs[fixed]["path"]

            def selector(graph, path, *args):
                return list(route[len(path) :])

        with (
            patch.object(on, "goal_route", selector),
            patch.object(orig, "CFG", dict(CFG, **kw)),
        ):
            run = orig.flight(
                signals,
                start,
                seed,
                ("oracle_ap_active" if known else "online_blind_active") + str(bands),
                ap if known else None,
            )
        if fixed:
            assert run["path"] == route
        runs[key] = run

    add("act")
    add("cov", selector=coverage)
    add("random", selector=random_route)
    add("nohint", cfr_boundary_bonus=0.0)
    add("plain", fixed="act", cfr_min_weight=1.0)
    add("act_known", fixed="act", known=True)
    add("known", known=True)
    add("known_blind", fixed="known")
    add("act_dual", fixed="act", bands=2)
    add("known2", bands=2, known=True)
    add("dual", bands=2)
    for nb in (1, 2):
        runs[f"equal{nb}"] = budget(signals, runs["act"]["path"], seed, nb)
    mask = np.ones_like(graph.free)
    mask[[0, -1], :] = mask[:, [0, -1]] = False
    for run in runs.values():
        assert (
            run["path"][0] == start
            and len(run["path"]) == 481
            and not graph.collisions(run["path"])
        )
        mask[tuple(np.array(run["path"]).T)] = False
    blank = np.zeros((*mask.shape, 1))
    base = {
        "odom": test["odom"],
        "off": filter_result(test, blank, None, off=True),
        "shift_off": filter_result(test, blank, None, 1, True),
    }
    np.savez(folder / "baseline.npz", mask=mask, **base)
    info = {
        "seed": seed,
        "room": k,
        "n": int(mask.sum()),
        "wall_n": int(data[0]["internal_obstacle_mask"][mask].sum()),
        "free_n": int((mask & graph.free).sum()),
        "reference": {m: error(track, test) for m, track in base.items()},
        "runs": {},
    }
    for key, run in runs.items():
        last = run["frames"][-1]
        path = run["path"]
        visited = np.zeros_like(mask)
        visited[tuple(np.array(path).T)] = True
        sigma = last["sigma"].reshape(-1, *mask.shape)
        assert (
            np.isfinite(sigma).all()
            and sigma.min() >= 0
            and not sigma[:, visited].any()
        )
        assert np.isfinite(last["prediction"]).all()
        m, tracks = score(test, last, mask, data)
        m.update(
            ap_rmse_m=position_rmse(last["ap_hat"], ap),
            sample_n=len(run["samples"]),
            bands=len(sigma),
            coverage=int(visited.sum()),
            shared_path=len(set(test["test"]) & set(path)),
            shared_samples=len(set(test["test"]) & set(run["samples"])),
            gain_m=info["reference"]["off"]["ate_m"] - m["wall"]["ate_m"],
        )
        info["runs"][key] = m
        np.savez(
            folder / f"{key}.npz",
            **{i: run[i] for i in ("path", "samples", "initial_xy", "initial_p0")},
            **last,
            **tracks,
        )
    save(folder / "metrics.json", info)
    return info


def main():
    args = cli().parse_args()
    with evidence("trials", args.attempt, data_files()) as dest:
        start = time.monotonic()
        results = {}
        with ProcessPoolExecutor(max_workers=6) as pool:
            jobs = {
                pool.submit(trial, dest, k, s): f"{k}{s}"
                for k, seeds in PLAN["seeds"].items()
                for s in seeds
            }
            for j in as_completed(jobs):
                name = jobs[j]
                results[name] = j.result()
                print(
                    name, len(results), round(time.monotonic() - start, 1), flush=True
                )
        assert len(results) == 18
        save(dest / "metrics.json", dict(sorted(results.items())))


if __name__ == "__main__":
    main()

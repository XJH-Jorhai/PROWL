"""Exploratory sensitivity after primary results. Revisit each map on ten fresh routes."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import wo06_trials as nav
from scipy.spatial.distance import cdist
from wo06_evidence import HOME, PLAN, ROOT, cli, evidence, save, verified

SOURCE = HOME / "wo06_trials/attempt1"
POLICIES = ("act", "cov", "random")


def controls(data, graph, run, seed):
    # Only on-path low-band readings. No reference AP or wall masks.
    read, _ = nav.orig.base.sensors(data[:1], seed)
    y = np.asarray([read(tuple(cell))[0] for cell in run["samples"]])
    xy = graph.xy(run["samples"])
    shape = graph.free.shape
    grid = (np.indices(shape)[::-1].reshape(2, -1).T + 0.5) * graph.step

    def loss(q):
        return (
            5
            * nav.CFG["path_exponent"]
            * np.log10(cdist(q, run["ap_hat"]) ** 2 + nav.CFG["dz_m"] ** 2)
        )

    dist = (y + loss(xy)).mean(0) - loss(grid)
    w = 1 / np.maximum(cdist(grid, xy), 1e-6) ** 2
    idw = (w @ y) / w.sum(1, keepdims=True)
    return [q.reshape(*shape, -1) for q in (dist, idw)]


def compute(job):
    dest, k, s = job
    name = f"{k}{s}"
    data = nav.load(k)
    graph = nav.FlightGraph(data[0]["free_space_mask"], 0.25)
    maps = {}
    trace = {}
    paths = {}
    with np.load(SOURCE / name / "baseline.npz") as a:
        mask = a["mask"] & graph.free
    for key in POLICIES:
        with np.load(SOURCE / name / f"{key}.npz") as f:
            p = f["prediction"]
            maps[key] = (p, f["sigma"].reshape(graph.free.shape))
            maps[key + "_power"] = (p, None)
            paths[key] = set(map(tuple, f["path"]))
            if key == "act":
                dist, idw = controls(data, graph, f, s)
                maps["distance"] = (dist, None)
                maps["idw"] = (idw, None)
                maps["off"] = (p, None)
    trace.update(distance=dist, idw=idw)
    ref = data[0]["rssi_dbm"][:, mask].T
    rmse = {
        key: nav.rmse(p[mask] - ref)
        for key, (p, _) in maps.items()
        if key in ("distance", "idw", "act")
    }
    rows = []
    for j in range(11):
        seed = s + 1000 * ("ABCDEF".index(k) + 1) + 10000 * j
        test = nav.test_inputs(data, graph, seed)
        tr = {
            key: nav.filter_result(test, p, sigma, off=key == "off")
            for key, (p, sigma) in maps.items()
        }
        tr["odom"] = test["odom"]
        if j == 0:
            # Recheck the predeclared run before new routes.
            a = json.loads((SOURCE / name / "metrics.json").read_bytes())
            for key in POLICIES:
                assert (
                    abs(
                        nav.error(tr[key], test)["ate_m"]
                        - a["runs"][key]["wall"]["ate_m"]
                    )
                    < 1e-10
                )
        trace.update({f"j{j}_{key}": track for key, track in tr.items()})
        trace[f"j{j}_truth"] = test["truth"]
        trace[f"j{j}_obs"] = test["obs"]
        rows.append(
            {
                "j": j,
                "seed": seed,
                "overlap": {key: len(paths[key] & set(test["test"])) for key in paths},
                "scores": {key: nav.error(v, test) for key, v in tr.items()},
            }
        )
    np.savez(dest / f"{name}.npz", **trace)
    print(name, flush=True)
    return name, {"rmse": rmse, "rows": rows}


def main():
    verified(SOURCE)
    files = nav.data_files() + [
        ROOT / "scripts/wo06_trials.py",
        SOURCE / "receipt.json",
    ]
    for name in (*POLICIES, "baseline", "metrics"):
        files += list(
            SOURCE.glob("*/" + name + (".json" if name == "metrics" else ".npz"))
        )
    with (
        evidence("routes", cli().parse_args().attempt, files) as dest,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        results = dict(
            pool.map(
                compute, [(dest, k, s) for k, v in PLAN["seeds"].items() for s in v]
            )
        )
        save(dest / "metrics.json", results)


if __name__ == "__main__":
    main()

"""Recompute Fig. 7 RTI and two Fig. 3 baselines from growing observation sets."""
import csv
import json
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from prowl_tomo import baselines_external as ext

OUT = ROOT / "outputs/readme"
INDEX = json.loads((ROOT / "audit/runs.json").read_bytes())
SCENES = ("D101", "E109", "F131")
NAV = json.loads((ROOT / "configs/experiments_wo03e.yaml").read_bytes())
CFG = json.loads((ROOT / "configs/experiments_wo03g.yaml").read_bytes())


def run(group, name):
    return ROOT / INDEX[group]["directory"] / name


def survey_data(key):
    # Same observation generator, sample order and float32 boundary as Fig. 3.
    seed = int(key[1:])
    with np.load(run("trials", key + "/known2.npz")) as trial:
        path, ap = trial["path"], trial["initial_xy"]
        assert path.shape == (481, 2)
        np.testing.assert_array_equal(path[::2], trial["samples"])
    y, x = path[::2].T
    obs = []
    for b in (0, 1):
        with np.load(run("bank", key[0] + str(b) + ".npz")) as bank:
            power = bank["rssi_dbm"][:, y, x].T
            shape = bank["rssi_dbm"].shape[1:]
        g = np.random.default_rng([seed, 2 + 100*b])
        obs.append(power + g.normal(0, NAV["noise_sd_db"], power.shape))
    values = np.column_stack(obs)
    identities = json.loads(run("arena", "metrics.json").read_bytes())[key]["identity"]
    for name, a in [("rssi_dbm", values), ("track", path.astype("<i4")), ("ap", ap)]:
        assert hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() == identities[name]
    obs = values.astype("f4").reshape(len(x), 2, -1).transpose(0, 2, 1).astype(float)
    return path, ap.astype("f4").astype(float), obs, shape


def survey(inputs, n):
    path, ap, obs, shape = inputs
    travelled = path[:2*n-1]
    visited = np.zeros(shape, bool)
    visited[tuple(travelled.T)] = True
    rx = (travelled[::2, ::-1] + .5)*NAV["step_m"]
    return ext.Survey(rx, ap, obs[:n], visited, NAV["step_m"], NAV["dz_m"], NAV["path_exponent"])


def lab_series():
    """Refit Fig. 7 using only the first n channel-1 measurement groups."""
    import run_wo04b2_real_lab as lab
    from prowl_tomo import real_lab_eval as ev
    from lab_refit import fit_maps

    room, tiles, xy, frames, _, _ = lab.load(False)
    ap = np.array(room.center(room.aps["AP-2"]))
    with (ROOT/"results/lab_sequence.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    sites = np.array([(int(q["column"]),int(q["row"])) for q in rows])
    elapsed = np.array([float(q["elapsed_minutes"]) for q in rows])
    records = json.loads((ROOT/"data/lab/measurements.json").read_bytes())["recordings"]
    timeline = sorted((q["elapsed_s"], q["tile_xy"]) for q in records if q["channel"]==1)
    clock = np.array([t for t, _ in timeline])
    np.testing.assert_array_equal(sites, [q for _, q in timeline])
    np.testing.assert_allclose(elapsed, (clock-clock[0])/60, rtol=0, atol=1e-10)
    order = [tiles.tolist().index(q) for q in sites.tolist()]
    assert len(set(order)) == 35 and np.all(np.diff(elapsed)>0)
    fields, stats = [], []
    for n in range(1,36):
        ids = order[:n]
        measurements = [frames[1][j] for j in ids]
        gate = ev.dominant(np.concatenate([q[:,0] for q in measurements]))
        y = np.array([ev.reduce_frames(q,gate) for q in measurements],float)
        assert np.isfinite(y).all()
        x, d, w, cov = ev.links(xy[ids], [ap])
        visited = np.zeros(ev.SHAPE, bool)
        visited[sites[:n,1]-1,sites[:n,0]-1] = True
        fit = fit_maps(x,d,w,y,visited.ravel(),cov)
        field = fit["Classic_RTI"].reshape(ev.SHAPE)
        assert np.isfinite(field).all() and field.min()>=0 and not field[visited].any()
        fields.append(field)
        dof = n-np.linalg.matrix_rank(x)
        row, col = np.unravel_index(field.argmax(),field.shape)
        valid = dof>0 and field.max()>1e-9
        stats.append(dict(n=n, elapsed_min=elapsed[n-1], center_hz=gate.center_hz,
                          half_width_hz=gate.half_width_hz, residual_df=dof,
                          coverage=int((d>0).any(0).sum()), peak_db_m=field.max(),
                          peak_column=col+1 if valid else "", peak_row=row+1 if valid else ""))
    with np.load(run("course_motion","prefixes.npz")) as archive:
        np.testing.assert_array_equal(sites,archive["tiles"])
        np.testing.assert_array_equal(elapsed,archive["elapsed_min"])
        np.testing.assert_allclose(fields[9::5],archive["fields"],atol=1e-9,rtol=0)
    with np.load(run("cabinet","fields.npz")) as archive:
        np.testing.assert_allclose(fields[-1].ravel(),archive["all_given_ap2_Classic_RTI"].ravel(),
                                   atol=1e-9,rtol=0)
    with (OUT/"cabinet35.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    np.savez_compressed(OUT/"cabinet35.npz", fields=fields, sites=sites, elapsed=elapsed)
    return stats


def fit_scene(key):
    """Exact prefix CV. Reuse the geometry kernel only, never future observables."""
    from scipy.linalg import cho_factor, cho_solve

    source = survey_data(key)
    seed = int(key[1:])
    cfg = CFG["rti"]
    full = survey(source, 241)
    # Row blocks are per sampled position. A leading principal submatrix is
    # exactly the kernel of that prefix. The grid contains no wall labels.
    grid = full.grid()
    kernels = []
    products = {}
    for width in cfg["lambda_m"]:
        w = ext.ellipse_weights(full.rx, full.ap, grid, width)
        for delta in cfg["delta_m"]:
            wc = w @ ext.covariance(grid, delta)
            products[(width,delta)] = wc
            kernels.append((width, delta, w, w @ wc.T))
    results, occupancy, chosen = [], [], []
    for n in range(1, 242):
        s = survey(source, n)
        adjusted = s.rssi + s.path_loss(s.rx)
        _, groups = np.unique(s.rx, axis=0, return_inverse=True)
        folds = np.random.default_rng(seed).permutation(groups.max()+1) % cfg["folds"]
        assignments = folds[groups]
        ikv = ext.fit_r07(s, CFG["r07"])["score"]
        occupancy.append(ikv)
        if len(folds) < cfg["folds"]:
            results.append(np.full(s.visited.shape, np.nan))
            chosen.append([n, np.nan, np.nan, np.nan])
            continue
        target = []
        for f in range(cfg["folds"]):
            train = assignments != f
            rows = np.repeat(train, len(s.ap))
            ref = np.quantile(adjusted[train], cfg["reference_quantile"], axis=0)
            loss = (ref-adjusted).reshape(-1, 2)
            target.append((np.flatnonzero(rows), np.flatnonzero(~rows), loss[rows], loss[~rows]))
        best = np.inf
        for width, delta, w, kernel in kernels:
            costs = np.zeros(len(cfg["alpha"]))
            for tr, val, yt, yv in target:
                block = kernel[np.ix_(tr,tr)]
                active = products[(width,delta)][tr].T
                valid = w[val]
                diag = np.diag(block).copy()
                for j, alpha in enumerate(cfg["alpha"]):
                    np.fill_diagonal(block, diag+alpha)
                    coef = cho_solve(cho_factor(block,lower=True,check_finite=False),yt,check_finite=False)
                    # solve_rti clips negative cells and zeroes visited ones.
                    # Apply both masks before forming held-out predictions.
                    native = active @ coef
                    native[s.visited.ravel()] = 0
                    costs[j] += np.square(valid @ np.maximum(native,0) - yv).sum()
            if costs.min() < best:
                best = costs.min()
                opt = (width, delta, cfg["alpha"][costs.argmin()])
        width, delta, alpha = opt
        w = ext.ellipse_weights(s.rx, s.ap, grid, width)
        ref = np.quantile(adjusted, cfg["reference_quantile"], axis=0)
        y = (ref-adjusted).reshape(-1,2)
        native = ext.solve_rti(w, y, ext.covariance(grid, delta), alpha, s.visited)
        line = ext.line_integrals(s, native)
        scale = (line*(w@native)).sum(0)/np.maximum((line*line).sum(0), 1e-12)
        field = (native*scale).mean(1).reshape(s.visited.shape)
        if n in (3, 17, 61, 121, 181, 241):
            original = ext.fit_rti(s,cfg,seed)[1]["score"]
            np.testing.assert_allclose(field, original, atol=1e-9, rtol=0)
        results.append(field)
        chosen.append([n, *opt])
        if n % 40 == 0:
            print(key, n, flush=True)
    with np.load(run("arena", key+".npz")) as end:
        np.testing.assert_allclose(results[-1],end["rti_score"],atol=1e-9,rtol=0)
        np.testing.assert_array_equal(occupancy[-1],end["ikv_score"])
    np.savez_compressed(OUT/(key+".npz"), rti=results, ikv=occupancy, params=chosen)
    print(key, "241 updates verified",flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    if not __debug__:
        raise RuntimeError("Do not disable input checks")
    for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
        os.environ[key] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    lab_series()
    print("35 lab fits; original six and final reference agree",flush=True)
    if "--lab-only" not in sys.argv:
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(fit_scene, SCENES))

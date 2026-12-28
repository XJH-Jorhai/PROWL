"""WO-06. Propagate reconstructed 5.2 GHz channels into WO-03i estimators."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import run_wo03i_physical_scaling as old
import torch
from wo06_evidence import HOME, ROOT, cli, evidence, save, verified
from wo06_trials import data_files

WIDE = HOME / "wo06_wide"
HIST = HOME / "wo06_replications/i1/metrics.json"
MODES = ("ideal", "all")
BW = (20, 160, 320)


def compute(job):
    torch.set_num_threads(1)
    out, name, room, seed, run, cfg, n = job
    src = WIDE / "attempt1" / room
    with np.load(src / "channels.npz") as h:
        ry, rx = h["y"], h["x"]
    with np.load(src / "estimates.npz") as a:
        ind = [list(a["variants"]).index(s) for s in MODES]
        assert a["bw"].tolist() == list(BW)
        fp = a["fp"][ind]
    truth = old.base.load(name)[0]
    path, p0, noise = old.paired_inputs(run, seed, cfg, n)
    ap = truth["ap_xyz_m"][:, :2]
    np.testing.assert_array_equal(ap, run["initial_xy"])
    visited = np.zeros_like(truth["free_space_mask"])
    visited[tuple(path.T)] = True
    assert truth["free_space_mask"][visited].all()
    y, x = path[::2].T
    xy = (path[::2, ::-1] + 0.5) * cfg["step_m"]

    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), device="cuda", dtype=torch.float32
        )

    scores = {}
    maps = {}
    for j, bw in enumerate(BW):
        ref = np.full((n, *visited.shape), -225, np.float32)
        ref[:, ry, rx] = fp[0, j, :, :n].T
        for i, mode in enumerate(MODES):
            key = f"{mode}_{bw}"
            grid = ref.copy()
            grid[:, ry, rx] = fp[i, j, :, :n].T
            obs = grid[:, y, x].T + noise[1, :, :n]
            l = old.SingleLinks(
                tensor(xy),
                tensor(ap),
                tensor(obs),
                torch.as_tensor(visited, device="cuda"),
                tensor(p0[1, :n]),
                cfg["step_m"],
                cfg["ray_samples"],
                cfg["dz_m"],
                cfg["path_exponent"],
                cfg["p0_prior_sd_db"],
            )
            fits = old.fit(l, cfg, seed, 1)
            scores[key] = {}
            maps[key + "_obs"] = obs
            for m, v in fits.items():
                res = old.arena.evaluate(l, v, [dict(truth, rssi_dbm=ref)], cfg)
                scores[key][m] = res["metrics"]
                maps[key + m] = np.asarray(res["sigma"], np.float32)
                maps[key + m + "_p0"] = np.asarray(res["power"], np.float32)
    np.savez(out / f"{room}{seed}.npz", **maps)
    print(room, seed, "done", flush=True)
    return scores


def differences(a, b):
    d = abs(a.astype(float) - b)
    return {
        "n": int(d.size),
        "mae": float(d.mean()),
        "gt01": int((d > 0.1).sum()),
        "gt1": int((d > 1).sum()),
        "gt6": int((d > 6).sum()),
        "max": float(d.max()),
    }


def main():
    man = json.loads(old.MANIFEST.read_bytes())
    exp = json.loads(old.arena.SOURCE.read_bytes())
    cached = json.loads(HIST.read_bytes())
    files = (
        data_files()
        + [
            ROOT / "scripts" / s
            for s in [
                "wo06_trials.py",
                "run_wo03i_physical_scaling.py",
                "run_wo03f_arena.py",
            ]
        ]
        + [old.MANIFEST, old.arena.SOURCE, HIST]
    )
    for key in (1, 2):
        d = verified(WIDE / f"attempt{key}")
        files += [d / "receipt.json", *d.rglob("*.npz")]
    files += [ROOT / e["npz"] for e in man["scenes"].values()]
    with evidence("wide_maps", cli().parse_args().attempt, files) as dest:
        summary = {}
        with ProcessPoolExecutor(max_workers=2) as pool:
            for room, (name, scene) in zip("ABC", exp["scenes"].items(), strict=True):
                entry = man["scenes"][name]
                n = entry["original_count"]
                runs = scene["trials"]
                with np.load(WIDE / "attempt1" / room / "channels.npz") as f:
                    y, x = f["y"], f["x"]
                with np.load(ROOT / entry["npz"]) as z:
                    oldfp = np.stack([z[f"fp_{b}"][:, y, x].T for b in BW])
                bundle = []
                for i in (1, 2):
                    with np.load(WIDE / f"attempt{i}" / room / "estimates.npz") as f:
                        bundle.append(f["fp"][0])
                compare = {}
                for j, b in enumerate(BW):
                    a = bundle[0][j]
                    compare[str(b)] = {
                        "old": differences(a, oldfp[j]),
                        "repeat": differences(a, bundle[1][j]),
                    }
                jobs = [
                    (
                        dest,
                        name,
                        room,
                        t["seed"],
                        t["runs"][old.CFG["track"]],
                        exp["config"],
                        n,
                    )
                    for t in runs
                ]
                result = list(pool.map(compute, jobs))
                trials = {}
                for t, v, c in zip(
                    runs, result, cached["scenes"][name]["trials"], strict=True
                ):
                    assert t["seed"] == c["seed"]
                    for b in BW:
                        v[f"archived_bank_{b}"] = {
                            m: f["metrics"]
                            for m, f in c["cases"][f"fp{b}"]["methods"].items()
                        }
                    trials[str(t["seed"])] = v
                summary[room] = {"diffs": compare, "trials": trials}
                save(dest / "metrics.json", summary)


if __name__ == "__main__":
    main()

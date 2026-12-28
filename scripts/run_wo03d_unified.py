"""Run WO-03d from a clean checkout. Truth is confined to the simulator and evaluation."""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"simulation")]
from scene_specs import specifications, wall_pairs
from prowl_tomo.online import online_blind_active, oracle_ap_active, rng
from prowl_tomo.localization import correct, novel_outbound, revisit
from prowl_tomo.metrics import map_scores, position_rmse, rmse
from prowl_tomo.planner import FlightGraph

OUT = ROOT/"outputs/experiments/wo03d_unified_embodied"
CFG = json.loads((ROOT/"configs/experiments_wo03d.yaml").read_text())
METHODS = ["odom_only", "pure_tomo", "wall_aware_pure_tomo", "wall_aware_dualband"]


def load(name):
    result = []
    for file in ("sim_scenes_v1.json", "sim_scenes_5ghz_v1.json"):
        entry = json.loads((ROOT/"data/manifests"/file).read_text())["scenes"][name]
        path = ROOT/entry["npz"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(path)
        with np.load(path) as d:
            result.append({k: d[k] for k in d.files if k != "cfr_complex"})
    return result


def sensors(data, seed):
    # Only current-cell links and a bounded local collision stencil leave the simulator.
    free = data[0]["free_space_mask"]
    streams = [rng(seed, 2+i*100) for i in range(len(data))]
    radius = CFG["local_radius_cells"]

    def sense(cell):
        y, x = cell
        a, b = max(0, y-radius), max(0, x-radius)
        return map(tuple, np.argwhere(~free[a:y+radius+1, b:x+radius+1])+[a, b])

    def receive(cell):
        if not free[cell]:
            raise ValueError("collision")
        links = [d["rssi_dbm"][:, *cell] for d in data]
        return (np.concatenate([y+g.normal(0, CFG["noise_sd_db"], len(y)) for y, g in zip(links, streams)]),
                np.concatenate([d["cfr_freq_std_db"][:, *cell] for d in data]))
    return receive, sense


def evaluate(run, data, graph):
    path = run["path"]
    run["collisions"] = graph.collisions(path)
    if run["collisions"] or len(path) != 241:
        raise ValueError("invalid flight")
    d = data[0]
    truth = d["ap_xyz_m"][:, :2]
    test = graph.free & (np.indices(graph.free.shape).sum(0)%2 == 1)
    reference = np.concatenate([band["rssi_dbm"][:, test].T for band in data], axis=1)
    for frame in run["frames"]:
        seen = np.zeros_like(test)
        seen[tuple(np.array(path[:frame["edge"]+1]).T)] = True
        fields = np.atleast_3d(frame["sigma"]) if len(data)==2 else frame["sigma"][None]
        if fields.min() < 0 or fields[:, seen].any():
            raise ValueError("projection")
        pred = frame["prediction"][test]
        scores = map_scores(pred, reference, fields.mean(0), d["internal_obstacle_mask"],
                            d["material_id_grid"], CFG, seen)
        scores["ap_rmse_m"] = position_rmse(frame["ap_hat"], truth)
        for i in range(len(data)):
            sl = slice(i*len(truth), (i+1)*len(truth))
            scores[["rmse24_db", "rmse52_db"][i]] = rmse(pred[:, sl]-reference[:, sl])
        if len(data)==2 and "wood_auc" in scores:
            for mid, material in enumerate(("concrete", "wood"), 1):
                mask = d["internal_obstacle_mask"] & (d["material_id_grid"]==mid) & ~seen
                means = fields[:, mask].mean(1)
                scores[material+"_sigma"] = means.tolist()
                scores[material+"_ratio"] = float(means[1]/means[0]) if means[0] else None
        frame["metrics"] = scores


def localize(data, graph, seed, runs):
    # Require novelty relative to BOTH exploration tracks. No RF-dependent path selection.
    paths = [run["path"] for run in runs]
    samples = [run["samples"] for run in runs]
    union, sampled = sum(paths, []), sum(samples, [])
    outbound = novel_outbound(graph, union, sampled, CFG, rng(seed, 7))
    cells = outbound+outbound[-2::-1]
    truth, odom = revisit(graph.xy(outbound), CFG, rng(seed, 4))
    result = dict(truth=truth, collisions=graph.collisions(cells),
                  non_sample_fraction=np.mean([q not in set(sampled) for q in cells]),
                  unflown_fraction=np.mean([q not in set(union) for q in cells]))
    if result["collisions"] or result["non_sample_fraction"] < .7:
        raise ValueError("novelty")
    noise = [rng(seed, 5), rng(seed, 105)]
    obs = [d["rssi_dbm"][:, *np.array(cells).T].T for d in data]
    obs = [y+g.normal(0, CFG["noise_sd_db"], y.shape) for y, g in zip(obs, noise)]
    estimates = {METHODS[0]: odom}
    for i, method in enumerate(METHODS[1:]):
        dual = int(i==2)
        f = runs[dual]["frames"][-1]
        density = f["sigma"].mean(0) if dual else f["sigma"]
        estimates[method] = correct(odom, np.concatenate(obs[:dual+1], axis=1), f["prediction"],
                                    CFG, rng(seed, 6), sigma=density if i else None)
    ate = {k: position_rmse(v, truth) for k, v in estimates.items()}
    result.update(trajectories=estimates, ate_m=ate,
                  reduction_pct={k: 100*(1-v/ate[METHODS[0]]) for k, v in ate.items()})
    return result


def trial(data, seed, device):
    graph = FlightGraph(data[0]["free_space_mask"], CFG["step_m"])
    starts = [q for q in graph.nodes if sum(q)%2==0]
    start = starts[rng(seed, 0).integers(len(starts))]
    runs = {}
    for policy in (online_blind_active, oracle_ap_active):
        for bands in (1, 2):
            args = (graph.free.shape, start, *sensors(data[:bands], seed), bands, CFG, seed, device)
            if policy is oracle_ap_active:
                args += (data[0]["ap_xyz_m"][:, :2],)
            run = policy(*args)
            runs[policy.__name__+str(bands)] = run
    for key, run in runs.items():
        evaluate(run, data[:int(key[-1])], graph)
    # Known-AP maps isolate transition effects from AP estimation error (WO-03c protocol).
    loc = localize(data, graph, seed, [runs["oracle_ap_active"+str(i)] for i in (1, 2)])
    for run in runs.values():
        for f in run["frames"]:
            del f["prediction"]
    return dict(seed=seed, runs=runs, novel_path=loc)


def physical(spec, data):
    probes = [wall_pairs(spec, d) for d in data]
    result = {}
    for material in probes[0]:
        lo, hi = [np.array(p[material]["samples_db"]) for p in probes]
        # Same along-wall location appears at two offsets. Pair and average within location.
        delta = (hi-lo).reshape(-1, 2, 9).mean(1).ravel() if material=="wood" else hi-lo
        result[material] = dict(low_db=lo, high_db=hi, medians_db=[np.median(lo), np.median(hi)],
                                mean_delta_db=delta.mean(), n=len(delta),
                                p_greater=wilcoxon(delta, alternative="greater").pvalue)
    return result


def encode(x):
    return x.tolist() if isinstance(x, np.ndarray) else x.item()


def main():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    if git("status", "--porcelain"):
        raise RuntimeError("commit inputs first")
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(commit=git("rev-parse", "HEAD"), config=CFG, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
                  device=torch.cuda.get_device_name(), scenes={})
    for name, spec in specifications()["scenes"].items():
        data = load(name)
        section = dict(probes=physical(spec, data), trials=[])
        report["scenes"][name] = section
        for seed in CFG["seeds"]:
            rec = trial(data, seed, "cuda")
            section["trials"].append(rec)
            print(name, seed, [(k, round(m["ap_rmse_m"], 3), round(m["unvisited_wall_auc"], 3))
                               for k, r in rec["runs"].items() for m in [r["frames"][-1]["metrics"]]],
                  rec["novel_path"]["ate_m"], flush=True)
            (OUT/"metrics.json").write_text(json.dumps(report, default=encode, allow_nan=False))


if __name__ == "__main__":
    main()
    from prowl_tomo.reporting import publish
    publish()

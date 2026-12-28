"""Paired passive Wi-Fi replay. Only NumPy and SciPy required. No device access."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import functools
import operator

import numpy as np
import scipy

from prowl_tomo.localization import correct
from prowl_tomo.planner import FlightGraph
from prowl_tomo.revisit_guard import estimate, evidence


def read(p):
    return json.loads((ROOT / p).read_bytes())


def save(p, x):
    p.write_text(
        json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


IX = read("experiments/WO06-run-index.json")["runs"]
IX["motion"] = read("experiments/course-motion-index.json")
IX["anchor"] = read("experiments/course-anchor-index.json")
CFG = read("configs/experiments_wo03e.yaml")
PLAN = read("configs/wo06_holdout.yaml")
IDS = [room + str(sd) for room in "ABCDEF" for sd in PLAN["seeds"][room]]
DIR = ROOT / "outputs/experiments/guard_v11"
METHODS = ["raw", "off", "old", "anchor", "motion", "radio", "joint"]
CANDIDATES = [(w, g) for g in (False, True) for w in (0.12, 0.30, 0.60)]
BASIS = (
    "configs/experiments_wo03e.yaml",
    "configs/wo06_holdout.yaml",
    "experiments/WO06-run-index.json",
    "experiments/course-motion-index.json",
    "experiments/course-anchor-index.json",
    "scripts/course_guard.py",
    "src/prowl_tomo/revisit_guard.py",
    "src/prowl_tomo/localization.py",
    "src/prowl_tomo/planner.py",
    "experiments/course-guard.md",
)


def file(stage, f):
    m = IX[stage]
    p = Path(m["directory"])
    assert sha(p / "receipt.json") == m["receipt"]
    assert sha(p / f) == read(p / "receipt.json")["outputs"][f], (stage, f)
    return ROOT / p / f


def long_data(k, j, archive, pred, bank=None, graph=None, stride=False):
    """Original path policy. Truth is used only for simulating odometry, RSS and scoring."""
    seed = int(k[1:]) + 1000 * ("ABCDEF".index(k[0]) + 1) + 10000 * j
    channels = pred.shape[-1]
    if j < 11:
        truth = archive[f"j{j}_truth"]
        obs = archive[f"j{j}_obs"][:, :channels]
    else:
        g = np.random.default_rng([seed, 901])
        for _ in range(1024):
            path = [graph.nodes[g.integers(len(graph.nodes))]]
            while len(path) < 97:
                options = [q for q in graph.edges[path[-1]] if q not in path]
                if not options:
                    break
                if len(path) > 1:
                    straight = tuple(
                        2 * a - b for a, b in zip(path[-1], path[-2], strict=True)
                    )
                    if straight in options and g.random() < 0.77:
                        path.append(straight)
                        continue
                path.append(options[g.integers(len(options))])
            if len(path) == 97:
                break
        assert len(set(path)) == 97 and not graph.collisions(path)
        truth = graph.xy(path)
        y, x = np.array(path).T
        obs = bank[:, y, x].T + np.random.default_rng([seed, 5]).normal(
            0, CFG["noise_sd_db"], (97, channels)
        )
    if stride:
        idx = np.arange(97) % 3 != 2
        truth, obs = truth[idx], obs[idx]
    n = len(truth) - 1
    g = np.random.default_rng([seed, 4])
    angle = g.uniform(0, 2 * np.pi, 2)
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    eps = g.normal(0, CFG["odom_increment_sd_m"], (n, 2))
    biased = eps - eps.mean(0) + direction[0] * CFG["endpoint_bias_m"] / n
    odoms = {
        model: truth + np.vstack(([0.0, 0.0], delta.cumsum(0)))
        for model, delta in [("biased", biased), ("jitter", eps)]
    }
    if j < 11:
        np.testing.assert_allclose(
            odoms["biased"], archive[f"j{j}_odom"], atol=1e-12, rtol=0
        )
    return truth, obs, odoms, [seed, 6]


def score(x, truth):
    e = np.linalg.norm(x - truth, axis=1)
    return [float(np.sqrt((e**2).mean())), float(e[-1]), float(e.max())]


def load_map(k):
    with np.load(file("trials", k + "/act.npz")) as f:
        return f["prediction"]


def develop(k):
    pred = load_map(k)
    results = []
    with np.load(file("routes", k + ".npz")) as a:
        for j in range(11):
            truth, obs, odoms, _ = long_data(k, j, a, pred)
            for condition, odom in odoms.items():
                stats = evidence(odom, obs, pred)
                results.append(
                    [
                        condition,
                        score(odom, truth)[0],
                        score(estimate(stats)[0], truth)[0],
                        *[
                            score(estimate(stats, *args)[0], truth)[0]
                            for args in CANDIDATES
                        ],
                    ]
                )
    return results


def dev(dest, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = functools.reduce(operator.iadd, pool.map(develop, IDS[:9]), [])
    means = {}
    for key in ("biased", "jitter"):
        data = [r[1:] for r in rows if r[0] == key]
        assert len(data) == 99
        means[key] = np.mean(data, axis=0).tolist()
    loss = [
        a + 5 * max(0, b - means["jitter"][0] - 0.02)
        for a, b in zip(means["biased"][2:], means["jitter"][2:], strict=True)
    ]
    choice = CANDIDATES[int(np.argmin(loss))]
    data = {
        "columns": ["raw", "motion", *CANDIDATES],
        "means": means,
        "loss": loss,
        "selected": choice,
    }
    print(json.dumps(data))
    save(dest / "choice.json", data)
    save(dest / "errors.json", rows)


def record(prefix, truth, obs, odom, seed, pred, args, check, tracks):
    """No use of truth or route labels by the estimators."""
    y, x = (odom[0, ::-1] / CFG["step_m"]).astype(int)
    blank = np.zeros((*pred.shape[:2], 1))

    def pf(vals, grid):
        return correct(odom, vals, grid, CFG, np.random.default_rng(seed))

    stats = evidence(odom, obs, pred)
    motion = estimate(evidence(odom))[0]
    np.testing.assert_allclose(motion, estimate(stats)[0], rtol=0, atol=1e-12)
    joint, info = estimate(stats, *args)
    methods = {
        "raw": odom,
        "off": pf(np.zeros((len(odom), 1)), blank),
        "old": pf(obs, pred),
        "anchor": pf(obs, pred.astype(float) + (obs[0] - pred[y, x])),
        "motion": motion,
        "radio": estimate(stats, args[0], False, equal_steps=False)[0],
        "joint": joint,
    }
    for name, old in check.items():
        np.testing.assert_allclose(methods[name], old, rtol=0, atol=1e-9)
    assert all(
        np.isfinite(v).all() and np.array_equal(v[0], odom[0]) for v in methods.values()
    )
    # Independently verify prefix invariance for new method, including the stop gate.
    end = 17
    short = estimate(evidence(odom[:end], obs[:end], pred), *args)[0]
    np.testing.assert_allclose(short, joint[:end], atol=1.0e-10, rtol=0)
    for name, v in {**methods, "truth": truth, "obs": obs, **info}.items():
        tracks[prefix + "_" + name] = v
    result = {}
    for name, xout in methods.items():
        for field, value in zip(
            ("rmse", "last", "max"), score(xout, truth), strict=True
        ):
            result[name + "_" + field] = value
    for x in ("stop", "rf_enabled", "regular"):
        result[x + "_count"] = int(info[x].sum())
    return result


def group(job):
    k, dest, args = job
    pred = load_map(k)
    out = []
    traces = {}

    def do(kind, j, mode, truth, obs, odom, rng, checks):
        prefix = f"{kind}_{j}_{mode}"
        values = record(prefix, truth, obs, odom, rng, pred, args, checks, traces)
        out.append(dict(tag=k, kind=kind, repeat=j, condition=mode, **values))

    f = k + ".npz"
    with np.load(file("motion", f)) as m, np.load(file("anchor", f)) as a:
        for j in range(10):
            for kind in ("hold", "loop"):
                for mode in ("biased", "jitter"):
                    prefix = f"{kind}_{mode}_"
                    do(
                        kind,
                        j,
                        mode,
                        m[kind + "_truth"][j],
                        m[kind + "_obs"][j],
                        m[prefix + "odom"][j],
                        [20261229, int(k[1:]), j, 4],
                        {
                            "old": m[prefix + "power"][j],
                            "off": m[prefix + "off"][j],
                            "anchor": a[prefix + "anchor"][j],
                        },
                    )
    with np.load(file("bank", k[0] + "0.npz")) as b:
        graph = FlightGraph(b["free_space_mask"], CFG["step_m"])
        bank = b["rssi_dbm"]
    seen = set()
    with np.load(file("routes", f)) as a:
        for j in range(21):
            for stride in [False, True] if j >= 11 else [False]:
                kind = (
                    "variable"
                    if stride
                    else ("new" if j >= 11 else ("extra" if j else "preset"))
                )
                truth, obs, odoms, seed = long_data(k, j, a, pred, bank, graph, stride)
                if not stride:
                    assert truth.tobytes() not in seen
                    seen.add(truth.tobytes())
                for mode, odom in odoms.items():
                    checks = {}
                    if j < 11 and mode == "biased":
                        checks = {"off": a[f"j{j}_off"], "old": a[f"j{j}_act_power"]}
                    do(kind, j, mode, truth, obs, odom, seed, checks)
    np.savez_compressed(dest / f, **traces)
    return out


def summarize(rows):
    out = {}
    for kind in ("hold", "loop", "preset", "extra", "new", "variable"):
        for model in ("biased", "jitter"):
            group = [r for r in rows if r["kind"] == kind and r["condition"] == model]
            assert len(group) == (9 if kind == "preset" else 90)
            a = {k: np.array([float(g[k + "_rmse"]) for g in group]) for k in METHODS}
            item = {"n": len(group)}
            for key, v in a.items():
                item[key] = {
                    "mean": float(v.mean()),
                    "median": float(np.median(v)),
                    "p95": float(np.quantile(v, 0.95)),
                    "worst": float(v.max()),
                    "maxpoint": max(float(r[key + "_max"]) for r in group),
                    "gt2": int((v > 2).sum()),
                    "better": {k: int((v < w - 1e-10).sum()) for k, w in a.items()},
                    "worse": {k: int((v > w + 1e-10).sum()) for k, w in a.items()},
                }
            den = float((a["off"] - a["old"]).mean())
            item["retention"] = (
                float((a["off"] - a["joint"]).mean()) / den if den > 0 else None
            )
            out[kind + "_" + model] = item
            print(
                kind,
                model,
                *[f"{a[k].mean():.4f}" for k in METHODS],
                "vs raw/old/M",
                *[item["joint"]["better"][k] for k in ["raw", "old", "motion"]],
                flush=True,
            )
    return out


def run(dest, workers, choice):
    args = read(choice / "choice.json")["selected"]
    assert tuple(args) in CANDIDATES
    assert (
        sha(choice / "choice.json")
        == read(choice / "receipt.json")["outputs"]["choice.json"]
    )
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(group, [(k, dest, args) for k in IDS[9:]])):
            rows += batch
            print(IDS[9 + i], len(batch), "comparisons", flush=True)
    assert len(rows) == 918
    with (dest / "pairs.csv").open("w", newline="", encoding="utf8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(dest / "metrics.json", summarize(rows))


def source_files(stage, choice):
    paths = list(BASIS)
    for k in IDS[:9] if stage == "dev" else IDS[9:]:
        paths.extend([file("routes", k + ".npz"), file("trials", k + "/act.npz")])
        if stage == "run":
            paths.extend(
                [
                    file("bank", k[0] + "0.npz"),
                    file("motion", k + ".npz"),
                    file("anchor", k + ".npz"),
                ]
            )
    if stage == "run":
        paths.extend([choice / "choice.json", choice / "receipt.json"])
    return {(ROOT / p).relative_to(ROOT).as_posix(): sha(p) for p in paths}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "run"))
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--dev", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    p = DIR / (args.stage + str(args.attempt))
    choice = DIR / ("dev" + str(args.dev))
    if not 1 <= args.workers <= 12:
        raise ValueError("Choose 1 to 12 workers")
    inputs = source_files(args.stage, choice)
    commit = None
    if (ROOT / ".git").exists():
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    p.mkdir(parents=True, exist_ok=False)
    save(
        p / "input.json",
        {
            "commit": commit,
            "inputs": inputs,
            "args": vars(args),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "python": sys.version.split()[0],
        },
    )
    if args.stage == "dev":
        dev(p, args.workers)
    else:
        run(p, args.workers, choice)
    assert inputs == source_files(args.stage, choice)
    save(
        p / "receipt.json",
        {
            "ok": True,
            "outputs": {f.name: sha(f) for f in sorted(p.iterdir()) if f.is_file()},
        },
    )


if __name__ == "__main__":
    main()

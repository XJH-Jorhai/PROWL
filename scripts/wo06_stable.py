"""Repeatability under an explicit deterministic configuration, separately from published runs."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import run_wo03f_arena as arena
import run_wo03h_los_carving as carve
import run_wo03i_physical_scaling as phys
import torch
from run_wo06 import oldfiles
from wo06_evidence import HOME, ROOT, cli, evidence, save, sha
from wo06_trials import CFG, data_files, load


def fix():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def prior(state):
    net = arena.SmallUNet()
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)


def train(dest):
    fix()
    st, info = arena.train_prior(arena.CFG["synthetic"], "cuda")
    net = prior(st).cuda()
    val = arena.calibrate(net, arena.CFG["synthetic"], arena.CFG["support_calibration"])
    torch.save(st, dest / "train.pt")
    save(dest / "train.json", {"info": info, "validation": val})


def repeat(job):
    dest, k, seed, run, entry, los = job
    fix()
    name = f"{k}{seed}"
    data = load(k)
    actual = torch.as_tensor

    def cpu(*args, **kw):
        kw["device"] = "cpu"
        return actual(*args, **kw)

    # The sensor callbacks always replay the same archived observations.
    with patch.object(torch, "as_tensor", cpu):
        l, spread, identity = arena.replay(run, data, seed, CFG)
    net = prior(
        torch.load(arena.WEIGHTS, map_location="cpu", weights_only=True)["state"]
    )
    baseline = carve.reconstruct(l, run["path"], spread, CFG, seed, net, 2.0, los)
    px = baseline["pixel_tv"]
    baseline["first"] = arena.refine(l, px[0], px[1], net, arena.CFG["pnp"])
    trained = prior(
        torch.load(dest / "train.pt", map_location="cpu", weights_only=True)
    )
    tau = json.loads((dest / "train.json").read_bytes())["validation"]["soft_threshold"]
    baseline["retrained"] = arena.refine(
        l, px[0], px[1], trained, arena.CFG["pnp"], soft_threshold=tau
    )
    metrics = {}
    fields = {}

    def store(key, links, fit, refs):
        row = arena.evaluate(links, fit, refs, CFG)
        metrics[key] = row["metrics"]
        fields[key + "_sigma"] = fit[0].detach().numpy()
        fields[key + "_power"] = fit[1].detach().numpy()

    for key, fit in baseline.items():
        store(key, l, fit, data)
    assert sha(ROOT / entry["npz"]) == entry["sha256"]
    with np.load(ROOT / entry["npz"]) as f:
        grid = dict(f)
    n = entry["original_count"]
    path, p0, noise = phys.paired_inputs(run, seed, CFG, n)
    y, x = path[::2].T

    def tensor(q):
        return actual(np.ascontiguousarray(q), dtype=torch.float32)

    hashes = {}
    for key, (count, signals) in phys.conditions(n).items():
        bands = len(signals)
        obs = np.concatenate(
            [
                grid[z][:count, y, x].T + noise[i, :, :count]
                for i, z in enumerate(signals, 2 - bands)
            ],
            axis=1,
        )
        initial = p0[-bands:, :count].ravel()
        links = (phys.Links if bands == 2 else phys.SingleLinks)(
            l.xy,
            tensor(grid["ap_xyz_m"][:count, :2]),
            tensor(obs),
            l.visited,
            tensor(initial),
            l.step,
            l.samples,
            l.dz,
            l.exponent,
            l.prior_sd,
        )
        fit = (phys.fit_single if bands == 1 else phys.fit_inr)(
            links, arena.CFG["inr"], seed
        )
        store(
            "scale_" + key,
            links,
            fit,
            [dict(data[0], rssi_dbm=grid[z][:count]) for z in signals],
        )
        hashes[key] = phys.digest(obs)
    np.savez(dest / f"{name}.npz", **fields)
    record = {"inputs": identity, "scaling": hashes, "scores": metrics}
    save(dest / f"{name}.json", record)
    print(dest.name, name, flush=True)
    return name, record


def main():
    parser = cli()
    parser.add_argument("--train", type=Path)
    args = parser.parse_args()
    if args.train:
        if (
            not args.train.is_relative_to(HOME / "wo06_stable")
            or (args.train / "train.pt").exists()
        ):
            raise ValueError(args.train)
        train(args.train)
        return
    files = oldfiles()
    e, f, h, i = [
        json.loads(files[k].read_bytes()) for k in ["wo03e", "wo03f", "wo03h", "wo03i"]
    ]
    man = json.loads(phys.MANIFEST.read_bytes())
    sources = data_files() + [
        arena.WEIGHTS,
        phys.MANIFEST,
        *files.values(),
        *[ROOT / x["npz"] for x in man["scenes"].values()],
    ]
    sources += [
        ROOT / "scripts" / s
        for s in [
            "wo06_trials.py",
            "run_wo03f_arena.py",
            "run_wo03g_external_baselines.py",
            "run_wo03h_los_carving.py",
            "run_wo03i_physical_scaling.py",
        ]
    ]
    assert e["config"] == CFG and phys.CFG["track"] == "oracle_ap_active2"
    with evidence("stable", args.attempt, sources) as dest:
        paths = []
        trained = []
        for j in ("rep1", "rep2"):
            q = dest / j
            q.mkdir()
            paths.append(q)
            subprocess.run(
                [sys.executable, "-B", "-u", __file__, "--train", str(q)], check=True
            )
            trained.append(json.loads((q / "train.json").read_bytes()))
        a, b = [
            torch.load(q / "train.pt", map_location="cpu", weights_only=True)
            for q in paths
        ]
        assert all(t["info"]["geometry"] == f["training"]["geometry"] for t in trained)
        report = {
            "train": [
                {
                    "epoch": t["info"]["best_epoch"],
                    "soft_threshold": t["validation"]["soft_threshold"],
                }
                for t in trained
            ],
            "weights_identical": all(torch.equal(a[k], b[k]) for k in a),
            "history_identical": trained[0]["info"]["history"]
            == trained[1]["info"]["history"],
            "trials": {},
        }
        save(dest / "metrics.json", report)
        jobs = []
        reference = {}
        for k, (name, sc) in zip("ABC", e["scenes"].items(), strict=True):
            for t, prev, scaled in zip(
                sc["trials"],
                f["scenes"][name]["trials"],
                i["scenes"][name]["trials"],
                strict=True,
            ):
                seed = t["seed"]
                reference[f"{k}{seed}"] = (
                    prev["input_sha256"],
                    {m: v["observed_sha256"] for m, v in scaled["cases"].items()},
                )
                jobs.append(
                    (
                        k,
                        seed,
                        t["runs"][phys.CFG["track"]],
                        man["scenes"][name],
                        h["selection"]["selected"],
                    )
                )
        results = []
        for q in paths:
            with ProcessPoolExecutor(max_workers=5) as pool:
                pending = [pool.submit(repeat, (q, *job)) for job in jobs]
                result = dict(p.result() for p in as_completed(pending))
                results.append(result)
        for label, (identity, hashes) in reference.items():
            first, second = [s[label] for s in results]
            assert all(
                t["inputs"] == identity and t["scaling"] == hashes
                for t in (first, second)
            )
            with (
                np.load(paths[0] / f"{label}.npz") as x,
                np.load(paths[1] / f"{label}.npz") as y,
            ):
                diffs = {k: float(np.max(abs(x[k] - y[k]))) for k in x.files}
            report["trials"][label] = {
                "metrics_equal": first == second,
                "max_abs": diffs,
            }
        save(dest / "metrics.json", report)


if __name__ == "__main__":
    main()

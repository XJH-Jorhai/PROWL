"""Post-hoc paired filter replay. Decompose the one-point shift, holding steps 1..48 fixed."""

import csv
import json

import numpy as np
from wo06_evidence import PLAN, ROOT, cli, evidence, save, sha

from prowl_tomo.localization import correct

RUNS = json.loads((ROOT / "experiments/WO06-run-index.json").read_bytes())["runs"]
INDEX = [ROOT / f"experiments/course-{key}-index.json" for key in ("motion", "anchor")]
RUNS.update(
    {
        x: json.loads(p.read_bytes())
        for x, p in zip(("motion", "anchor"), INDEX, strict=True)
    }
)
CFG = json.loads((ROOT / "configs/experiments_wo03e.yaml").read_bytes())
NAMES = dict(zip("DEF", ["错位隔墙", "带柱通道", "多门分区"], strict=True))
PARTS = ("base", "anchor", "map_only", "noise_only")


def files():
    used = [
        *INDEX,
        ROOT / "experiments/WO06-run-index.json",
        ROOT / "experiments/course-anchor-diagnosis.md",
    ]
    for key in ("bank", "trials", "motion", "anchor"):
        idx = RUNS[key]
        folder = ROOT / idx["directory"]
        receipt = folder / "receipt.json"
        assert sha(receipt) == idx["receipt"]
        rec = json.loads(receipt.read_bytes())
        assert rec["ok"]
        used.append(receipt)
        if key == "bank":
            entries = [s + "0.npz" for s in NAMES]
        else:
            suffix = "/act.npz" if key == "trials" else ".npz"
            entries = [f"{s}{seed}{suffix}" for s in NAMES for seed in PLAN["seeds"][s]]
        for fn in entries + ["input.json"]:
            assert sha(folder / fn) == rec["outputs"][fn]
            used.append(folder / fn)
        if key in ("motion", "anchor"):
            deps = json.loads((folder / "input.json").read_bytes())["inputs"]
            for code in (
                "configs/experiments_wo03e.yaml",
                "src/prowl_tomo/localization.py",
            ):
                assert sha(ROOT / code) == deps[code]
    return used


def rmse(v):
    return float(np.sqrt(np.mean(np.square(v))))


def replay(scene, seed, out, rows):
    tag = f"{scene}{seed}"

    def source(stage, name):
        return np.load(ROOT / RUNS[stage]["directory"] / name)

    with (
        source("bank", scene + "0.npz") as bank,
        source("trials", tag + "/act.npz") as field,
        source("motion", tag + ".npz") as m,
        source("anchor", tag + ".npz") as a,
    ):
        radio = field["prediction"]
        cells = m["cells"]
        y, x = cells[0]
        start_true = bank["rssi_dbm"][:, y, x].astype(float)
        shift = start_true - radio[y, x]
        arrays = {"start_map_residual_db": shift}
        for kind in ("loop", "hold"):
            motion = (
                cells if kind == "loop" else np.repeat(cells[:1], len(cells), axis=0)
            )
            truth, obs = m[kind + "_truth"], m[kind + "_obs"]
            assert np.all(truth == (motion[:, ::-1] + 0.5) * CFG["step_m"])
            pr = radio[tuple(motion.T)]
            assert len(obs) == 10 and len(pr) == 49
            eta = obs[:, 0] - start_true
            arrays[kind + "_noise_db"] = eta
            np.testing.assert_allclose(
                eta, m["loop_obs"][:, 0] - start_true, atol=1e-10, rtol=0
            )
            for mode in ("biased", "jitter"):
                pref = kind + "_" + mode + "_"
                odom = m[pref + "odom"]
                result = {k: [] for k in PARTS}
                for j in range(10):
                    row = {
                        "layout": NAMES[scene],
                        "seed": seed,
                        "draw": j,
                        "motion": kind,
                        "odom": mode,
                    }
                    delta = obs[j, 0] - pr[0]
                    np.testing.assert_allclose(
                        delta, shift + eta[j], atol=1e-10, rtol=0
                    )
                    for method, offset in zip(
                        PARTS, (np.zeros_like(delta), delta, shift, eta[j]), strict=True
                    ):
                        adjusted = (
                            radio if method == "base" else radio.astype(float) + offset
                        )
                        track = correct(
                            odom[j],
                            obs[j],
                            adjusted,
                            CFG,
                            np.random.default_rng([20261229, seed, j, 4]),
                        )
                        if method in ("base", "anchor"):
                            expected = (
                                m[pref + "power"]
                                if method == "base"
                                else a[pref + "anchor"]
                            )
                            np.testing.assert_allclose(
                                track, expected[j], atol=1e-10, rtol=0
                            )
                        result[method].append(track)
                        err = np.linalg.norm(track - truth[j], axis=1)
                        # Evaluate only the 48 updates. Do not count the fitted initial power.
                        row[method + "_power_rmse_db"] = rmse(
                            obs[j, 1:] - pr[1:] - offset
                        )
                        row[method + "_position_rmse_m"] = rmse(err)
                        if kind == "loop":
                            for step in (12, 24, 36, 48):
                                row[f"{method}_step{step}_m"] = float(err[step])
                    rows.append(row)
                for method in PARTS:
                    arrays[pref + method] = np.stack(result[method])
        np.savez_compressed(out / (tag + ".npz"), **arrays)
    print(tag, "checked and replayed", flush=True)


def summarize(rows):
    summary = {}
    for kind in ("loop", "hold"):
        for mode in ("biased", "jitter"):
            sub = [r for r in rows if r["motion"] == kind and r["odom"] == mode]
            assert len(sub) == 90
            stats = {
                k: float(np.mean([r[k] for r in sub]))
                for k in sub[0]
                if k.startswith(tuple(s + "_" for s in PARTS))
            }
            for k in ("power_rmse_db", "position_rmse_m"):
                stats[k + "_worse"] = sum(
                    r["anchor_" + k] > r["base_" + k] for r in sub
                )
            summary[kind + "_" + mode] = stats
    return summary


if __name__ == "__main__":
    with evidence("course_diagnosis", cli().parse_args().attempt, files()) as dest:
        data = []
        for room in NAMES:
            for sd in PLAN["seeds"][room]:
                replay(room, sd, dest, data)
        with (dest / "anchor_diagnosis.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        metrics = summarize(data)
        save(dest / "metrics.json", metrics)
        print(json.dumps(metrics["loop_biased"], indent=2))

"""Post-hoc starting-power calibration control on frozen hold and square inputs.

Use one noisy observation at the known start to shift each predicted channel by
a constant. Apply it to the whole map, then update on steps 1..48 as before.
No later truth, static-state hint or parameter search is used for calibration.
"""

import json

import numpy as np
from wo06_course_motion import CFG, PLAN, ROOT, SCENES, N, source
from wo06_evidence import cli, evidence, save, sha

from prowl_tomo.localization import correct

INDEX = ROOT / "experiments/course-motion-index.json"
rec = json.loads(INDEX.read_bytes())
BASE = ROOT / rec["directory"]
receipt = BASE / "receipt.json"
assert sha(receipt) == rec["receipt"]
hashes = json.loads(receipt.read_bytes())["outputs"]


def inputs():
    items = [
        INDEX,
        receipt,
        ROOT / "scripts/wo06_course_motion.py",
        ROOT / "experiments/WO06-run-index.json",
        ROOT / "paper/tables/illustrated_metrics.json",
    ]
    for r in SCENES:
        for seed in PLAN["seeds"][r]:
            name = r + str(seed)
            data = BASE / (name + ".npz")
            assert sha(data) == hashes[data.name]
            items.extend([data, source("trials", name + "/act.npz")])
    return items


def estimate(out):
    rows = []
    for room in SCENES:
        for seed in PLAN["seeds"][room]:
            name = f"{room}{seed}"
            with np.load(source("trials", name + "/act.npz")) as z:
                radio = z["prediction"]
            tracks = {}
            with np.load(BASE / (name + ".npz")) as z:
                for kind in ("hold", "loop"):
                    for model in ("biased", "jitter"):
                        prefix = f"{kind}_{model}_"
                        result = []
                        for draw in range(N):
                            obs = z[kind + "_obs"][draw]
                            odom = z[prefix + "odom"][draw]
                            y, x = (odom[0, ::-1] / CFG["step_m"]).astype(int)
                            np.testing.assert_array_equal([y, x], z["cells"][0])
                            adjusted = radio.astype(float) + (obs[0] - radio[y, x])
                            estimate = correct(
                                odom,
                                obs,
                                adjusted,
                                CFG,
                                np.random.default_rng([20261229, seed, draw, 4]),
                            )
                            err = np.linalg.norm(
                                estimate - z[kind + "_truth"][draw], axis=1
                            )
                            result.append(estimate)
                            rows.append(
                                {
                                    "room": room,
                                    "seed": seed,
                                    "draw": draw,
                                    "motion": kind,
                                    "error_model": model,
                                    "anchor_rmse_m": float(np.sqrt(np.mean(err**2))),
                                }
                            )
                        tracks[prefix + "anchor"] = np.stack(result)
            np.savez_compressed(out / (name + ".npz"), **tracks)
    assert len(rows) == 360
    save(out / "metrics.json", {"rows": rows})


if __name__ == "__main__":
    with evidence("course_anchor", cli().parse_args().attempt, inputs()) as dest:
        estimate(dest)

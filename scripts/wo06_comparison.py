"""Recompute numeric deviations with explicit denominators. No score substitution."""

import json

import numpy as np
import torch
from run_wo06 import OUT, check_inputs, oldfiles, sha
from wo06_evidence import cli, evidence, save


def read(p):
    return json.loads(p.read_bytes())


def check():
    files = oldfiles()
    pairs = []
    for k in "fghi":
        folder = OUT / f"{k}1"
        info = read(folder / "input.json")
        receipt = read(folder / "receipt.json")
        check_inputs(info)
        assert receipt["passed"] and receipt["exit_code"] == 0
        assert receipt["console_sha256"] == sha(folder / "console.log")
        for name, digest in receipt["output_hashes"].items():
            assert sha(folder / name) == digest
        pairs.extend(
            [files["wo03" + k], folder / "metrics.json", folder / "receipt.json"]
        )
    return files, pairs


def diff(old, new):
    a, b = [np.asarray(x, dtype=float) for x in (old, new)]
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    d = abs(a - b)
    return {"max": float(d.max()), "n": a.size, "gt1e5": int((d > 1e-5).sum())}


def examine(out, room, seed, k, key, a, b, kind="fit"):
    assert a["metrics"].keys() == b["metrics"].keys()
    old = a["metrics"]
    new = b["metrics"]
    details = {
        x: diff(a[x], b[x])
        for x in (
            "sigma",
            "score",
            "power",
            "native_voxels",
            "occupancy_grid",
            "threshold",
        )
        if x in a
    }
    bykey = {m: abs(old[m] - new[m]) for m in old}
    changed = [m for m in old if f"{old[m]:.3f}" != f"{new[m]:.3f}"]
    out.append(
        {
            "k": k,
            "room": room,
            "seed": seed,
            "key": key,
            "kind": kind,
            "old": old,
            "new": new,
            "changes": changed,
            "arrays": details,
            "metrics": diff(list(old.values()), [new[m] for m in old]),
            "over": [m for m, v in bykey.items() if v > 1e-5],
        }
    )


def main():
    files, extra = check()
    old_pt = files["wo03f"].with_name("pnp_prior.pt")
    new_pt = OUT / "f1/pnp_prior.pt"
    with evidence(
        "comparison", cli().parse_args().attempt, extra + [old_pt, new_pt]
    ) as dest:
        out = []
        meta = {}
        for k in "fghi":
            a, b = read(files["wo03" + k]), read(OUT / f"{k}1/metrics.json")
            assert a["config"] == b["config"]
            if k == "f":
                old, new = [
                    torch.load(p, map_location="cpu", weights_only=True)["state"]
                    for p in (old_pt, new_pt)
                ]
                assert a["training"]["geometry"] == b["training"]["geometry"]
                assert old.keys() == new.keys()
                meta["training"] = {
                    "epoch": [q["training"]["best_epoch"] for q in (a, b)],
                    "threshold": [q["calibration"]["soft_threshold"] for q in (a, b)],
                    "geometry_count": len(a["training"]["geometry"]),
                    "weights": {m: diff(old[m].numpy(), new[m].numpy()) for m in old},
                }
            if k == "h":
                meta["los"] = [q["selection"]["selected"] for q in (a, b)]
            counts = 0
            for name, section in a["scenes"].items():
                room = name[6].upper()
                for x, y in zip(
                    section["trials"], b["scenes"][name]["trials"], strict=True
                ):
                    assert x["seed"] == y["seed"]
                    s = x["seed"]
                    if k == "i":
                        assert all(
                            x[m] == y[m]
                            for m in (
                                "path_sha256",
                                "visited_sha256",
                                "noise_sha256",
                                "initial_p0",
                            )
                        )
                        for key, v in x["cases"].items():
                            w = y["cases"][key]
                            assert v["observed_sha256"] == w["observed_sha256"]
                            counts += 1
                            for m, t in v["methods"].items():
                                examine(
                                    out, room, s, k, key + "." + m, t, w["methods"][m]
                                )
                    else:
                        assert x["input_sha256"] == y["input_sha256"]
                        counts += 1
                        if k == "f":
                            examine(
                                out,
                                room,
                                s,
                                k,
                                "first",
                                x["first_pass_pnp"],
                                y["first_pass_pnp"],
                            )
                        for m, t in x["methods"].items():
                            if k == "h" and m in y["fresh_controls"]:
                                examine(
                                    out,
                                    room,
                                    s,
                                    k,
                                    m,
                                    t,
                                    y["fresh_controls"][m],
                                    "fixed_vs_published",
                                )
                            else:
                                reused = (k == "g" and m.startswith("prowl")) or (
                                    k == "h" and m == "r07"
                                )
                                examine(
                                    out,
                                    room,
                                    s,
                                    k,
                                    m,
                                    t,
                                    y["methods"][m],
                                    "readback" if reused else "fit",
                                )
            meta[k] = {
                "inputs": counts,
                "old_script": a["report_script_sha256"],
                "new_script": b["report_script_sha256"],
            }
        sums = {}
        for k in "fghi":
            for key in sorted({r["key"] for r in out if r["k"] == k}):
                subset = [r for r in out if r["k"] == k and r["key"] == key]
                rows = [r["metrics"] for r in subset]
                arrays = [v for r in subset for v in r["arrays"].values()]
                sums[k + "." + key] = {
                    "kind": subset[0]["kind"],
                    "runs": len(subset),
                    "metrics": sum(a["n"] for a in rows),
                    "max_metric": max(a["max"] for a in rows),
                    "over": sum(a["gt1e5"] for a in rows),
                    "changed3": sum(len(r["changes"]) for r in subset),
                    "max_array": max((a["max"] for a in arrays), default=None),
                    "array_over": sum(a["gt1e5"] for a in arrays),
                }
        save(dest / "metrics.json", {"meta": meta, "summary": sums, "rows": out})
        print(len(out), "paired method records")


if __name__ == "__main__":
    main()

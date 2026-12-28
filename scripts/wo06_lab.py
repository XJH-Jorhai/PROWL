"""WO-06 U200. Repeated blocked analysis, offline only. No device APIs."""

from itertools import combinations

import numpy as np
import run_wo04b2_real_lab as lab
import run_wo05b_blind_closure as m
from wo06_evidence import ROOT, cli, evidence, save

from prowl_tomo import real_lab_eval as ev


def window(frames, train):
    b = ev.dominant(np.concatenate([frames[i][:, 0] for i in train]))
    y = np.array([ev.reduce_frames(f, b) for f in frames], float)
    return b, y


def refit(xy, y, train, test, given):
    train = train[np.isfinite(y[train])]
    test = test[np.isfinite(y[test])]
    u = xy[train]
    v = y[train]
    seen = np.zeros(ev.SHAPE, bool)
    seen[tuple((u[:, ::-1] / ev.STEP).astype(int).T)] = True
    out = {}
    for k, spec in m.INPUTS.items():
        ap = m.locate(u, v, spec, None if spec else given)
        x, d, w, cov = ev.links(xy, [ap])
        fit = m.fit_maps(x[train], d[train], w[train], v, seen.ravel(), cov)
        assert all(not fit[a][seen.ravel()].any() for a in m.IMAGES)
        pr = {
            "IDW": np.array(
                [
                    np.average(v, weights=1 / np.sum((u - xy[i]) ** 2, axis=1))
                    for i in test
                ]
            ),
            "Distance": x[test] @ fit["distance"],
            "Classic_RTI": x[test] @ fit["rti"] - w[test] @ fit["native"],
            "Pixel_TV": x[test] @ fit["pixel"] - d[test] @ fit["Pixel_TV"],
        }
        out[k] = {
            "ap": np.asarray(ap).tolist(),
            "to_reference_m": float(np.linalg.norm(ap - given)),
            "steps": int(fit["iterations"]),
            "pred": {k: a.tolist() for k, a in pr.items()},
        }
    return {
        "rows": out,
        "train": train.tolist(),
        "test": test.tolist(),
        "observed": y[test].tolist(),
    }


def grouped(tiles, xy, frames, given, order, seed):
    east = tiles[:, 0] >= 20
    near = (tiles[:, 0] == 6) & np.isin(tiles[:, 1], [6, 7])
    folds = []
    full = np.arange(len(east))
    errors = {
        k: {method: np.full(35, np.nan) for method in m.PREDICTORS} for k in m.INPUTS
    }
    back = np.full((35, len(ev.POLICIES), len(ev.BUDGETS)), np.nan)
    rng = np.random.default_rng(seed)
    for test in np.split(order, 5):
        train = np.setdiff1d(full, test)
        b, y = window(frames, train)
        block = refit(xy, y, train, test, given)
        block.update(held=test.tolist(), band=vars(b))
        for k, r in block["rows"].items():
            for a, p in r["pred"].items():
                errors[k][a][block["test"]] = np.abs(np.asarray(p) - block["observed"])
        # The replay gate is estimated only from the starting pair.
        z = []
        for i, j in combinations(train, 2):
            _, p = window(frames, [i, j])
            z.append(p)
        z = np.array(z)
        if not np.isfinite(z).all():
            raise ValueError("incomplete pair windows")
        dist = np.linalg.norm(xy[train, None] - xy[None, train], axis=-1)
        block["pairs"] = len(z)
        for h in test:
            w = 1 / np.sum((xy[train] - xy[h]) ** 2, axis=1)
            back[h] = ev.paired_fold(dist, w, z[:, train], z[:, h], east[train], rng)[
                :, :, 0
            ]
        folds.append(block)

    def summarize(e):
        return {
            "n": int(np.isfinite(e).sum()),
            "all_db": float(np.nanmean(e)),
            "east_db": float(np.nanmean(e[east])),
            "west_db": float(np.nanmean(e[~east])),
            "no_near_db": float(np.nanmean(e[~near])),
            "by_tile": [float(q) if np.isfinite(q) else None for q in e],
        }

    return {
        "folds": folds,
        "models": {
            k: {a: summarize(e) for a, e in d.items()} for k, d in errors.items()
        },
        "replay": {
            str(b): {p: summarize(back[:, i, j]) for i, p in enumerate(ev.POLICIES)}
            for j, b in enumerate(ev.BUDGETS)
        },
    }


def halves(frames, xy, given, ch):
    a = [f[: len(f) // 2] for f in frames]
    b = [f[len(f) // 2 :] for f in frames]
    init = np.concatenate([f[:, 0] for f in a])
    if not init.size:
        return {"early_count": 0}
    gate = ev.dominant(init)
    summaries = []
    vals = []
    for half in (a, b):
        all_hz = np.concatenate([f[:, 0] for f in half])
        y = np.asarray([ev.reduce_frames(f, gate) for f in half], float)
        ok = np.isfinite(y)
        z = {
            "n": len(all_hz),
            "inside": int(gate.accepts(all_hz).sum()),
            "points": int(ok.sum()),
            "mode": vars(ev.dominant(all_hz)),
        }
        if ch == 1 and ok.sum() >= 3:
            loc = m.locate(xy[ok], y[ok], ("PROWL", 2.0))
            z["ap_m"] = np.asarray(loc).tolist()
            z["to_reference_m"] = float(np.linalg.norm(loc - given))
        vals.append(y)
        summaries.append(z)
    err = vals[0] - vals[1]
    return {
        "early": summaries[0],
        "late": summaries[1],
        "common": int(np.isfinite(err).sum()),
        "mae_db": float(np.nanmean(abs(err))) if np.isfinite(err).any() else None,
    }


def main():
    meta = lab.read(lab.MANIFEST)
    src = ROOT / meta["analysis_dir"]
    snapshot = lab.read(src / "measurements.json")
    files = (
        [lab.MANIFEST, ROOT / meta["geometry"]]
        + [src / n for n in meta["sources"]]
        + [
            ROOT / "scripts" / s
            for s in [
                "run_wo03d_unified.py",
                "run_wo03e_long_horizon.py",
                "run_wo05b_blind_closure.py",
                "run_wo04b2_real_lab.py",
            ]
        ]
    )
    with evidence("lab", cli().parse_args().attempt, files) as dest:
        room, tiles, xy, channels, _, _ = lab.load(False)
        # Restrict temporal split to within-segment order. No across-date claims.
        last = {}
        for row in lab.csv_rows(src / "gemini/frames.csv"):
            sample = int(row["ltf_sample"])
            k = row["segment"]
            assert sample > last.get(k, -1)
            last[k] = sample
        given = np.asarray(room.center(room.aps["AP-2"]))
        times = [q["elapsed_s"] for q in snapshot["recordings"] if q["channel"] == 1]
        assert len(times) == 35 and len(set(times)) == 35
        out = {
            "tiles": tiles.tolist(),
            "verified_segments": len(snapshot["recordings"]),
            "history": len(snapshot["history"]),
            "n_frames": sum(len(f) for frames in channels.values() for f in frames),
            "halves": {
                str(ch): halves(frames, xy, given, ch)
                for ch, frames in channels.items()
            },
        }
        for i, (key, order) in enumerate(
            [
                ("x", np.lexsort((tiles[:, 1], tiles[:, 0]))),
                ("y", np.lexsort((tiles[:, 0], tiles[:, 1]))),
                ("time", np.argsort(times)),
            ]
        ):
            out[key] = grouped(tiles, xy, channels[1], given, order, 4006 + i)
            print(key, "done")
            save(dest / "metrics.json", out)


if __name__ == "__main__":
    main()

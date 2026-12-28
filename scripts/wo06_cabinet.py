"""Post-hoc U200 stress checks. All variants share observations from the same room."""

import numpy as np
from wo06_evidence import ROOT, cli, evidence, save
from wo06_lab import ev, lab, m, refit, window

from prowl_tomo.metrics import binary_auc


def build_maps(xy, y, use, given):
    pts = xy[use]
    v = y[use]
    seen = np.zeros(ev.SHAPE, bool)
    seen[tuple((pts[:, ::-1] / ev.STEP).astype(int).T)] = True
    result = {}
    for k, spec in m.INPUTS.items():
        ap = m.locate(pts, v, spec, None if spec else given)
        x, d, w, cov = ev.links(pts, [ap])
        fit = m.fit_maps(x, d, w, v, seen.ravel(), cov)
        result[k] = dict(
            ap=np.asarray(ap),
            covered=(d > 0).any(0) & ~seen.ravel(),
            **{z: fit[z] for z in m.IMAGES},
        )
    return result


def main():
    meta = lab.read(lab.MANIFEST)
    files = (
        [lab.MANIFEST, ROOT / meta["geometry"]]
        + [ROOT / meta["analysis_dir"] / s for s in meta["sources"]]
        + [
            ROOT / "scripts" / s
            for s in [
                "run_wo03d_unified.py",
                "run_wo03e_long_horizon.py",
                "run_wo05b_blind_closure.py",
                "run_wo04b2_real_lab.py",
                "wo06_lab.py",
            ]
        ]
    )
    with evidence("cabinet", cli().parse_args().attempt, files) as dest:
        room, tiles, xy, channels, _, _ = lab.load(False)
        given = np.array(room.center(room.aps["AP-2"]))
        idx = np.arange(len(xy))
        east = tiles[:, 0] >= 20
        near = (tiles[:, 0] == 6) & np.isin(tiles[:, 1], [6, 7])
        c = channels[1]
        halves = [[f[: len(f) // 2] for f in c], [f[len(f) // 2 :] for f in c]]
        early = ev.dominant(np.concatenate([f[:, 0] for f in halves[0]]))
        conditions = [
            ("all", c, ev.CH1_BAND, idx),
            ("ungated", c, None, idx),
            ("early", halves[0], early, idx),
            ("late", halves[1], early, idx),
            ("drop_near", c, ev.CH1_BAND, idx[~near]),
        ]
        maps = {}
        raw = {}
        summary = {}
        for name, frames, gate, use in conditions:
            y = np.array([ev.reduce_frames(f, gate) for f in frames], float)
            assert np.isfinite(y).all()
            train = use[~east[use]]
            # All cabinet-back locations held simultaneously. No test-side gate fit.
            if gate:
                band, blocked = window(frames, train)
            else:
                band, blocked = None, y
            fold = refit(xy, blocked, train, idx[east], given)
            assert len(fold["test"]) == 14
            for r in fold["rows"].values():
                r["mae_db"] = {
                    key: float(abs(np.asarray(p) - fold["observed"]).mean())
                    for key, p in r["pred"].items()
                }
            contrast = ev.shadow(tiles[use], xy[use], y[use], given)
            fits = build_maps(xy, y, use, given)
            maps[name] = fits
            z = contrast["fitted"]
            summary[name] = {
                "blocked": fold,
                "train_gate": vars(band) if gate else None,
                "drop_db": float(contrast["row7_drop_db"]),
                "exponent": float(z["exponent"]),
                "local_db": float(z["row7_excess_db"]),
                "regional_db": float(z["east_mean_db"] - z["west_mean_db"]),
                "models": {},
            }
            for k, a in fits.items():
                raw.update({name + "_" + k + "_" + t: v for t, v in a.items()})
        common = np.logical_and.reduce(
            [a["covered"] for v in maps.values() for a in v.values()]
        )
        cells = [(x + 1, y + 1) for y, x in np.ndindex(ev.SHAPE)]
        labels = {
            a.name: np.array([a.contains(t) for t in cells]) for a in room.obstacles
        }
        positive = labels["cabinet_center_vertical"]
        other = labels["cabinet_south"] | labels["cabinet_north"]
        domain = common & ~other
        uniform = {
            "n": int(domain.sum()),
            "positive": int(positive[domain].sum()),
            "cross": int(other[common].sum()),
        }
        for name, rows in maps.items():
            for k, a in rows.items():
                stats = {"offset_m": float(np.linalg.norm(a["ap"] - given))}
                for method in m.IMAGES:
                    field = a[method]
                    top = float(field[domain].max())
                    best = np.flatnonzero(domain & (field == top))
                    stats[method] = {
                        "auc": binary_auc(positive[domain], field[domain]),
                        "peaks": [cells[i] for i in best],
                        "max": top,
                    }
                summary[name]["models"][k] = stats
        np.savez(dest / "fields.npz", domain=domain, positive=positive, **raw)
        save(dest / "metrics.json", {"domain": uniform, "conditions": summary})
        print(uniform)


if __name__ == "__main__":
    main()

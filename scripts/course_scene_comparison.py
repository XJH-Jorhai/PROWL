"""Course figure 3. Replay archived data without refitting any radio map."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import course_plot_styles as visual
import numpy as np
from course_experiment_panels import NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/paper_course"
METHODS = {
    "rti": "RTI",
    "ikv": "IkV",
    "pixel_tv": "Pixel-TV",
    "masked_inr": "INR",
    "first": "PnP-B",
    "pnp_prior": "PnP-S",
    "pnp_prior_los": "PnP-SL",
}
DEVELOPMENT = dict(
    zip(
        "ABC",
        ("scene_a_partition", "scene_b_pillar_block", "scene_c_multimaterial_corridor"),
        strict=True,
    )
)
NAVY, TEAL, ORANGE = "#1B365D", "#106562", "#A54D22"


def archived_inputs(index, verify):
    rec = index["runs"]["arena"]
    manifest = verify(ROOT / rec["directory"] / "input.json", rec["input"])
    inputs = json.loads(manifest.read_bytes())["inputs"]

    def checked(path):
        path = Path(path)
        if path.is_absolute():
            path = path.relative_to(ROOT)
        return verify(ROOT / path, inputs[path.as_posix()])

    return checked


def scenes(room, runfile, checked):
    """Use the same AP coordinates, geometry, and 2.4/5.2 GHz channels as arena."""
    data = []
    for b, manifest in enumerate(("sim_scenes_v1", "sim_scenes_5ghz_v1")):
        if room in DEVELOPMENT:
            src = checked(f"data/manifests/{manifest}.json")
            path = json.loads(src.read_bytes())["scenes"][DEVELOPMENT[room]]["npz"]
        else:
            path = runfile("bank", room + str(b) + ".npz")
        with np.load(checked(path)) as f:
            data.append(
                {
                    k: f[k]
                    for k in (
                        "ap_xyz_m",
                        "material_id_grid",
                        "internal_obstacle_mask",
                        "free_space_mask",
                        "rssi_dbm",
                        "cfr_freq_std_db",
                    )
                }
            )
    for key in (
        "ap_xyz_m",
        "material_id_grid",
        "internal_obstacle_mask",
        "free_space_mask",
    ):
        np.testing.assert_array_equal(data[0][key], data[1][key])
    return data


def check_identity(data, trial, meta, cfg):
    # Same order and data types as run_wo03f_arena.replay. No model fitting.
    path = trial["path"]
    np.testing.assert_array_equal(trial["samples"], path[::2])
    assert path.shape == (481, 2)
    visited = np.zeros_like(data[0]["internal_obstacle_mask"], bool)
    visited[tuple(path.T)] = True
    y, x = path[::2].T
    obs = []
    spreads = []
    for band, d in enumerate(data):
        p = d["rssi_dbm"][:, y, x].T
        g = np.random.default_rng([meta["seed"], 2 + 100 * band])
        obs.append(p + g.normal(0, cfg["noise_sd_db"], p.shape))
        spreads.append(d["cfr_freq_std_db"][:, y, x].T)
    np.testing.assert_array_equal(trial["initial_xy"], data[0]["ap_xyz_m"][:, :2])
    fields = {
        "track": path.astype("<i4"),
        "visited": visited,
        "ap": trial["initial_xy"],
        "rssi_dbm": np.column_stack(obs),
        "spread": np.column_stack(spreads),
        "p0": trial["initial_p0"],
    }
    for key, a in fields.items():
        if (
            sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
            != meta["identity"][key]
        ):
            raise ValueError(f"Input mismatch for {meta['room']}{meta['seed']}: {key}")
    keep = ~visited
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    assert keep.sum() == meta["n"]
    return keep


def compare_one(key, data, fields, trial, test, meta, cfg, replay):
    keep = check_identity(data, trial, meta, cfg)
    wall = data[0]["internal_obstacle_mask"]
    truth = wall[keep]
    air = keep & data[0]["free_space_mask"]
    gt = np.column_stack([d["rssi_dbm"][:, air].T for d in data])
    maps = {}
    results = {}
    for name in METHODS:
        external = name in ("rti", "ikv")
        m = meta["external" if external else "models"][name]
        z = (
            fields[name + "_score"]
            if external
            else fields[name + "_sigma"].mean(axis=0)
        )
        assert z.shape == wall.shape and np.isfinite(z).all() and z.min() >= 0
        if name == "ikv":
            assert z.max() <= 1
        # Mann-Whitney interpretation with a half credit for tied scores.
        pos = z[keep][truth]
        neg = np.sort(z[keep][~truth])
        auc = (
            np.searchsorted(neg, pos, side="left")
            + np.searchsorted(neg, pos, side="right")
        ).mean() / (2 * len(neg))
        predwall = (z[keep] > 0.5) if name == "ikv" else (z[keep] >= 4.0)
        f1 = 2 * (predwall & truth).sum() / (predwall.sum() + truth.sum())
        pred = fields[name + ("_pred" if external else "_prediction")]
        rmse = np.sqrt(np.mean((pred[air] - gt) ** 2))
        np.testing.assert_allclose(
            [auc, f1, rmse], [m["auc"], m["f1"], m["rmse_db"]], rtol=0, atol=1e-9
        )
        ate = m["power"]["ate_m"]
        if replay:
            from prowl_tomo.localization import correct

            track = correct(
                test["odom"],
                test["obs"],
                pred,
                cfg,
                np.random.default_rng([int(test["seed"]), 6]),
            )
            err = np.linalg.norm(track - test["truth"], axis=1)
            np.testing.assert_allclose(
                [np.sqrt(np.mean(err**2)), err.max()],
                [ate, m["power"]["max_m"]],
                rtol=0,
                atol=1e-9,
            )
            if not external:
                np.testing.assert_allclose(
                    track, fields[name + "_power"], rtol=0, atol=1e-9
                )
        maps[name] = z
        results[name] = {
            "layout_seed": key,
            "method": name,
            "n_unvisited": int(keep.sum()),
            "n_obstacles": int(truth.sum()),
            "auc": float(auc),
            "f1": float(f1),
            "power_rmse_db": float(rmse),
            "ate_m": ate,
            "display_clipped_cells": int((z > visual.DENSITY_MAX).sum()),
            "track_sha256": meta["identity"]["track"],
            "powers_sha256": meta["identity"]["rssi_dbm"],
        }
    return {
        "key": key,
        "wall": wall,
        "material": np.where(wall, data[0]["material_id_grid"], 0),
        "ap": data[0]["ap_xyz_m"][:, :2],
        "maps": maps,
        "results": results,
    }


def gather(index, verify, read, runfile, replay=True):
    checked = archived_inputs(index, verify)
    checked("src/prowl_tomo/localization.py")
    plan = json.loads(checked("configs/wo06_holdout.yaml").read_bytes())
    cfg = json.loads(checked("configs/experiments_wo03e.yaml").read_bytes())
    materials = json.loads(checked("configs/simulation_scenes.yaml").read_bytes())[
        "material_ids"
    ]
    assert materials == {"air": 0, "wood": 2, "concrete": 1}
    a = read("arena")
    by_room = {}
    for room in "ABCDEF":
        data = scenes(room, runfile, checked)
        group = []
        for seed in plan["seeds"][room]:
            k = room + str(seed)
            with (
                np.load(runfile("arena", k + ".npz")) as fields,
                np.load(checked(runfile("trials", k + "/known2.npz"))) as trial,
                np.load(checked(runfile("trials", k + "/test.npz"))) as f,
            ):
                group.append(
                    compare_one(k, data, fields, trial, dict(f), a[k], cfg, replay)
                )
        by_room[room] = group
    rows = [
        z
        for group in by_room.values()
        for trial in group
        for z in trial["results"].values()
    ]
    assert len(rows) == 126
    if replay:
        with (OUT / "scene_comparison.csv").open(
            "w", encoding="utf-8", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return by_room


def scene_plate(rows, atlas_page=None):
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    # Dimensions in printer's points. Both coordinates use the same metric scale.
    width = 510.0
    left = 18.0
    gap = 4.0
    w = (width - left - 2.0 - 7 * gap) / 8
    heights = [w * r["wall"].shape[0] / r["wall"].shape[1] for r in rows]
    top = 14.5
    row_label = 13.4
    foot = 24.0
    intro = 28 if atlas_page else 0
    height = top + sum(heights) + row_label * len(rows) + foot + intro
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")

    def panel(x, y, dx, dy):
        return fig.add_axes([x / width, y / height, dx / width, dy / height])

    def text(x, y, label, c=NAVY, size=7.35, weight="normal", ha="center", **kwargs):
        return fig.text(
            x / width,
            y / height,
            label,
            fontsize=size,
            ha=ha,
            va="center",
            color=c,
            fontweight=weight,
            **kwargs,
        )

    def rule(x1, y1, x2, y2, c, lw=0.5, **kwargs):
        fig.add_artist(
            Line2D(
                [x1 / width, x2 / width],
                [y1 / height, y2 / height],
                lw=lw,
                c=c,
                transform=fig.transFigure,
                **kwargs,
            )
        )

    if atlas_page:
        text(
            0,
            height - 7,
            "同场景双频衰减重建与重访定位",
            size=10.5,
            weight="bold",
            ha="left",
        )
        text(
            width - 2,
            height - 7,
            f"给定 AP 坐标     2.4 / 5.2 GHz     同轨采样         {atlas_page} / 3",
            size=7.5,
            ha="right",
        )
        text(
            0,
            height - 20,
            "上三行为开发场景，下三行为新增场景。每行共用探索数据及重访轨迹。图下依次为未访格 AUC 和仅用功率更新的 ATE（m）。",
            ha="left",
        )
    levels = ListedColormap(visual.MATERIALS)
    occupation = LinearSegmentedColormap.from_list(
        "ikv", ["#173669", "#85909B", "#F5D362"], N=257
    )
    names = [
        "场景真值",
        "RTI",
        "IkV",
        "Pixel-TV",
        "INR",
        "PnP-B",
        "PnP-S",
        "PnP-SL",
    ]
    assert len(names) == len(METHODS) + 1
    y = height - intro
    for j, label in enumerate(names):
        text(
            left + j * (w + gap) + w / 2,
            y - 6.0,
            label,
            c=visual.METHOD_COLORS.get(label, NAVY),
            size=8.45,
            weight="bold",
        )
    y -= top
    for ix, (row, h) in enumerate(zip(rows, heights, strict=True)):
        y -= h
        if not atlas_page:
            text(
                left / 2 - 1,
                y + h - 3.6,
                "abc"[ix],
                c="#1C3042",
                size=10.1,
                weight="bold",
            )
        text(
            left / 2 - 1.0,
            y + h / 2 - (0 if atlas_page else 4),
            NAMES[row["key"][0]],
            size=7.5,
            weight="bold",
            rotation=90,
        )
        wall = row["wall"]
        W = wall.shape[1] * 0.25
        ext = (0, W, 0, 10)
        for col, key in enumerate([None, *METHODS]):
            x = left + col * (w + gap)
            cx = x + w / 2
            ax = panel(x, y, w, h)
            ax.set(xticks=[], yticks=[], xlim=(0, W), ylim=(0, 10))
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#8B99A8")
                sp.set_linewidth(0.4)
            if col == 0:
                ax.imshow(
                    row["material"],
                    cmap=levels,
                    extent=ext,
                    vmin=0,
                    vmax=2,
                    origin="lower",
                    interpolation="nearest",
                )
                ax.scatter(
                    *row["ap"].T,
                    **visual.SIM_AP,
                    s=18,
                    lw=0.5,
                    zorder=4,
                )
                text(cx - 7, y - 5.55, "AUC", TEAL, 6.7, "bold", ha="right")
                text(cx - 4, y - 5.55, "/", "#788798", 6.7)
                text(cx - 1, y - 5.55, "ATE (m)", ORANGE, 6.7, "bold", ha="left")
            else:
                ikv = key == "ikv"
                ax.imshow(
                    row["maps"][key],
                    origin="lower",
                    cmap=occupation if ikv else visual.ATTENUATION,
                    interpolation="nearest",
                    extent=ext,
                    vmin=0,
                    vmax=1 if ikv else visual.DENSITY_MAX,
                )
                # Dashed outline follows the ground truth. Contours never enter the estimator.
                q = ax.contour(
                    wall.astype(float),
                    [0.5],
                    origin="lower",
                    extent=ext,
                    colors=["#F0F4F9"],
                    linewidths=0.38,
                    linestyles=[(0, (3.9, 3.35))],
                )
                q.set_path_effects(
                    [pe.withStroke(linewidth=0.7, foreground="#152333", alpha=0.58)]
                )
                stat = row["results"][key]
                text(cx - 3.2, y - 5.55, f"{stat['auc']:.3f}", TEAL, 7.65, ha="right")
                text(cx, y - 5.55, "/", "#8C97A2", 7.3)
                text(
                    cx + 3.2, y - 5.55, f"{stat['ate_m']:.3f}", ORANGE, 7.65, ha="left"
                )
        y -= row_label
    assert abs(y - foot) < 1e-6
    yc = 12.0
    for x, c, label in [
        (left, visual.MATERIALS[1], "混凝土"),
        (left + 38, visual.MATERIALS[2], "木隔断"),
    ]:
        fig.add_artist(
            Rectangle(
                (x / width, (yc - 2.45) / height),
                7 / width,
                4.9 / height,
                facecolor=c,
                transform=fig.transFigure,
            )
        )
        text(x + 10, yc, label, ha="left")
    x = left + 77
    rule(
        x,
        yc,
        x,
        yc,
        NAVY,
        **visual.legend_marker(visual.SIM_AP),
        markersize=5.0,
        markeredgewidth=0.4,
    )
    text(x + 5, yc, "AP", ha="left")
    rule(x + 22, yc, x + 33, yc, NAVY, 0.8, ls=(0, (2, 1.5)))
    text(x + 36, yc, "墙体真值", ha="left")

    def bar(x, span, palette, label, tick):
        text(x - 6, yc + 3, label, size=7.25, ha="right")
        a = panel(x, yc + 0.7, span, 5.0)
        a.imshow(
            np.linspace(0, 1, 513)[None, :],
            extent=(0, 1, 0, 1),
            cmap=palette,
            aspect="auto",
            interpolation="bilinear",
        )
        a.set_axis_off()
        for i, s in enumerate(tick):
            xx = x + span * i / (len(tick) - 1)
            rule(xx, yc + 0.5, xx, yc - 0.8, "#708399", 0.5)
            text(xx, yc - 5.25, s, size=7.2)

    bar(241, 104, visual.ATTENUATION, "等效衰减 (dB/m)", visual.DENSITY_LABELS)
    bar(424, 78, occupation, "IkV 占用评分", ["0", "0.5 未判定", "1"])
    return fig


def export_comparison(groups, replay):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    # Exploratory comparison for the nine trials in Table 2, before rounding.
    agreement = []
    for room in "DEF":
        for row in groups[room]:
            results = row["results"]
            auc = max(s["auc"] for s in results.values())
            ate = min(s["ate_m"] for s in results.values())
            best_auc = [k for k, v in results.items() if v["auc"] == auc]
            best_ate = [k for k, v in results.items() if v["ate_m"] == ate]
            assert len(best_auc) == len(best_ate) == 1
            if best_auc == best_ate:
                agreement.append(row["key"])
    assert agreement == ["E127", "F131", "F137"]
    sample = [groups[k][0] for k in "DEF"]
    fig = scene_plate(sample)
    fig.savefig(
        OUT / "figures/reconstruction.pdf", dpi=600, metadata={"CreationDate": None}
    )
    plt.close(fig)
    report = {
        "paper_rows": [s["key"] for s in sample],
        "holdout_max_auc_min_ate_same_method": agreement,
        "method_order": list(METHODS),
        "shared_inputs": sum(len(v) for v in groups.values()),
        "metrics_verified": sum(len(v) for v in groups.values()) * len(METHODS),
        "pf_replay": replay,
        "attenuation_ceiling_db_m": visual.DENSITY_MAX,
        "paper_metrics": [s["results"] for s in sample],
    }
    if replay:
        with PdfPages(
            OUT / "scene_comparison.pdf",
            metadata={"Title": "同场景双频衰减重建与重访定位", "CreationDate": None},
        ) as doc:
            for j in range(3):
                fig = scene_plate([groups[k][j] for k in "ABCDEF"], atlas_page=j + 1)
                doc.savefig(fig, dpi=600, bbox_inches="tight", pad_inches=0.20)
                plt.close(fig)
    return report

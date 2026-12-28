"""WO-06 D101, j=0. Figure 2 uses its map but different test inputs."""

import csv
import json
from pathlib import Path

import course_plot_styles as style
import course_step41
import numpy as np
from course_plot_styles import GRID, NAVY, TEAL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/paper_course"
FILE = "d101_revisit.pdf"
TRACE = "d101_revisit.csv"
FILTER = "d101_filter.csv"
DIAGNOSTIC = "step41.png"
KEY, AP = "D101", 2  # AP 3 for the spatial field and equal-distance pair only.
LINKS = (0, 1, 2)  # First three test columns are the 2.4 GHz links.
Y_COLOR = "#AE4D20"
AP_COLORS = ("#A24767", TEAL, NAVY)  # 2.4 GHz AP 1, 2, 3
PRED_DASH = (0, (3.6, 1.9))
PAIR = [22, 30]  # illustrative, selected after simulation at a wall edge
MUTED = "#435A71"
W, H = 516, 265


def read_example(index, verify, runfile, read, trials, routes):
    """Check the registered scene, marker geometry and every point before plotting."""
    rec = index["runs"]["bank"]
    inputs = json.loads(
        verify(ROOT / rec["directory"] / "input.json", rec["input"]).read_bytes()
    )
    config = "configs/wo06_holdout.yaml"
    plan = json.loads(verify(ROOT / config, inputs["inputs"][config]).read_bytes())
    spec = plan["scenes"]["D"]
    ph = read("bank")["D0"]["physics"]
    assert plan["seeds"]["D"][0] == trials[KEY]["seed"] == 101
    assert spec["size_m"] == [12, 10, 3] and not spec["blocks"]
    assert ph["frequency_hz"] == 2.4e9 and ph["step_m"] == 0.25
    assert ph["rx_z_m"] == 1.2 and ph["ap_z_m"] == 1.9
    assert ph["subcarriers"] == 64 and ph["tx_power_dbm"] == 15
    with (
        np.load(runfile("bank", "D0.npz")) as room,
        np.load(runfile("trials", KEY + "/act.npz")) as active,
        np.load(runfile("trials", KEY + "/baseline.npz")) as base,
        np.load(runfile("trials", KEY + "/test.npz")) as test,
        np.load(runfile("routes", KEY + ".npz")) as more,
    ):
        aps, est = room["ap_xyz_m"], active["ap_hat"]
        np.testing.assert_array_equal(aps[:, :2], spec["ap_xy_m"])
        assert (aps[:, 2] == ph["ap_z_m"]).all()
        # Reconstruct the field from complex gains, before adding receiver noise.
        cfr = room["cfr_complex"].astype(np.complex128)
        fields = room["rssi_dbm"].astype(float)
        assert cfr.shape == (len(LINKS), 40, 48, 64)
        field = ph["tx_power_dbm"] + 10 * np.log10(np.mean(abs(cfr) ** 2, axis=-1))
        np.testing.assert_allclose(field, fields, atol=1e-5, rtol=0, equal_nan=True)
        rss = fields[AP]
        assert -75 < np.nanmin(rss) < np.nanmax(rss) < -20
        path, sigma = active["path"], active["sigma"]
        assert sigma.shape == rss.shape == (40, 48)
        assert path.shape == (481, 2) and active["prediction"].shape == (40, 48, 3)
        np.testing.assert_array_equal(path[::2], active["samples"])
        assert (sigma >= 0).all() and not sigma[tuple(path.T)].any()
        assert trials[KEY]["runs"]["act"]["bands"] == 1
        cells, truth = test["test"], test["truth"]
        assert cells.shape == (97, 2) and len(np.unique(cells, axis=0)) == 97
        for route in [path, cells]:
            assert room["free_space_mask"][tuple(route.T)].all()
            assert (np.linalg.norm(np.diff(route, axis=0), axis=1) == 1).all()
        explore = (path[:, ::-1] + 0.5) * ph["step_m"]
        np.testing.assert_array_equal((cells[:, ::-1] + 0.5) * ph["step_m"], truth)
        y, x = cells.T
        rays = fields[:, y, x].T
        predictions = active["prediction"][y, x].astype(float)
        observed = test["obs"][:, LINKS]
        for series in (rays, predictions, observed):
            assert series.shape == (97, 3) and np.isfinite(series).all()
        ray, predicted, obs = (v[:, AP] for v in (rays, predictions, observed))
        tracks = {"off": base["off"], "act_power": active["power"]}
        for name, values in {"truth": truth, "obs": test["obs"], **tracks}.items():
            np.testing.assert_array_equal(values, more["j0_" + name])
        assert test["seed"] == routes[KEY]["rows"][0]["seed"] == 4101
    err = {k: np.linalg.norm(track - truth, axis=1) for k, track in tracks.items()}
    ate = {k: float(np.sqrt(np.mean(v**2))) for k, v in err.items()}
    for k, v in ate.items():
        assert abs(v - routes[KEY]["rows"][0]["scores"][k]["ate_m"]) < 1e-10
    # P and Q are outside this exploration path. This is not the common
    # unvisited mask used to score several different exploration strategies.
    visited = set(map(tuple, path))
    assert not visited.intersection(map(tuple, cells[PAIR]))
    xy = truth[PAIR]
    distances = np.linalg.norm(
        np.column_stack((xy, [ph["rx_z_m"]] * 2)) - aps[AP], axis=1
    )
    assert distances[0] == distances[1] and np.linalg.norm(xy[0] - xy[1]) == 1
    # D has two vertical walls and one horizontal concrete wall in the right aisle.
    # Ray tracing uses the wall centre planes, with thickness as a material parameter.
    for _, _, x0, _, x1, _ in spec["walls"][:2]:
        assert x0 == x1 < min(aps[AP, 0], xy[:, 0].min())
    material, _, x0, y0, x1, y1 = spec["walls"][2]
    ax, ay = aps[AP, :2]
    assert material == "concrete" and ay < y0 == y1 < min(xy[:, 1])
    crossings = ax + (xy[:, 0] - ax) * (y0 - ay) / (xy[:, 1] - ay)
    assert x0 < crossings[0] < x1 < crossings[1]
    data = {
        "spec": spec,
        "aps": aps,
        "est": est,
        "rss": rss,
        "explore": explore,
        "sigma": sigma,
        "truth": truth,
        "predictions": predictions,
        "errors": err,
    }
    facts = {
        "layout_seed": KEY,
        "route_id": 0,
        "route_seed": 4101,
        "ap": AP + 1,
        "steps": PAIR,
        "range_m": distances.tolist(),
        "xy_m": xy.tolist(),
        "wall_plane_x_m": crossings.tolist(),
        "ray_dbm": ray[PAIR].tolist(),
        "prediction_dbm": predicted[PAIR].tolist(),
        "observation_dbm": obs[PAIR].tolist(),
        "ate_m": ate,
        "error_m": {k: v[PAIR].tolist() for k, v in err.items()},
        "observation_delta_db": float(np.diff(obs[PAIR])[0]),
        "ray_delta_db": float(np.diff(ray[PAIR])[0]),
        "prediction_delta_db": float(np.diff(predicted[PAIR])[0]),
        "shared_exploration_cells": len(visited.intersection(map(tuple, cells))),
        "shared_power_cells": len(
            set(map(tuple, path[::2])).intersection(map(tuple, cells))
        ),
        "sigma_above_scale": int((sigma > style.DENSITY_MAX).sum()),
        "cfr_cells": int(np.isfinite(rss).sum()),
        "route_points": len(cells),
    }
    replay = json.loads(runfile("course_replay", "trace.json").read_bytes())
    assert [r["step"] for r in replay] == list(range(1, 97))
    np.testing.assert_allclose(
        [r["error_m"] for r in replay], err["act_power"][1:], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        [[r["true_x_m"], r["true_y_m"]] for r in replay], truth[1:], atol=1e-10, rtol=0
    )
    j = int(np.diff(err["act_power"]).argmin()) + 1
    assert j == 41 and replay[j - 1]["resample_after"]
    data["drop"] = j
    data["replay"] = replay
    facts["drop"] = {"previous": replay[j - 2], "current": replay[j - 1]}
    # Check the actual noisy measurements entering all 96 PF updates. Step 0
    # initializes the track and is not one of the updates in trace.json.
    inputs = np.array([[r[f"obs_ap{k + 1}_dbm"] for k in LINKS] for r in replay])
    np.testing.assert_array_equal(inputs, observed[1:])
    data["pf_inputs"] = inputs
    data["updates"] = np.array([r["step"] for r in replay])
    marks = dict(zip([*PAIR, j], "PQY", strict=True))
    np.testing.assert_array_equal(
        [r["distance_m"] for r in replay], np.arange(1, 97) * ph["step_m"]
    )
    facts["links_2p4_ghz"] = {
        "ap_order": [k + 1 for k in LINKS],
        "n_positions": len(truth),
        "verified_updates": len(replay),
        "plotted_steps_inclusive": [replay[0]["step"], replay[-1]["step"]],
        "power_series": ["pf_input_dbm", "map_at_truth_dbm"],
        "rmse_map_vs_input_db": np.sqrt(
            np.mean((inputs - predictions[1:]) ** 2, axis=0)
        ).tolist(),
        "drone_anchor_xy_m": truth[0].tolist(),
        "markers": {name: i for i, name in marks.items()},
        "y_xy_m": truth[j].tolist(),
        "y_ray_dbm": rays[j].tolist(),
        "y_observation_dbm": observed[j].tolist(),
        "y_map_at_truth_dbm": predictions[j].tolist(),
    }
    from course_guard_report import FINAL

    with np.load(FINAL / (KEY + ".npz")) as tracks:
        np.testing.assert_array_equal(tracks["preset_0_biased_truth"], data["truth"])
        guard_err = np.linalg.norm(
            tracks["preset_0_biased_guard"] - data["truth"], axis=1
        )
        data["errors"]["guard"] = guard_err
        facts["guard_ate_m"] = float(np.sqrt(np.mean(guard_err**2)))
        facts["drop"]["guard_errors_m"] = guard_err[
            data["drop"] - 1 : data["drop"] + 1
        ].tolist()
    with (OUT / TRACE).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "arc_m",
                "marker",
                "truth_x_m",
                "truth_y_m",
                "on_exploration_path",
                "ap3_ray_dbm",
                "ap3_observation_dbm",
                "ap3_map_at_truth_dbm",
                "off_error_m",
                "act_power_error_m",
                *(
                    f"ap{k}_{label}_dbm"
                    for k in (1, 2)
                    for label in ("ray", "observation", "map_at_truth")
                ),
                "guard_error_m",
            ]
        )
        for i, pos in enumerate(truth):
            marker = marks.get(i, "")
            w.writerow(
                [
                    i,
                    i * 0.25,
                    marker,
                    *pos,
                    int(tuple(cells[i]) in visited),
                    ray[i],
                    obs[i],
                    predicted[i],
                    err["off"][i],
                    err["act_power"][i],
                    *(
                        series[i, k]
                        for k in (0, 1)
                        for series in (rays, observed, predictions)
                    ),
                    guard_err[i],
                ]
            )
    with (OUT / FILTER).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(replay[0]))
        writer.writeheader()
        writer.writerows(replay)
    return data, facts


def axes(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def text(fig, x, y, title, **kwargs):
    fig.text(x / W, y / H, title, va="center", **kwargs)


def heading(fig, x, y, letter, name):
    text(fig, x, y, letter, fontsize=10.6, weight="bold", color=NAVY)
    text(fig, x + 14, y, name, fontsize=8.9, color=NAVY)


def scale(fig, x, y, width, cmap, limits, ticks, labels):
    v = axes(fig, x, y, width, 4.4)
    v.imshow(
        np.linspace(0, 1, 256)[None],
        aspect="auto",
        cmap=cmap,
        extent=(*limits, 0, 1),
        interpolation="nearest",
    )
    v.set(yticks=[], xticks=ticks, xticklabels=labels)
    v.tick_params(labelsize=7.6, length=1.6, pad=1.0)
    for spine in v.spines.values():
        spine.set_linewidth(0.3)
        spine.set_visible(True)


def drone(ax, anchor):
    """Passive receiver icon, connected to the known revisit start by a leader."""
    from matplotlib.patches import Ellipse

    x, y = anchor
    for dx in (-6.7, 6.7):
        for dy in (-3.3, 3.3):
            for lw, color in [(2.8, "white"), (1.0, NAVY)]:
                ax.plot([x, x + dx], [y, y + dy], lw=lw, c=color, zorder=12)
                ax.add_patch(
                    Ellipse(
                        (x + dx, y + dy),
                        8.7,
                        4.2,
                        ec=color,
                        fc="none",
                        lw=lw * 0.6,
                        zorder=13,
                    )
                )
            ax.plot(
                [x + dx - 3, x + dx + 3],
                [y + dy - 0.35, y + dy + 0.35],
                lw=0.8,
                c=NAVY,
                zorder=14,
            )
    ax.fill(
        x + np.array([-3.5, 0, 3.5, 3.5, 0, -3.5]),
        y + np.array([0.85, 2.1, 0.85, -1.3, -2.5, -1.3]),
        color=NAVY,
        ec="white",
        lw=0.7,
        zorder=15,
    )
    for lw, color in [(1.85, "white"), (0.77, NAVY)]:
        ax.plot([x, x], [y + 1, y + 7.5], lw=lw, c=color, zorder=16)


def walls(spec):
    for material, t, x0, y0, x1, y1 in spec["walls"]:
        h = t / 2
        if x0 == x1:
            yield material, x0 - h, y0, x0 + h, y1
        else:
            yield material, x0, y0 - h, x1, y0 + h


def isometric(fig, data):
    from matplotlib import patheffects as pe
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    def iso(x, y, z=1.2):
        # Orthographic projection in points, power drawn on z = 1.2 m.
        c, el = np.sqrt(0.75), 0.52
        return np.array(
            [
                92 + 16.5 * (x * c - y * 0.5),
                15 + 16.5 * (el * (x * 0.5 + y * c) + (z - 1.2) * np.sqrt(1 - el**2)),
            ]
        )

    heading(fig, 2, 257, "a", "AP 3 接收功率 (dBm)")
    field = LinearSegmentedColormap.from_list(
        "power",
        ["#FAF7EE", "#E4EBDB", "#AFD5C9", "#65ADA9", "#368194", "#285377", "#192D4D"],
    )
    scale(
        fig,
        120,
        256,
        83,
        field,
        (-75, -20),
        [-75, -60, -40, -20],
        ["−75", "−60", "−40", "−20"],
    )
    ax = axes(fig, 0, 145, 208, 104)
    ax.set(xlim=(0, 271), ylim=(-1, 179), aspect="equal")
    ax.set_axis_off()

    boundary = np.array([[0, 0], [12, 0], [12, 10], [0, 10]])
    for i in (1, 2):
        p, q = boundary[i : i + 2]
        ax.fill(
            *np.array([iso(*p), iso(*q), iso(*q, 3), iso(*p, 3)]).T,
            fc="#F1F5F8" if i == 2 else "#E9EFF4",
            ec="#A4B3C1",
            lw=0.4,
        )
        for z in (1.8, 2.4):
            ax.plot(
                *np.array([iso(*p, z), iso(*q, z)]).T, c="#D6E0E7", lw=0.34, zorder=1
            )
    ax.fill(*iso(*boundary.T), fc="#F6F7F7")
    for i, j in [(3, 0), (0, 1)]:
        p, q = boundary[[i, j]]
        ax.fill(
            *np.array([iso(*p), iso(*q), iso(*q, 1.05), iso(*p, 1.05)]).T,
            fc="#CED9E2",
            ec="#8B9FAD",
            lw=0.4,
        )
    # Keep native 25 cm cells and blank out all unavailable grid points.
    row, col = np.where(np.isfinite(data["rss"]))
    cells = [
        iso((col + dx) / 4, (row + dy) / 4).T
        for dx, dy in [(0, 0), (1, 0), (1, 1), (0, 1)]
    ]
    colors = field((data["rss"][row, col] + 75) / 55)
    ax.add_collection(
        PolyCollection(
            np.stack(cells, axis=1),
            facecolors=colors,
            edgecolors=colors,
            linewidths=0.10,
            zorder=2,
        )
    )
    ax.plot(*iso(*boundary[[0, 1, 2, 3, 0]].T), color="#738A9C", lw=0.44, zorder=3)
    # Only the sampled exploration locations are dotted. The single solid
    # track in both maps comes from exactly the same 97 ground-truth positions.
    samples = iso(*data["explore"][::2].T)
    ax.scatter(
        *samples, s=1.85, fc="white", ec="#58758D", lw=0.36, alpha=0.86, zorder=4
    )
    for m, x0, y0, x1, y1 in list(walls(data["spec"]))[::-1]:
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        tint, edge = ("#E0AD77", "#96633B") if m == "wood" else ("#ABBECB", "#496175")
        for i, j in [(0, 1), (3, 0)]:
            ax.fill(
                *np.array([iso(*p[i]), iso(*p[j]), iso(*p[j], 3), iso(*p[i], 3)]).T,
                fc=tint,
                ec=edge,
                alpha=0.79,
                lw=0.48,
                zorder=6,
            )
        ax.fill(
            *iso(*p.T, 3),
            fc="#FAE7CB" if m == "wood" else "#F0F5F9",
            ec=edge,
            lw=0.55,
            zorder=7,
        )
    for i, ap in enumerate(data["aps"]):
        center, foot = iso(*ap), iso(*ap[:2])
        ax.plot(
            *np.array([center, foot]).T,
            ls=(0, (2, 1.7)),
            color=NAVY,
            lw=0.6,
            zorder=8,
            path_effects=[pe.withStroke(linewidth=1.4, foreground="white")],
        )
        ax.scatter(*foot, s=4, fc=NAVY, ec="white", lw=0.45, zorder=9)
        ax.scatter(*center, s=19, **style.SIM_AP, lw=0.55, zorder=10)
        ax.annotate(
            f"AP {i + 1}",
            center,
            xytext=[(37, 20), (64, 157), (245, 35)][i],
            textcoords="data",
            ha="center",
            va="center",
            color=AP_COLORS[i],
            weight="bold",
            fontsize=8.35,
            zorder=11,
            path_effects=[pe.withStroke(linewidth=1.65, foreground="white")],
            arrowprops={
                "arrowstyle": "-",
                "color": AP_COLORS[i],
                "lw": 0.55,
                "path_effects": [pe.withStroke(linewidth=1.35, foreground="white")],
            },
        )
    # Offset the symbol in page coordinates, without displacing the known start.
    start = iso(*data["truth"][0])
    symbol = start + np.array([26.0, 36.0])
    ax.plot(
        *np.array([start, start + [0, 15], symbol - [0, 5]]).T,
        color=NAVY,
        lw=0.54,
        zorder=11,
        path_effects=[pe.withStroke(linewidth=1.45, foreground="white")],
    )
    drone(ax, symbol)
    draw_revisit(ax, data, iso)
    for t in (0, 3, 6, 9, 12):
        x, y = iso(t, 0, 1.05)
        ax.plot([x, x + 1], [y, y - 2], c=MUTED, lw=0.48)
        ax.text(
            x + 2, y - 7.5, str(t), ha="center", va="center", fontsize=7.2, color=MUTED
        )
    for t in (2, 4, 6, 8, 10):
        x, y = iso(0, t, 1.05)
        ax.plot([x, x - 1.8], [y, y - 1.5], c=MUTED, lw=0.48)
        ax.text(
            x - 7.5,
            y - 7.1,
            str(t),
            ha="center",
            va="center",
            fontsize=7.45,
            color=MUTED,
        )
    ax.text(171, 12, "$x$ (m)", fontsize=8.15, ha="center")
    ax.text(16, 36, "$y$ (m)", fontsize=8.15, ha="center")


def draw_revisit(ax, data, project=None):
    """Render the same revisit, keeping exploration samples out of the polyline."""
    from matplotlib import patheffects as pe

    truth = data["truth"]
    assert truth.shape == (97, 2)
    assert np.linalg.norm(np.diff(truth, axis=0), axis=1).sum() == 24.0
    pos = truth if project is None else project(*truth.T).T
    (line,) = ax.plot(
        *pos.T,
        lw=1.01,
        **style.line_style("truth"),
        zorder=8,
        path_effects=[pe.withStroke(linewidth=2.05, foreground="white")],
    )
    actual = line.get_xydata()
    if project is not None:
        origin = project(0, 0)
        basis = np.column_stack([project(1, 0) - origin, project(0, 1) - origin])
        actual = np.linalg.solve(basis, (actual - origin).T).T
    np.testing.assert_allclose(actual, truth, atol=1e-10, rtol=0)
    for idx, marker in ((0, "o"), (-1, "s")):
        ax.plot(
            *pos[idx],
            ls="none",
            marker=marker,
            mfc="white" if idx == 0 else NAVY,
            ms=3.55,
            mec=NAVY if idx == 0 else "white",
            mew=0.78,
            zorder=16,
            path_effects=[pe.withStroke(linewidth=1.45, foreground="white")],
        )
    offsets = (
        ((-9, 7), (8, 7), (13, -3)) if project is None else ((-10, 1), (8, 10), (13, 5))
    )
    for i, name, offset in zip([*PAIR, data["drop"]], "PQY", offsets, strict=True):
        ypoint = name == "Y"
        color = Y_COLOR if ypoint else NAVY
        ax.scatter(
            *pos[i],
            s=19 if ypoint else 13,
            marker="D" if ypoint else "o",
            fc=color,
            ec="white",
            lw=0.6,
            zorder=17,
        )
        ax.annotate(
            name,
            pos[i],
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            color=color,
            weight="bold",
            fontsize=8.1,
            zorder=18,
            annotation_clip=False,
            path_effects=[pe.withStroke(linewidth=1.95, foreground="white")],
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.6,
                "color": color,
                "shrinkA": 0.3,
                "path_effects": [pe.withStroke(linewidth=1.35, foreground="white")],
            },
        )


def plan_view(fig, data):
    from matplotlib import patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    heading(fig, 2, 133, "b", "反演衰减密度 (dB/m)")
    cmap = style.ATTENUATION
    scale(
        fig,
        120,
        132,
        83,
        cmap,
        (0, style.DENSITY_MAX),
        style.DENSITY_TICKS,
        style.DENSITY_LABELS,
    )
    ax = axes(fig, 60, 36, 96, 80)
    ax.imshow(
        data["sigma"],
        extent=[0, 12, 0, 10],
        vmin=0,
        vmax=style.DENSITY_MAX,
        cmap=cmap,
        origin="lower",
        interpolation="nearest",
        aspect="equal",
    )
    ax.set(xlim=(0, 12), ylim=(0, 10), xticks=range(0, 13, 2), yticks=range(0, 11, 2))
    ax.tick_params(labelsize=7.7)
    ax.spines[["top", "right"]].set_visible(True)
    ax.set_xlabel("$x$ (m)", fontsize=8.1, labelpad=0.4)
    ax.set_ylabel("$y$ (m)", fontsize=8.1, labelpad=1.2)
    for _, x, y, u, v in walls(data["spec"]):
        ax.add_patch(
            Rectangle(
                (x, y),
                u - x,
                v - y,
                ec="white",
                fc="none",
                lw=0.59,
                ls=style.WALL_DASH,
                zorder=2,
                path_effects=[pe.withStroke(linewidth=1.05, foreground=NAVY)],
            )
        )
    aps, est = data["aps"][:, :2], data["est"]
    truth = data["truth"]
    for point in truth[PAIR]:
        ax.plot(
            *np.array([point, aps[AP]]).T,
            lw=0.62,
            ls=(0, (2, 1.9)),
            c="#C5CDDA",
            zorder=4,
            path_effects=[pe.withStroke(linewidth=1.12, foreground=NAVY)],
        )
        v = aps[AP] - point
        n = v[::-1] * np.array([1, -1]) * 0.04
        ax.plot(
            *np.array([point + v * 0.62 - n, point + v * 0.62 + n]).T,
            lw=0.7,
            c=MUTED,
            zorder=5,
        )
    ax.scatter(*aps.T, s=31, **style.SIM_AP, lw=0.65, zorder=6)
    ax.scatter(*est.T, s=36, **style.SOURCE_ESTIMATE, lw=0.32, zorder=7)
    draw_revisit(ax, data)
    labels = [
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            mfc="white",
            mec="#58758D",
            mew=0.7,
            ms=3.7,
            label="探索采样点",
        ),
        Line2D(
            [],
            [],
            ls="none",
            ms=5.0,
            label="AP 真值",
            **style.legend_marker(style.SIM_AP),
        ),
        Line2D(
            [],
            [],
            ls="none",
            ms=6,
            mew=0.5,
            label="AP 估计",
            **style.legend_marker(style.SOURCE_ESTIMATE),
        ),
        Line2D(
            [], [], c=NAVY, ls=style.POSITION["truth"].ls, lw=0.95, label="重访真值"
        ),
        Line2D([], [], c=NAVY, ls=style.WALL_DASH, lw=0.8, label="墙体轮廓"),
    ]
    labels += [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=3.8,
            mec=NAVY,
            mfc="white",
            mew=0.8,
            label="重访起点",
        ),
        Line2D(
            [], [], ls="none", marker="s", ms=3.7, mec=NAVY, mfc=NAVY, label="重访终点"
        ),
    ]
    fig.legend(
        handles=labels,
        loc="center",
        bbox_to_anchor=(0.5, 7 / H),
        ncol=len(labels),
        handlelength=1.55,
        columnspacing=2.42,
        labelspacing=0.54,
        handletextpad=0.45,
        fontsize=8.3,
        borderaxespad=0,
        frameon=False,
    )


def profiles(fig, data):
    """One distance axis for all three APs and the error at the same sample."""
    from matplotlib import patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter

    heading(fig, 217, 257, "c", "重访链路功率 (dBm)")
    heading(fig, 217, 133, "d", "位置误差 (m)")
    distance = np.arange(len(data["truth"])) * 0.25
    j = data["drop"]
    x0, width = 238, 251
    powers = axes(fig, x0, 145, width, 98)
    errors = axes(fig, x0, 36, width, 80)
    errors.sharex(powers)
    for ax in (powers, errors):
        ax.grid(axis="y", color=GRID, lw=0.46)
        ax.set_axisbelow(True)
        ax.set(xlim=(0, 24), xticks=range(0, 25, 4))
        ax.tick_params(labelsize=7.8)
        for i in PAIR:
            ax.axvline(distance[i], color="#93A7B9", lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.axvline(distance[j], color=Y_COLOR, lw=0.72, ls=(0, (3, 1.55)), zorder=1)

    # At zero distance the PF sets the known position without any RF update.
    # Plot the archived observations on the same steps as their posterior errors.
    steps = data["updates"]
    np.testing.assert_array_equal(steps, np.arange(1, len(distance)))
    arc = distance[steps]
    inputs = data["pf_inputs"]
    diamond = {
        "marker": "D",
        "ms": 4.3,
        "ls": "none",
        "mec": "white",
        "mew": 0.6,
        "mfc": Y_COLOR,
        "color": Y_COLOR,
    }
    bounds = (-75, -15)
    powers.set(ylim=bounds, yticks=range(-70, -19, 10))
    powers.tick_params(axis="x", length=0, labelbottom=False)
    line1 = Line2D([], [], color=MUTED, lw=0.9, label="含噪观测")
    line2 = Line2D([], [], color=MUTED, lw=0.9, ls=PRED_DASH, label="真值处预测")
    for k, color in enumerate(AP_COLORS):
        measured, pred = inputs[:, k], data["predictions"][steps, k]
        vals = np.r_[measured, pred]
        assert bounds[0] < vals.min() < vals.max() < bounds[1]
        powers.plot(arc, measured, c=color, lw=0.86, zorder=4)
        powers.plot(arc, pred, c=color, lw=0.81, ls=PRED_DASH, zorder=3, alpha=0.85)
        powers.plot(distance[j], measured[j - 1], **diamond, zorder=7)
        powers.annotate(
            f"AP {k + 1}",
            (distance[-1], (measured[-1] + pred[-1]) / 2),
            xytext=(4.4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=color,
            weight="bold",
            fontsize=8.2,
        )
    # Direct labels identify the equidistant pair specifically on AP 3.
    for i, tag, shift in zip(PAIR, "PQ", [(-17, -18), (0, 16)], strict=True):
        val = inputs[i - 1, AP]
        ax = powers
        ax.scatter(distance[i], val, s=13, fc=NAVY, ec="white", lw=0.55, zorder=5)
        ax.annotate(
            f"{tag}  {val:.2f}".replace("-", "−"),
            (distance[i], val),
            xytext=shift,
            textcoords="offset points",
            ha="center",
            va="center",
            weight="bold",
            fontsize=7.55,
            color=NAVY,
            zorder=6,
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.52,
                "color": NAVY,
                "shrinkA": 0.5,
                "shrinkB": 2.2,
                "path_effects": [pe.withStroke(linewidth=1.30, foreground="white")],
            },
            bbox={"fc": "white", "ec": "none", "pad": 0.25},
        )
    obs = inputs[j - 1, 1]
    powers.annotate(
        f"Y   {obs:.2f}".replace("-", "−"),
        (distance[j], obs),
        xytext=(27, 7),
        textcoords="offset points",
        ha="center",
        va="center",
        color=Y_COLOR,
        weight="bold",
        fontsize=7.7,
        zorder=8,
        arrowprops={
            "arrowstyle": "-",
            "lw": 0.6,
            "color": Y_COLOR,
            "shrinkA": 0.4,
            "shrinkB": 3,
        },
        bbox={"fc": "white", "ec": "none", "pad": 0.3},
    )
    errors.set(ylim=(0, 2.5), yticks=np.arange(0, 2.6, 0.5))
    errors.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    errors.set_xlabel("重访路程 (m)", fontsize=8.1, labelpad=1)
    for k, role in (("off", "off"), ("act_power", "old"), ("guard", "guard")):
        errors.plot(
            distance,
            data["errors"][k],
            lw=1.1 if role == "guard" else 1.0,
            **style.line_style(role),
        )
    for i, tag in zip([*PAIR, j], "PQY", strict=True):
        errors.text(
            distance[i],
            2.24,
            tag,
            ha="center",
            va="center",
            weight="bold",
            fontsize=8.1,
            color=Y_COLOR if i == j else NAVY,
            bbox={"fc": "white", "ec": "none", "pad": 0.15},
        )
        if i != j:
            errors.scatter(
                distance[i],
                data["errors"]["act_power"][i],
                s=13,
                fc=style.POSITION["old"].color,
                ec="white",
                lw=0.55,
                zorder=5,
            )
    here = distance[j], data["errors"]["act_power"][j]
    errors.plot(*here, **diamond, zorder=8)
    errors.annotate(
        f"第 {j} 步   {here[1]:.3f} m",
        here,
        xytext=(15.7, 0.77),
        ha="center",
        va="center",
        weight="bold",
        fontsize=7.85,
        color=Y_COLOR,
        arrowprops={
            "arrowstyle": "-",
            "lw": 0.62,
            "color": Y_COLOR,
            "shrinkA": 0.2,
            "shrinkB": 3,
        },
        bbox={"fc": "white", "ec": "none", "pad": 0.2},
    )
    for y, lines in [
        (257, [line1, line2, Line2D([], [], **diamond, label="Y 点")]),
        (133, errors.get_legend_handles_labels()[0]),
    ]:
        fig.legend(
            handles=lines,
            loc="center right",
            bbox_to_anchor=(512 / W, y / H),
            ncol=3,
            fontsize=8.2,
            frameon=False,
            handlelength=1.65,
            handletextpad=0.5,
            columnspacing=1.32,
            borderaxespad=0,
        )


def export(index, verify, runfile, read, trials, routes):
    import matplotlib.pyplot as plt

    data, facts = read_example(index, verify, runfile, read, trials, routes)
    course_step41.render(
        data["replay"], facts["drop"]["guard_errors_m"], OUT / DIAGNOSTIC
    )
    fig = plt.figure(figsize=(W / 72, H / 72))
    isometric(fig, data)
    plan_view(fig, data)
    profiles(fig, data)
    fig.savefig(
        OUT / "figures" / FILE,
        dpi=600,
        metadata={"Title": "错位隔墙单频探索与重访定位", "CreationDate": None},
    )
    plt.close(fig)
    return facts


def check_labels(page, facts):
    panel = "".join(page.split()).replace("−", "-")
    for label in (
        "第41步",
        "AP3接收功率",
        "反演衰减密度",
        "重访链路功率",
        "Y点",
        *(f"AP{i}" for i in (1, 2, 3)),
        "位置误差",
        "探索采样点",
        *(
            style.POSITION[key].label.replace(" ", "")
            for key in ("off", "old", "guard")
        ),
        "含噪观测",
        "真值处预测",
        "错位隔墙",
    ):
        assert label in panel, label
    assert panel.count("重访路程(m)") == 1
    assert panel.count("重访真值") >= 2
    for tag in ("重访起点", "重访终点"):
        assert tag in panel, tag
    rmses = facts["links_2p4_ghz"]["rmse_map_vs_input_db"]
    assert "、".join(f"{v:.2f}" for v in rmses) + "dB" in panel
    y = facts["drop"]["current"]
    assert f"Y{y['obs_ap2_dbm']:.2f}" in panel
    assert f"第{y['step']}步{y['error_m']:.3f}m" in panel
    for tag, v in zip("PQ", facts["observation_dbm"]):
        assert f"{tag}{v:.2f}" in panel
    for value in (
        f"{facts['range_m'][0]:.2f}m",
        f"{facts['ray_delta_db']:.1f}dB",
        f"{facts['observation_delta_db']:.2f}dB",
        f"{abs(facts['prediction_delta_db']):.1f}dB",
    ):
        assert value in panel, value

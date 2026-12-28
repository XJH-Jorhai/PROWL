"""Recompute the scores for Figs. 4 and 5 from per-run fields. No legacy plot inputs."""

import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from course_experiment_panels import NAMES
from course_plot_styles import GRID, METHOD_COLORS, SCENE_COLORS
from scipy.ndimage import distance_transform_edt

from prowl_tomo.metrics import binary_auc, position_rmse

OUT = Path(__file__).resolve().parents[1] / "outputs/paper_course"
FILES = ("paired_maps.pdf", "ap_bandwidth.pdf")
TABLES = ("map_checkpoints.csv", "los_pairs.csv", "ap_bandwidth.csv")
DIST = (15, 30, 60, 90, 120)
METHODS = ("pixel_tv", "masked_inr", "pnp_prior")
SCALING_METHODS = ("Pixel-TV", "INR")
INK = "#24374B"
MODES = ("dual2", "dual_native", "dual6")
BAND = (20, 160, 320)


def dump(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interior(visited):
    mask = ~visited
    mask[[0, -1], :] = mask[:, [0, -1]] = False
    return mask


def observations(runfile, key, mode, wall):
    with np.load(runfile("trials", f"{key}/{mode}.npz")) as run:
        path = run["path"]
    mask = np.zeros_like(wall, dtype=bool)
    mask[tuple(path.T)] = True
    return path, mask


def paired(groups, read, runfile):
    batch = read("course_replay")
    assert batch["verified_endpoints"] == 18
    a = read("arena")
    checkpoints, los = [], []
    for room in "DEF":
        for run in groups[room]:
            key, wall = run["key"], run["wall"]
            path, visited = observations(runfile, key, "act", wall)
            mask = interior(visited)
            with np.load(runfile("course_replay", key + ".npz")) as data:
                np.testing.assert_array_equal(data["path"], path)
                np.testing.assert_array_equal(data["domain"], mask)
                for rec in batch["checkpoints"][key]:
                    bands, d = rec["bands"], rec["distance_m"]
                    mode = {1: "act", 2: "act_dual"}[bands]
                    prefix = f"{mode}_{int(4 * d)}_"
                    sigma = data[prefix + "sigma"]
                    assert sigma.shape == (bands, *wall.shape)
                    rmse = position_rmse(data[prefix + "ap_hat"], run["ap"])
                    auc = binary_auc(wall[mask], sigma.mean(0)[mask])
                    assert (
                        mask.sum() == rec["n"] and wall[mask].sum() == rec["n_positive"]
                    )
                    np.testing.assert_allclose(
                        [rmse, auc],
                        [rec["ap_rmse_m"], rec["fixed_auc"]],
                        atol=1e-10,
                        rtol=0,
                    )
                    checkpoints.append(dict(room=room, key=key, **rec))
            # The second experiment uses a different flight with known AP locations.
            mask = interior(observations(runfile, key, "known2", wall)[1])
            air, wood = mask & ~wall, mask & (run["material"] == 2)
            assert mask.sum() == a[key]["n"] and air.any() and wood.any()
            with np.load(runfile("arena", key + ".npz")) as data:
                for method in METHODS:
                    for on in (0, 1):
                        name = method + ("_los" if on else "")
                        field = data[name + "_sigma"]
                        assert field.shape == (2, *wall.shape)
                        pred = field.mean(0) >= 4
                        ref = a[key]["models"][name]
                        fp = float(pred[air].mean())
                        np.testing.assert_allclose(
                            fp, ref["air_fp"], atol=1e-10, rtol=0
                        )
                        los.append(
                            {
                                "room": room,
                                "key": key,
                                "method": method,
                                "los": on,
                                "air": int(air.sum()),
                                "wood": int(wood.sum()),
                                "fp": int(pred[air].sum()),
                                "tp": int(pred[wood].sum()),
                                "air_fp_pct": 100 * fp,
                                "wood_recall_pct": 100 * float(pred[wood].mean()),
                                "ate_m": ref["power"]["ate_m"],
                            }
                        )
    assert len(checkpoints) == 90 and len(los) == 54
    dump(TABLES[0], checkpoints)
    dump(TABLES[1], los)
    return checkpoints, los


def score_map(field, wall, visited, ref):
    # Tolerance is one cell in both directions. AUC alone excludes visited cells.
    score = np.asarray(field, dtype=np.float32).mean(0)
    assert score.shape == wall.shape and np.isfinite(score).all()
    use = interior(visited)
    auc = binary_auc(wall[use], score[use])
    pred, truth = score[1:-1, 1:-1] >= 4, wall[1:-1, 1:-1]
    assert pred.any() and truth.any()
    n1 = (pred & (distance_transform_edt(~truth) <= 1)).sum()
    n2 = (truth & (distance_transform_edt(~pred) <= 1)).sum()
    hit = (n1 + n2) / 2
    iou = float(hit / (hit + pred.sum() - n1 + truth.sum() - n2))
    np.testing.assert_allclose(
        [auc, iou], [ref["unvisited_wall_auc"], ref["wall_iou_025"]], atol=1e-10, rtol=0
    )
    return {"unvisited": int(use.sum()), "auc": auc, "iou": iou}


def scaling(groups, read, runfile):
    count = read("i")["scenes"]
    bandwidth = read("wide_maps")
    rows = []
    for room in "ABC":
        scene = next(
            v for k, v in count.items() if k.startswith("scene_" + room.lower() + "_")
        )
        for run in groups[room]:
            key, wall = run["key"], run["wall"]
            path, visited = observations(runfile, key, "known2", wall)
            exp = next(z for z in scene["trials"] if z["seed"] == int(key[1:]))
            for field, x in [("path", path), ("visited", visited)]:
                assert sha256(x.tobytes()).hexdigest() == exp[field + "_sha256"]
            for mode, n in zip(MODES, [2, len(run["ap"]), 6], strict=True):
                case = exp["cases"][mode]
                assert case["aps"] == n and case["signals"] == ["total_24", "total_20"]
                for m in METHODS[:2]:
                    entry = case["methods"][m]
                    scores = score_map(entry["sigma"], wall, visited, entry["metrics"])
                    rows.append(
                        dict(
                            room=room,
                            key=key,
                            source="i1",
                            case=mode,
                            aps=n,
                            bandwidth_mhz="",
                            method=m,
                            **scores,
                        )
                    )
            models = bandwidth[room]["trials"][key[1:]]
            with np.load(runfile("wide_maps", key + ".npz")) as data:
                for bw in BAND:
                    for mode in ("ideal", "all"):
                        tag = f"{mode}_{bw}"
                        for m in METHODS[:2]:
                            scores = score_map(
                                data[tag + m], wall, visited, models[tag][m]
                            )
                            rows.append(
                                dict(
                                    room=room,
                                    key=key,
                                    source="wide_maps",
                                    case=tag,
                                    aps=len(run["ap"]),
                                    bandwidth_mhz=bw,
                                    method=m,
                                    **scores,
                                )
                            )
    assert len(rows) == 162
    dump(TABLES[2], rows)
    return rows


def average(rows, n, values, **where):
    batch = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(batch) == n == len({r["key"] for r in batch})
    return [float(np.mean([r[k] for r in batch])) for k in values]


def collect(groups, read, runfile):
    checkpoints, los = paired(groups, read, runfile)
    scales = scaling(groups, read, runfile)
    cur, diag, scale = {}, {}, {}
    for room in "DEF":
        cur[room] = [
            [
                average(
                    checkpoints,
                    3,
                    ["ap_rmse_m", "fixed_auc"],
                    room=room,
                    bands=b,
                    distance_m=d,
                )
                for d in DIST
            ]
            for b in (1, 2)
        ]
        diag[room] = [
            [
                average(
                    los,
                    3,
                    ["air_fp_pct", "wood_recall_pct", "ate_m"],
                    room=room,
                    method=m,
                    los=o,
                )
                for o in (0, 1)
            ]
            for m in METHODS
        ]
    for mode, tags in [
        ("aps", MODES),
        ("ideal", [f"ideal_{bw}" for bw in BAND]),
        ("all", [f"all_{bw}" for bw in BAND]),
    ]:
        scale[mode] = [
            [average(scales, 9, ["auc", "iou"], method=m, case=case) for case in tags]
            for m in METHODS[:2]
        ]
    change = np.diff(np.array(list(diag.values())), axis=2).squeeze(2)
    summary = {
        "checkpoints": cur,
        "los": diag,
        "scaling": scale,
        "lower_fp": int((change[:, :, 0] < 0).sum()),
        "lower_wood": int((change[:, :, 1] < 0).sum()),
        "rows": [len(t) for t in (checkpoints, los, scales)],
    }
    assert (summary["lower_fp"], summary["lower_wood"]) == (8, 9)
    return summary


W, H = 252, 182


def plate(titles):
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(W / 72, H / 72))
    axes = []
    for j, (tag, t) in enumerate(zip("abcd", titles, strict=True)):
        x = (21, 148)[j % 2]
        y = (106, 20)[j // 2]
        ax = fig.add_axes([x / W, y / H, 96 / W, 51 / H])
        fig.text(
            (x - 18) / W,
            (y + 59.5) / H,
            tag,
            fontsize=9.8,
            weight="bold",
            va="center",
            color=INK,
        )
        fig.text(
            (x - 6) / W,
            (y + 59) / H,
            t,
            fontsize=8.0,
            weight="bold",
            va="center",
            color=INK,
        )
        ax.tick_params(labelsize=7.15, colors=INK, pad=1.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.46)
        axes.append(ax)
    return fig, axes


def save(fig, name):
    from matplotlib import pyplot as plt

    fig.savefig(OUT / "figures" / name, metadata={"CreationDate": None})
    plt.close(fig)


def legend(fig, items):
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            lw=1.02,
            color=color,
            ls=style,
            marker=shape,
            ms=3.05,
            mew=0.5,
            mfc=color if shape else "none",
            label=txt,
        )
        for txt, color, style, shape in items
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.50, 0.973),
        ncol=len(handles),
        handlelength=1.3,
        columnspacing=0.92,
        handletextpad=0.39,
        borderaxespad=0,
        frameon=False,
        fontsize=7.5,
    )


def curve(ax, x, y, i, dashed, color):
    ax.plot(
        x,
        y,
        marker=("o", "s", "^")[i],
        ms=2.78,
        color=color,
        mew=0.6,
        mfc="white" if dashed else color,
        lw=0.96,
        ls=(0, (3, 1.5)) if dashed else "-",
        clip_on=False,
    )


def mapping(summary):
    fig, axes = plate(
        ["AP 位置 RMSE (m)", "未访格 AUC", "空气格误报率 (%)", "木墙召回率 (%)"]
    )
    legend(
        fig,
        [
            (NAMES[room], col, "-", sym)
            for room, col, sym in zip("DEF", SCENE_COLORS, "os^", strict=True)
        ]
        + [("单频", INK, "-", None), ("双频", INK, "--", None)],
    )
    for j, ax in enumerate(axes[:2]):
        for i, room in enumerate("DEF"):
            for b in (0, 1):
                curve(
                    ax,
                    DIST,
                    np.array(summary["checkpoints"][room])[b, :, j],
                    i,
                    b,
                    SCENE_COLORS[i],
                )
        ax.set(xlim=(12, 123), xticks=DIST)
        ax.set_xlabel("探索里程 (m)", fontsize=7.35, labelpad=0.65)
    axes[0].set(ylim=(0, 7), yticks=[0, 2, 4, 6])
    axes[1].set(ylim=(0.5, 0.9), yticks=[0.5, 0.6, 0.7, 0.8, 0.9])
    for j, ax in enumerate(axes[2:]):
        for i, room in enumerate("DEF"):
            for k, pair in enumerate(summary["los"][room]):
                x = k + (i - 1) * 0.284 + np.asarray([-0.070, 0.070])
                vals = np.array(pair)[:, j]
                ax.plot(x, vals, color=SCENE_COLORS[i], lw=1.07, zorder=2)
                for t, value in enumerate(vals):
                    ax.scatter(
                        [x[t]],
                        [value],
                        s=11.5,
                        marker="os^"[i],
                        fc=SCENE_COLORS[i] if t else "white",
                        ec=SCENE_COLORS[i],
                        lw=0.81,
                        zorder=3 + t,
                    )
        ax.set(
            xlim=(-0.52, 2.52), xticks=range(3), xticklabels=[*SCALING_METHODS, "PnP-S"]
        )
        for tick in ax.get_xticklabels():
            tick.set_color(METHOD_COLORS.get(tick.get_text(), INK))
        ax.tick_params(axis="x", length=0, pad=3, labelsize=7.15)
        for x in (0.5, 1.5):
            ax.axvline(x, color=GRID, lw=0.46, ls=(0, (2, 2)))
    axes[2].set(ylim=(0, 13.5), yticks=[0, 4, 8, 12])
    axes[3].set(ylim=(0, 65), yticks=[0, 20, 40, 60])
    save(fig, FILES[0])


def scaling_plate(stats):
    fig, axes = plate(["未访格 AUC", "未访格 AUC", "容差 IoU", "容差 IoU"])
    legend(
        fig,
        [
            *(
                (m, METHOD_COLORS[m], "-", shape)
                for m, shape in zip(SCALING_METHODS, "os", strict=True)
            ),
            ("理想频响", INK, "-", None),
            ("联合扰动", INK, "--", None),
        ],
    )
    for j, ax in enumerate(axes):
        right = j % 2
        for m in (0, 1):
            for mode in ("ideal", "all") if right else ("aps",):
                curve(
                    ax,
                    BAND if right else range(3),
                    np.array(stats[mode])[m, :, j // 2],
                    m,
                    mode == "all",
                    METHOD_COLORS[SCALING_METHODS[m]],
                )
        if right:
            ax.set(xlim=(0, 340), xticks=BAND)
        else:
            ax.set(
                xlim=(-0.14, 2.14), xticks=range(3), xticklabels=["2", "原布局", "6"]
            )
        ax.set_xlabel("带宽 (MHz)" if right else "AP 数量", fontsize=7.35, labelpad=0.6)
    axes[0].set(ylim=(0.76, 0.90), yticks=[0.76, 0.80, 0.84, 0.88])
    axes[1].set(ylim=(0.76, 0.82), yticks=[0.76, 0.78, 0.80, 0.82])
    axes[2].set(ylim=(0.35, 0.50), yticks=[0.35, 0.40, 0.45, 0.50])
    axes[3].set(ylim=(0.32, 0.40), yticks=[0.32, 0.34, 0.36, 0.38, 0.40])
    save(fig, FILES[1])


def export(groups, read, runfile):
    report = collect(groups, read, runfile)
    mapping(report)
    scaling_plate(report["scaling"])
    return report


def check_labels(pages, report, p8, p7_right):
    p2, p5 = ("".join(pages[x - 1].split()) for x in (2, 5))
    drop = report["opening_figure"]["drop"]
    z = drop["current"]
    for word in (
        f"{z['distance_m']:.2f}m",
        f"{abs(z['obs_ap2_dbm']):.2f}",
        f"{abs(z['right_ap2_dbm']):.2f}",
        f"{abs(z['left_ap2_dbm']):.2f}",
        f"{z['prior_mass_x_gt11']:.1%}",
        f"{z['post_mass_x_gt11']:.1%}",
        f"{drop['previous']['error_m']:.3f}",
        f"{z['error_m']:.3f}",
        f"{z['omit_ap2_error_m']:.3f}",
    ):
        assert word in p2, word

    out = report["rerun_panels"]
    scale = out["scaling"]
    for label in (
        "AP位置RMSE",
        "木墙召回率",
        "空气格误报率",
        "联合扰动",
        "理想频响",
        "容差IoU",
        "原布局",
    ):
        assert label in p5, label
    numbers = []
    e = out["checkpoints"]["E"][1]
    for pos in (2, 4):
        numbers.extend(e[pos])
    for k, indices in (("aps", (0, 2)), ("ideal", (0, 2)), ("all", (2,))):
        for method in scale[k]:
            numbers.extend(method[j][0] for j in indices)
    for method in range(2):
        for measure in range(2):
            assert scale["aps"][method][0][measure] < scale["aps"][method][2][measure]
            assert (
                scale["ideal"][method][0][measure] > scale["ideal"][method][2][measure]
            )
    assert (
        scale["aps"][0][2][0] < scale["aps"][1][2][0]
        and scale["aps"][0][2][1] > scale["aps"][1][2][1]
    )
    for j in (0, 1):
        numbers.append(np.mean([d[2][j][2] for d in out["los"].values()]))
        assert f"{out['los']['F'][0][j][1]:.1f}%" in p5
    for n in numbers:
        assert f"{n:.3f}" in p5, n
    assert "原信道与重新追踪的信道" in p8 and "沿用开发期结果" not in p8
    assert "增大带宽未见同样收益" in p7_right

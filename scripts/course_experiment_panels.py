"""Recompute the course-paper paired diagnostics, display the RF geometry and lab sequence."""

import csv
import json
from pathlib import Path

import course_plot_styles as style
import numpy as np
from course_plot_styles import GRID, TEAL
from course_plot_styles import NAVY as INK

OUT = Path(__file__).resolve().parents[1] / "outputs/paper_course"
NAMES = dict(
    zip(
        "ABCDEF",
        ["T 形隔墙", "承重柱", "混合走廊", "错位隔墙", "带柱通道", "多门分区"],
        strict=True,
    )
)

TABLES = (
    "motion_pairs.csv",
    "lab_sequence.csv",
    "cabinet_progress.csv",
    "receiver_channels.csv",
)
FILES = ("layouts.pdf", "lab_sequence.pdf")


def dump(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def canvas(w, h):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(w / 72, h / 72))

    def axes(x, y, dx, dy):
        return fig.add_axes([x / w, y / h, dx / w, dy / h])

    def text(x, y, s, c=INK, size=7.4, bold=False, align="left", **kw):
        return fig.text(
            x / w,
            y / h,
            s,
            color=c,
            fontsize=size,
            va="center",
            ha=align,
            weight="bold" if bold else "normal",
            **kw,
        )

    return fig, axes, text


def finish(fig, k):
    import matplotlib.pyplot as plt

    fig.savefig(OUT / "figures" / FILES[k], dpi=600, metadata={"CreationDate": None})
    plt.close(fig)


def record_id(r):
    return (r["room"] + str(r["seed"]), r["draw"], r["motion"], r["error_model"])


def motion(groups, runfile, read):
    ref = {record_id(r): r for r in read("course_motion")["pairs"]}
    add = {record_id(r): r for r in read("course_anchor")["rows"]}
    assert ref.keys() == add.keys() and len(add) == 360
    records = []
    plots = []
    for room in "DEF":
        for i, g in enumerate(groups[room]):
            k = g["key"]
            with (
                np.load(runfile("course_motion", k + ".npz")) as a,
                np.load(runfile("course_anchor", k + ".npz")) as b,
            ):
                cells = a["cells"]
                assert cells.shape == (49, 2) and not g["wall"][tuple(cells.T)].any()
                assert len(set(map(tuple, cells))) == 48
                np.testing.assert_array_equal(np.ptp(cells, axis=0), [12, 12])
                if i == 0:
                    example = [
                        a["loop_" + s][0]
                        for s in ("truth", "biased_off", "biased_power")
                    ]
                    first = cells
                np.testing.assert_array_equal(cells, first)
                for kind in ("hold", "loop"):
                    truth = a[kind + "_truth"]
                    ideal = (cells[:, ::-1] + 0.5) / 4
                    np.testing.assert_array_equal(
                        truth,
                        np.broadcast_to(
                            ideal if kind == "loop" else ideal[0], (10, 49, 2)
                        ),
                    )
                    for mode in ("biased", "jitter"):
                        prefix = kind + "_" + mode + "_"
                        delta = a[prefix + "odom"] - truth
                        np.testing.assert_allclose(
                            delta,
                            a["hold_" + mode + "_odom"] - a["hold_truth"],
                            atol=1e-13,
                            rtol=0,
                        )
                        if mode == "biased":
                            np.testing.assert_allclose(
                                np.linalg.norm(delta[:, -1], axis=1),
                                1,
                                rtol=0,
                                atol=1e-12,
                            )
                        err = {
                            m: np.linalg.norm(data[prefix + m] - truth, axis=2)
                            for m, data in (("off", a), ("power", a), ("anchor", b))
                        }
                        for j in range(10):
                            key = (k, j, kind, mode)
                            row = dict(
                                ref[key], anchor_rmse_m=add[key]["anchor_rmse_m"]
                            )
                            for name, v in err.items():
                                seq = v[j]
                                val = float(np.sqrt(np.mean(seq**2)))
                                assert (
                                    abs(val - row[name + "_rmse_m"]) < 1e-10
                                    and seq[0] == 0
                                )
                                for suffix, number in (
                                    ("last_m", seq[-1]),
                                    ("max_m", seq.max()),
                                ):
                                    label = name + "_" + suffix
                                    if label in row:
                                        assert abs(row[label] - number) < 1e-10
                                    row[label] = float(number)
                            records.append(row)
        plots.append((groups[room][0], example))
    dump(TABLES[0], records)
    summary = {}
    for kind in ("hold", "loop"):
        for mode in ("biased", "jitter"):
            rows = [
                z for z in records if z["motion"] == kind and z["error_model"] == mode
            ]
            assert len(rows) == 90
            detail = {
                k: float(np.mean([t[k + "_rmse_m"] for t in rows]))
                for k in ("off", "power", "anchor")
            }
            detail["improved"] = sum(t["off_rmse_m"] > t["power_rmse_m"] for t in rows)
            summary[kind + "_" + mode] = detail
    movement_plate(plots)
    return summary


def movement_plate(rows):
    from course_guard_report import FINAL
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes, text = canvas(472, 215)
    keys = ("truth", "raw", "old", "matched", "guard")
    curve = {kind: {m: [] for m in keys[1:]} for kind in ("hold", "loop", "variable")}
    for f in sorted(FINAL.glob("*.npz")):
        with np.load(f) as data:
            for kind, lines in curve.items():
                for i in range(10):
                    prefix = f"fresh_{kind}_{i}_biased_"
                    truth = data[prefix + "truth"]
                    for m, series in lines.items():
                        series.append(np.linalg.norm(data[prefix + m] - truth, axis=1))
    for j, (group, tracks) in enumerate(rows):
        room = group["key"][0]
        x = (21, 174, 327)[j]
        width = group["wall"].shape[1] / 4
        span = 9.2 * width
        text(x - 10, 208, "abc"[j], size=11, bold=True)
        text(x + 3, 208, NAMES[room], size=9.2, bold=True)
        text(
            x + span + 5,
            208,
            f"{width:.0f}×10 m · {len(group['ap'])} 个 AP",
            size=8.0,
            align="right",
        )
        ax = axes(x, 105, span, 92)
        ax.imshow(
            group["material"],
            origin="lower",
            interpolation="nearest",
            extent=(0, width, 0, 10),
            vmin=0,
            vmax=2,
            cmap=ListedColormap(style.MATERIALS),
        )
        ax.scatter(
            *group["ap"].T,
            s=26,
            **style.SIM_AP,
            lw=0.5,
            zorder=5,
        )
        with np.load(FINAL / (group["key"] + ".npz")) as replay:
            for m in ("truth", "raw", "old", "guard"):
                track = replay["loop_0_biased_" + m]
                if m in ("truth", "old"):
                    np.testing.assert_allclose(
                        track, tracks[0 if m == "truth" else 2], rtol=0, atol=1e-10
                    )
                ax.plot(
                    *track.T,
                    **style.line_style(m),
                    lw=1.25 if m == "truth" else 0.95,
                )
                if m != "truth":
                    ax.scatter(
                        *track[-1],
                        s=10,
                        ec="white",
                        fc=style.POSITION[m].color,
                        lw=0.45,
                        zorder=5,
                    )
        ax.scatter(*tracks[0][0], s=22, ec=INK, fc="white", lw=1.15, zorder=6)
        ax.set(
            xlim=(0, width), ylim=(0, 10), xticks=[0, 4, 8, width], yticks=[0, 5, 10]
        )
        ax.tick_params(labelsize=7.9, pad=1.6, length=2)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
        text(x - 10, 68, "def"[j], size=11, bold=True)
        text(x + 3, 68, ["定点", "方形航线", "随机步长长航线"][j], size=9.1, bold=True)
        text(x + span + 5, 68, "平均位置误差 (m)", size=8.0, align="right")
        bottom = axes(x, 20, span, 38)
        np.testing.assert_allclose(
            ax.get_position().intervalx,
            bottom.get_position().intervalx,
            rtol=0,
            atol=1e-12,
        )
        bottom.grid(axis="y", color=GRID, lw=0.5)
        for m, series in list(curve.values())[j].items():
            assert len(series) == 90
            mean = np.mean(series, axis=0)
            bottom.plot(mean, **style.line_style(m), lw=1.14 if m == "guard" else 1.0)
        bottom.set(
            xlim=(0, len(mean) - 1),
            xticks=np.linspace(0, len(mean) - 1, 5),
            yticks=[0, 0.5, 1, 1.5, 2],
            ylim=(-0.04, 2.08),
        )
        bottom.set_yticklabels(["0", "", "1", "", "2"])
        bottom.tick_params(labelsize=7.9, pad=1.4, length=2)
        bottom.set_xlabel("更新步数", labelpad=0.45, fontsize=8.1)
        bottom.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], lw=1.35, **style.line_style(k)) for k in keys]
    handles.extend(
        [
            Line2D(
                [],
                [],
                ms=5.0,
                ls="none",
                **style.legend_marker(style.SIM_AP),
                label="AP 真值",
            ),
            Patch(fc=style.MATERIALS[1], label="混凝土墙"),
            Patch(fc=style.MATERIALS[2], label="木隔断"),
        ]
    )
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 84 / 215),
        frameon=False,
        fontsize=8.48,
        ncol=len(handles),
        columnspacing=1.2,
        handlelength=1.52,
        handletextpad=0.47,
    )
    finish(fig, 0)


def sequence(runfile):
    import matplotlib as mpl
    from matplotlib import patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    from prowl_tomo.lab_geometry import LabGeometry

    spec = json.loads(runfile("course_motion", "lab.json").read_bytes())
    room = LabGeometry(OUT.parents[1] / "configs/lab_geometry_wo04b.yaml")
    assert {k: list(v) for k, v in room.aps.items()} == spec["ap_tiles"]
    with (
        np.load(runfile("course_motion", "prefixes.npz")) as f,
        np.load(runfile("cabinet", "fields.npz")) as c,
    ):
        fields, tiles, elapsed = f["fields"], f["tiles"], f["elapsed_min"]
        assert fields.shape == (6, 12, 25) and np.all(np.diff(elapsed) > 0)
        np.testing.assert_allclose(
            fields[-1].ravel(),
            c["all_given_ap2_Classic_RTI"].ravel(),
            rtol=0,
            atol=1e-9,
        )
        positive = f["main_cabinet"]
    assert positive[2:10, 17:19].all() and positive.sum() == 16
    dump(
        TABLES[1],
        [
            {
                "order": i + 1,
                "column": int(x),
                "row": int(y),
                "elapsed_minutes": float(elapsed[i]),
            }
            for i, (x, y) in enumerate(tiles)
        ],
    )
    dump(
        TABLES[2],
        [
            {
                **{k: v for k, v in r.items() if k not in ("peak_xy", "window")},
                **r["window"],
                "peak_column": r["peak_xy"][0],
                "peak_row": r["peak_xy"][1],
            }
            for r in spec["prefixes"]
        ],
    )
    dump(TABLES[3], spec["stats"])
    fig, axes, text = canvas(252, 273)
    text(1, 266, "b", size=10, bold=True)
    text(12, 266, "实验室测点与采样顺序", size=8.1, bold=True)
    text(250, 266, "每格 0.55 m", size=7.5, align="right")
    ax = axes(15, 146, 230, 110.4)
    ax.set(
        xlim=(0.5, 25.5),
        ylim=(0.5, 12.5),
        xticks=[1, 5, 10, 15, 20, 25],
        yticks=[1, 4, 8, 12],
    )
    ax.tick_params(labelsize=7.05, pad=1.4, length=1.6)
    for spine in ax.spines.values():
        spine.set_visible(True)
    for x in np.arange(1.5, 25):
        ax.axvline(x, color="#DBE4EC", lw=0.38, zorder=0)
    for y in np.arange(1.5, 12):
        ax.axhline(y, color="#DBE4EC", lw=0.38, zorder=0)
    cabinets = [
        (a.x[0] - 0.5, a.y[0] - 0.5, a.x[1] - a.x[0] + 1, a.y[1] - a.y[0] + 1)
        for a in room.obstacles
        if a.name.startswith("cabinet_")
    ]
    assert len(cabinets) == 3
    for box in cabinets:
        ax.add_patch(Rectangle(box[:2], *box[2:], fc="#B0BECC", ec="#677B90", lw=0.45))
    ax.text(
        18.5,
        6.5,
        "主柜",
        color=INK,
        va="center",
        ha="center",
        rotation=90,
        fontsize=7.2,
    )
    cmap = LinearSegmentedColormap.from_list("order", [INK, TEAL, "#CE6F37"])
    ax.plot(*tiles.T, ls="--", lw=0.64, color="#74899B", zorder=2)
    ax.scatter(
        *tiles.T, c=np.arange(35), cmap=cmap, s=18, lw=0.46, edgecolor="white", zorder=4
    )
    for number, shift in {
        1: (-7, 0),
        5: (-7, 0),
        10: (8, -1),
        15: (8, 18),
        20: (7, 1),
        25: (12, -1),
        30: (0, 9),
        35: (-8, 1),
    }.items():
        ax.annotate(
            str(number),
            tiles[number - 1],
            xytext=shift,
            arrowprops={
                "arrowstyle": "-",
                "color": INK,
                "lw": 0.5,
                "shrinkA": 0,
                "shrinkB": 3,
            }
            if number in (15, 25)
            else None,
            textcoords="offset points",
            va="center",
            ha="center",
            color=INK,
            fontsize=7.05,
            bbox={"fc": "white", "ec": "none", "pad": 0.05},
            zorder=6,
        )
    assert np.array_equal(tiles[5], room.aps["AP-1"])
    for key, offset, label in (
        ("AP-1", (-6, 12), "AP-1 与第 6 点"),
        ("AP-2", (-6, -10), "工位 AP-2"),
    ):
        ap = room.aps[key]
        ref = style.LAB_REFERENCE if key == "AP-2" else INK
        ax.scatter(
            *ap,
            marker="o",
            s=47,
            fc="none",
            ec=ref,
            lw=1.15,
            path_effects=[pe.withStroke(linewidth=2.05, foreground="white")],
            zorder=5,
        )
        ax.annotate(
            label,
            ap,
            xytext=offset,
            textcoords="offset points",
            fontsize=7.1,
            color=ref,
            va="center",
            ha="center",
            bbox={"fc": "white", "ec": "none", "pad": 0.35},
        )
    text(10, 129, "采样序号", size=7.2)
    strip = axes(53, 127, 61, 4)
    strip.imshow(np.linspace(0, 1, 60)[None], aspect="auto", cmap=cmap)
    strip.set_axis_off()
    text(49, 129, "1", size=7.0, align="right")
    text(118, 129, "35", size=7.0)
    text(247, 129, "灰色区域为金属柜", size=7.2, align="right")
    for i, (field, r) in enumerate(zip(fields, spec["prefixes"], strict=True)):
        px = 2 + 84 * (i % 3)
        py = 72 - 52 * (i // 3)
        assert r["elapsed_min"] == elapsed[r["n"] - 1]
        assert np.allclose(
            np.array(np.unravel_index(field.argmax(), field.shape))[::-1] + 1,
            r["peak_xy"],
        )
        text(px, py + 43, "cdefgh"[i], size=9.1, bold=True)
        text(px + 10, py + 43, f"{r['n']} 点 · {r['elapsed_min']:.1f} min", size=7.3)
        a = axes(px, py, 79, 79 * 12 / 25)
        a.imshow(
            field,
            cmap=style.ATTENUATION,
            origin="lower",
            extent=(0.5, 25.5, 0.5, 12.5),
            vmin=0,
            vmax=style.LAB_RTI_MAX,
            interpolation="nearest",
        )
        a.add_patch(
            Rectangle(
                (17.5, 2.5),
                2,
                8,
                fill=False,
                ec=style.CABINET,
                lw=0.63,
                ls=style.CABINET_DASH,
                path_effects=[pe.withStroke(linewidth=1.3, foreground="white")],
            )
        )
        a.set_axis_off()
    text(2, 6, "RTI 衰减密度 (dB/m)", c=style.METHOD_COLORS["RTI"], size=7.2)
    cb = axes(85, 3, 73, 4.4)
    mpl.colorbar.ColorbarBase(
        cb,
        cmap=style.ATTENUATION,
        norm=mpl.colors.Normalize(0, style.LAB_RTI_MAX),
        orientation="horizontal",
        ticks=style.LAB_RTI_TICKS,
    )
    cb.tick_params(labelsize=7, length=1, pad=0.4)
    cb.xaxis.set_ticks_position("top")
    fig.add_artist(
        Line2D(
            [174 / 252, 185 / 252],
            [6 / 273] * 2,
            transform=fig.transFigure,
            ls=style.CABINET_DASH,
            color=style.CABINET,
            lw=0.9,
        )
    )
    text(188, 6, "主柜位置", size=7.25)
    finish(fig, 1)
    return spec


def export(groups, read, runfile):
    for stage in ("course_motion", "course_anchor"):
        runfile(stage, "input.json")
    return {"paired": motion(groups, runfile, read), "lab": sequence(runfile)}


def check(pages, control, tex):
    import re

    clean = ["".join(s.split()) for s in pages]
    body = "".join(clean)
    assert not re.search(r"(?<![A-Za-z])[A-F]\d{2,3}(?![0-9])", body), re.findall(
        r".{6}(?<![A-Za-z])[A-F]\d{2,3}.{6}", body
    )
    assert r"\lead{" not in tex and r"\noindent\textbf" not in tex
    for name in NAMES.values():
        assert name.replace(" ", "") in clean[2], name
    for name in ("PnP-B", "PnP-S", "PnP-SL"):
        assert name in clean[3] and name in clean[4], name
    for tag in (
        "d101",
        "layouts",
        "recon",
        "online",
        "scaling",
        "cfo",
        "sequence",
        "lab",
    ):
        first = tex.index(r"\ref{fig:" + tag + "}")
        plate = tex.index("}{" + tag + "}{")
        assert first < plate, tag
    assert clean[5].index("室内定点实测") < clean[5].index("ANTSDRU200")
    for label in (
        "起点校准后",
        "联合修正",
        "平均位置误差",
        "方形航线",
        "随机步长长航线",
    ):
        assert label in clean[2], label
    for key, row in control["paired"].items():
        for name in ("off", "power"):
            assert f"{row[name]:.3f}" in clean[3], (key, name)
    for n in control["lab"]["prefixes"]:
        assert f"{n['n']}点" in clean[5] and f"{n['elapsed_min']:.1f}" in clean[5]
    for row in control["lab"]["stats"]:
        assert f"{row['mhz']:.0f}" in clean[5]
        assert str(row["detections"]) in clean[5] and f"{row['points']}/35" in clean[5]
    assert "Ours" in clean[4] and "Ours" in clean[6]
    assert clean[4].count("↑") >= 2 and clean[4].count("↓") >= 2
    assert clean[6].count("↑") >= 2 and clean[6].count("↓") >= 5
    assert "0.213" in body and "2.207" in body

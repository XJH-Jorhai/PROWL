"""Chinese panels and table inputs from WO-06 and a replay of measured U200 data."""

import json
from pathlib import Path

import course_plot_styles as visual
import numpy as np
from course_plot_styles import GRID, NAVY, RUST, TEAL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/paper_course/figures"
FILES = ("lab_replay.pdf", "lab_maps.pdf")
INK, MUTED = "#1C3042", "#485F74"
METHODS = ("Classic_RTI", "Pixel_TV")
COLUMNS = (
    "given_ap2",
    "blind_prowl_n20",
    "blind_prowl_n15",
    "blind_l2_n20",
    "blind_l2_n15",
)
MAP_TITLES = (
    "给定 AP-2",
    "上包络 n = 2",
    "上包络 n = 1.5",
    "平方损失 n = 2",
    "平方损失 n = 1.5",
)
POLICIES = {
    "Active-Legacy": ("功率变化选点", RUST, "o"),
    "Active-Density": ("距离覆盖选点", TEAL, "D"),
    "Random": ("随机选点", NAVY, "s"),
    "Random-MatchedQuota": ("配额匹配随机选点", "#79608F", "^"),
}


def load_sources(verify, runfile, read):
    import run_wo04b2_real_lab as lab

    from prowl_tomo import real_lab_eval as ev

    m = json.loads(runfile("course_replay", "u200.json").read_bytes())
    src = json.loads(runfile("lab", "input.json").read_bytes())["inputs"]
    h = src[lab.MANIFEST.relative_to(ROOT).as_posix()]
    manifest = json.loads(verify(lab.MANIFEST, h).read_bytes())
    for file, expected in manifest["sources"].items():
        verify(ROOT / manifest["analysis_dir"] / file, expected)
    verify(ROOT / manifest["geometry"], manifest["geometry_sha256"])
    # Input hashes bind the saved frame rows to their session and tile records.
    _, tiles, xy, frames, _, _ = lab.load(verify=False)
    np.testing.assert_array_equal(tiles, m["tiles"])
    assert tiles.shape == (35, 2) and set(ev.POLICIES) == set(POLICIES)
    audit = {}
    measured = {}
    for ch in (1, 11):
        k = str(ch)
        hz = np.vstack(frames[ch])[:, 0]
        gate = ev.dominant(hz)
        ref = m["cfo"][k]
        assert len(hz) == ref["n"] and gate.accepts(hz).sum() == ref["retained"]
        assert (gate.center_hz, 2 * gate.half_width_hz) == (
            ref["center_hz"],
            ref["bandwidth_hz"],
        )
        count, bins = np.histogram(hz / 1000, bins=np.arange(-62, 54, 0.5))
        assert count.sum() == len(hz)
        profiles = {}
        for mode, band in (("raw", None), ("clean", gate)):
            db = np.array(
                [ev.reduce_frames(group, band) for group in frames[ch]], float
            )
            if k == "1" and mode == "clean":
                np.testing.assert_allclose(db, m["power_db"], atol=1e-9, rtol=0)
            ids = [tiles.tolist().index([x, 7]) for x in (16, 17, 20, 21, 22)]
            profiles[mode] = db[ids] - db[ids[:2]].mean()
            assert np.isfinite(profiles[mode]).all()
        measured[ch] = (bins, 100 * count / len(hz), gate, profiles)
        audit["channel_" + k] = {
            "detections": len(hz),
            "retained": ref["retained"],
            "center_hz": gate.center_hz,
            "half_width_hz": gate.half_width_hz,
            "row7_difference_db": float(-profiles["clean"][2:].mean()),
        }
    masks = {"all": np.ones(35, bool), "east": tiles[:, 0] >= 20}
    assert masks["east"].sum() == 14
    curves = {}
    for view in ("raw", "clean"):
        for region, mask in masks.items():
            for method in POLICIES:
                y = []
                for budget in ev.BUDGETS:
                    z = m["replay"][view]["budgets"][str(budget)][method]
                    # Each target contributes once after averaging its starting pairs.
                    value = np.array(z["by_tile_db"])[mask].mean()
                    np.testing.assert_allclose(value, z[region], rtol=0, atol=1e-10)
                    y.append(value)
                curves[region, method, view] = y
    raw, clean = (m["replay"][k]["diagnostics_10"] for k in ("raw", "clean"))
    audit["replay_check"] = {
        "near_pair_share": raw["pair_6_6_7_contribution_db"] / raw["legacy_net_sum_db"],
        "quota_shares": [
            d["east_quota_penalty_db"]
            / (d["east_quota_penalty_db"] + d["east_legacy_minus_quota_db"])
            for d in (raw, clean)
        ],
        "mae10": [
            m["replay"]["clean"]["budgets"]["10"][k]["all"]
            for k in ("Active-Legacy", "Active-Density")
        ],
        "repeat": m["repeated_abs_db"],
        "excess": m["shadow"]["fitted"]["row7_excess_db"],
        "p": [m["shadow"][k]["p_two_sided"] for k in ("fitted", "free_space")],
    }
    audit["replay_mae_checked"] = sum(map(len, curves.values()))
    folds = m["loo"]
    assert len(folds) == 35
    for i, row in enumerate(folds):
        np.testing.assert_array_equal(row["train_indices"], np.delete(np.arange(35), i))
        assert row["index"] == i and row["truth_db"] == m["power_db"][i]
        assert row["gate"] == {"center_hz": 9000, "half_width_hz": 2000}
    loo = {
        k: float(np.mean([abs(z["prediction_db"][k] - z["truth_db"]) for z in folds]))
        for k in ("IDW", "Distance", *METHODS)
    }
    cab = read("cabinet")["conditions"]["all"]["models"]
    with np.load(runfile("cabinet", "fields.npz")) as archive:
        items, stats = map_data(archive, tiles, xy, cab)
    audit["maps"] = [item["statistics"] for item in items]
    audit["auc_table"] = stats
    audit["loo_mae_db"] = loo
    return {
        "measured": measured,
        "curves": curves,
        "budgets": ev.BUDGETS,
        "tiles": tiles,
        "items": items,
        "audit": audit,
        "loo": loo,
        "stats": stats,
    }


def map_data(archive, tiles, xy, cab):
    from prowl_tomo.real_lab_eval import SHAPE, STEP, links

    assert SHAPE == (12, 25) and STEP == 0.55
    visited = np.zeros(SHAPE, dtype=bool)
    visited[tiles[:, 1] - 1, tiles[:, 0] - 1] = True
    cabinet = archive["positive"].reshape(SHAPE)
    assert cabinet.sum() == 16 and cabinet[2:10, 17:19].all()

    def auc(field, mask):
        pos = field[mask & cabinet][:, None]
        neg = field[mask & ~cabinet][None, :]
        return float(((pos > neg) + 0.5 * (pos == neg)).mean())

    def get(key, attr):
        return archive["all_" + key + "_" + attr]

    own_masks = {k: get(k, "covered").reshape(SHAPE) for k in cab}
    common5 = np.logical_and.reduce(list(own_masks.values()))
    assert (
        set(cab) == set(COLUMNS)
        and common5.sum() == 82
        and (common5 & cabinet).sum() == 13
    )
    result, stats = [], {}

    def peak(field, domain):
        y, x = np.unravel_index(np.where(domain, field, -np.inf).argmax(), SHAPE)
        assert np.count_nonzero(field[domain] == field[y, x]) == 1
        return [int(x + 1), int(y + 1), float(field[y, x])]

    for key in cab:
        ap_m = get(key, "ap")
        ap = ap_m / STEP + 0.5
        offset = float(np.linalg.norm(ap - [6, 5]) * STEP)
        np.testing.assert_allclose(offset, cab[key]["offset_m"], atol=1e-9, rtol=0)
        d = links(xy, [ap_m])[1]
        mask = (d > 0).any(0).reshape(SHAPE)
        own = own_masks[key]
        np.testing.assert_array_equal(mask & ~visited, own)
        paired = own & own_masks[COLUMNS[0]]
        fields, scores = {}, {}
        table = []
        for method in METHODS:
            field = get(key, method).reshape(SHAPE)
            assert np.isfinite(field).all() and field.min() >= 0
            fields[method] = field
            scores[method] = [auc(field, own), auc(field, paired)]
            table.append(auc(field, common5))
            np.testing.assert_allclose(
                auc(field, archive["domain"].reshape(SHAPE)),
                cab[key][method]["auc"],
                atol=1e-10,
                rtol=0,
            )
        stats[key] = {"offset": offset, "auc82": table}
        peaks82 = [peak(fields[m], common5) for m in METHODS]
        result.append(
            {
                "ap": ap,
                "coverage": mask,
                "fields": fields,
                "statistics": {
                    "key": key,
                    "covered": int(mask.sum()),
                    "unvisited": int(own.sum()),
                    "common": int(paired.sum()),
                    "offset_m": offset,
                    "auc_own_and_pair": scores,
                    "auc82": table,
                    "peaks82_xy_db_per_m": peaks82,
                    "peaks_own_xy_db_per_m": [peak(fields[m], own) for m in METHODS],
                },
            }
        )
    result.sort(key=lambda a: COLUMNS.index(a["statistics"]["key"]))
    assert [r["statistics"]["common"] for r in result] == [87, 83, 84, 84, 83]
    assert [r["statistics"]["unvisited"] for r in result] == [87, 103, 90, 95, 92]
    for method_index, expected in enumerate((5, 2)):
        peaks = [r["statistics"]["peaks82_xy_db_per_m"][method_index] for r in result]
        assert sum(cabinet[y - 1, x - 1] for x, y, _ in peaks) == expected
    upper = result[1]["statistics"]
    for domain, expected_xy, value in [
        ("peaks_own_xy_db_per_m", (8, 2), 25.71),
        ("peaks82_xy_db_per_m", (18, 7), 25.13),
    ]:
        rti, tv = upper[domain]
        assert (
            rti[:2] == [18, 7]
            and tuple(tv[:2]) == expected_xy
            and round(tv[2], 2) == value
        )
    return result, stats


def paper_axes(fig, x, y, w, h):
    width, height = fig.get_size_inches() * 72
    return fig.add_axes([x / width, y / height, w / width, h / height])


def heading(fig, x, y, letter, title, right=None, width=0):
    w, h = fig.get_size_inches() * 72
    fig.text(
        x / w, y / h, letter, color=INK, fontsize=10.1, fontweight="bold", va="center"
    )
    fig.text((x + 13) / w, y / h, title, color=INK, fontsize=7.8, va="center")
    if right:
        fig.text(
            (x + width) / w,
            y / h,
            right,
            color=MUTED,
            fontsize=7.2,
            va="center",
            ha="right",
        )


def save(fig, filename):
    import matplotlib.pyplot as plt

    fig.savefig(OUT / filename, dpi=600, metadata={"CreationDate": None})
    plt.close(fig)


def replay_plate(measured, curves, budgets, receiver):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(252 / 72, 286 / 72))

    def txt(x, y, label, c=INK, s=6.9, align="center", bold=False):
        fig.text(
            x / 252,
            y / 286,
            label,
            ha=align,
            va="center",
            color=c,
            fontsize=s,
            weight="bold" if bold else "normal",
        )

    assert receiver["format"] == "sc16"
    txt(1, 280, "c", s=9.1, align="left", bold=True)
    txt(12, 280, "ANTSDR U200  ·  RX2", s=7.6, align="left", bold=True)
    txt(250, 280, "20 MSPS   /   SC16   /   每段 0.5 s", s=6.95, align="right")
    for x, label in (
        (10, "信道"),
        (71, "接收频带 (MHz)"),
        (151, "增益 (dB)"),
        (195, "前导数"),
        (233, "有效点"),
    ):
        txt(x, 267, label, s=6.85)
    band_ax = paper_axes(fig, 24, 222, 98, 40)
    for j, item in enumerate(receiver["stats"]):
        y = 3 - j
        col = [NAVY, "#456D84", TEAL, RUST][j]
        band_ax.add_patch(
            Rectangle(
                (item["mhz"] - 10, y - 0.36),
                20,
                0.72,
                fc=col,
                alpha=0.17,
                ec=col,
                lw=0.7,
            )
        )
        band_ax.plot([item["mhz"]] * 2, [y - 0.35, y + 0.35], color=col, lw=1.1)
        side = -1 if item["mhz"] > 2445 else 1
        band_ax.text(
            item["mhz"] + side * 12,
            y,
            f"{item['mhz']:.0f}",
            fontsize=6.85,
            ha="left" if side > 0 else "right",
            va="center",
            color=col,
        )
        for x, label in [
            (10, str(item["ch"])),
            (151, f"{item['gain']:.0f}"),
            (195, str(item["detections"])),
            (233, f"{item['points']}/35"),
        ]:
            txt(x, 227 + 10 * y, label, c=col if x == 10 else INK, s=7.1)
        if j < 3:
            fig.add_artist(
                Line2D(
                    [0, 1],
                    [(252 - j * 10) / 286] * 2,
                    transform=fig.transFigure,
                    c=GRID,
                    lw=0.4,
                )
            )
    band_ax.set(
        xlim=(2400, 2475), ylim=(-0.5, 3.5), xticks=[2400, 2425, 2450, 2475], yticks=[]
    )
    band_ax.spines["left"].set_visible(False)
    band_ax.tick_params(labelsize=6.75, pad=1.1)
    txt(249, 215, "35 个测点 × 4 个信道，选用 140 段", s=6.4, align="right")
    names = ("前导频偏分布", "主柜两侧相对功率", "全区留一预测", "柜后留一预测")
    axes = []
    for i, title in enumerate(names):
        x, y = [25, 153][i % 2], [134, 44][i // 2]
        ax = paper_axes(fig, x, y, 93, 56)
        txt(x - 23, y + 65, "defg"[i], s=9.15, bold=True, align="left")
        txt(x - 11, y + 65, title, s=7.4, bold=True, align="left")
        ax.grid(axis="y", lw=0.45, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.05)
        axes.append(ax)
    hist, profile = axes[:2]
    for ch, color in ((1, NAVY), (11, RUST)):
        edges, pct, band, series = measured[ch]
        center = band.center_hz / 1000
        radius = band.half_width_hz / 1000
        hist.stairs(pct, edges, color=color, label=f"信道 {ch}", lw=0.86)
        hist.axvspan(center - radius, center + radius, color=color, alpha=0.15, lw=0)
        hist.text(
            1 if ch == 1 else 35,
            35,
            f"{center:g} kHz",
            ha="center",
            color=color,
            va="center",
            fontsize=6.9,
        )
        for tag, style, marker in [("raw", "--", "s"), ("clean", "-", "o")]:
            for cols, idx in [([16, 17], slice(2)), ([20, 21, 22], slice(2, 5))]:
                profile.plot(
                    cols,
                    series[tag][idx],
                    ls=style,
                    c=color,
                    marker=marker,
                    lw=1.0,
                    ms=2.65 if tag == "raw" else 2.2,
                    mfc="white" if tag == "raw" else color,
                    mew=0.75,
                )
    hist.set(
        xlim=(-62, 53),
        ylim=(0, 39),
        xticks=[-60, -30, 0, 30],
        yticks=[0, 10, 20, 30],
    )
    hist.set_xlabel("频偏 (kHz)", fontsize=7.1, labelpad=0.6)
    hist.set_ylabel("检测占比 (%)", fontsize=7.1, labelpad=0.75)
    hist.legend(
        loc="upper left",
        frameon=False,
        handlelength=1.1,
        handletextpad=0.5,
        borderaxespad=0.35,
        fontsize=6.9,
    )
    profile.axvspan(17.5, 19.5, color="#E7ECF1", zorder=0, lw=0)
    profile.text(18.5, -7.6, "主柜", va="center", ha="center", fontsize=7.4, color=INK)
    profile.set(
        xlim=(15.8, 22.2),
        xticks=range(16, 23),
        ylim=(-20, 4),
        yticks=[-20, -15, -10, -5, 0],
    )
    profile.set_xlabel("测点列号", fontsize=7.1, labelpad=0.6)
    profile.set_ylabel("相对功率 (dB)", fontsize=7.1, labelpad=0.75)
    for ax, region in zip(axes[2:], ("all", "east"), strict=True):
        for tag, style in (("raw", "--"), ("clean", "-")):
            for name, (_, color, mk) in POLICIES.items():
                y = curves[region, name, tag]
                assert min(y) > 3 and max(y) < 6.3
                ax.plot(
                    budgets,
                    y,
                    ls=style,
                    color=color,
                    marker=mk if tag == "clean" else None,
                    mfc="white",
                    ms=3.15,
                    mew=0.85,
                    lw=1.0 if tag == "clean" else 0.85,
                )
        ax.set(xlim=(4.6, 20.4), xticks=budgets, ylim=(3, 6.3), yticks=(3, 4, 5, 6))
        ax.set_xlabel("已选测点数", fontsize=7.1, labelpad=0.6)
        ax.set_ylabel("MAE (dB)", fontsize=7.1, labelpad=0.75)
    legend = [
        Line2D(
            [], [], lw=1, color=c, marker=mk, ms=3.4, mew=0.85, mfc="white", label=label
        )
        for label, c, mk in POLICIES.values()
    ]
    legend.extend(
        Line2D([], [], lw=1.0, c=INK, ls=ls, label=label)
        for ls, label in [("--", "未筛选"), ("-", "频偏筛选后")]
    )
    fig.legend(
        handles=legend,
        loc="center",
        bbox_to_anchor=(0.50, 11 / 286),
        ncol=3,
        frameon=False,
        columnspacing=1.18,
        labelspacing=0.35,
        handlelength=1.42,
        handletextpad=0.48,
        fontsize=7.35,
    )
    save(fig, FILES[0])


def maps_plate(items, tiles):
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    # All fifteen panels use square 0.55 m cells with identical coordinates.
    paper_h = 205
    fig = plt.figure(figsize=(510 / 72, paper_h / 72))
    span = 86.5
    height = span * 12 / 25
    ext = (0.5, 25.5, 0.5, 12.5)
    muted = "#DDE5EC"
    cyan = "#89E0EE"
    green = visual.LAB_REFERENCE
    assert [row["statistics"]["key"] for row in items] == list(COLUMNS)
    for i, label in enumerate(("射线覆盖", "RTI", "Pixel-TV")):
        y = [147, 88, 29][i]
        fig.text(
            7.5 / 510,
            (y + height / 2) / paper_h,
            label,
            color=visual.METHOD_COLORS.get(label, INK),
            fontsize=8.2,
            fontweight="bold",
            rotation=90,
            va="center",
            ha="center",
        )
        for j, row in enumerate(items):
            x = 27 + 91 * j
            ax = paper_axes(fig, x, y, span, height)
            a = row["ap"]
            mask = row["coverage"]
            stats = row["statistics"]
            ax.set_facecolor(muted)
            if i == 0:
                title = MAP_TITLES[j]
                ax.imshow(
                    np.ma.masked_where(~mask, mask),
                    origin="lower",
                    extent=ext,
                    interpolation="nearest",
                    cmap=ListedColormap(["#FFFFFF"]),
                )
                for point in tiles:
                    ax.plot(*zip(a, point), lw=0.38, color=NAVY, alpha=0.62)
            else:
                method = METHODS[i - 1]
                own = stats["auc_own_and_pair"][method][0]
                common = stats["auc82"][i - 1]
                title = f"AUC  {own:.3f} / {common:.3f}"
                grid = row["fields"][method]
                px, py, _ = stats["peaks82_xy_db_per_m"][i - 1]
                ax.plot(
                    px,
                    py,
                    marker="+",
                    ms=4.45,
                    mew=0.95,
                    color=INK,
                    zorder=9,
                    path_effects=[pe.withStroke(linewidth=1.94, foreground="white")],
                )
                image = ax.imshow(
                    np.ma.masked_where(~mask, grid),
                    origin="lower",
                    extent=ext,
                    interpolation="nearest",
                    cmap=visual.ATTENUATION,
                    vmin=0,
                    vmax=visual.LAB_RTI_MAX if i == 1 else visual.DENSITY_MAX,
                )
            heading(
                fig, x, y + height + 7.8, "abcdefghijklmno"[i * len(COLUMNS) + j], title
            )
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.42)
            ax.add_patch(
                Rectangle(
                    (17.5, 2.5),
                    2,
                    8,
                    fill=False,
                    lw=0.64,
                    ec=visual.CABINET,
                    ls=visual.CABINET_DASH,
                    path_effects=[pe.withStroke(linewidth=1.24, foreground="white")],
                    zorder=4,
                )
            )
            ax.scatter(
                *tiles.T, s=4.4, facecolor=cyan, edgecolor="#183C52", lw=0.36, zorder=5
            )
            ax.scatter(
                6,
                5,
                s=27,
                facecolor="none",
                edgecolor=green,
                lw=0.93,
                path_effects=[pe.withStroke(linewidth=1.55, foreground="white")],
                zorder=6,
            )
            if j:
                ax.scatter(
                    *a,
                    **visual.SOURCE_ESTIMATE,
                    s=34,
                    lw=0.48,
                    zorder=7,
                )
            ax.set(
                xlim=ext[:2],
                ylim=ext[2:],
                xticks=[5, 10, 15, 20, 25],
                yticks=[1, 4, 8, 12],
            )
            ax.tick_params(
                pad=1.1,
                labelsize=7.35,
                labelleft=j == 0,
                labelbottom=i == 2,
                left=j == 0,
                bottom=i == 2,
            )
        if i > 0:
            cax = paper_axes(fig, 481.5, y, 5.25, height)
            ticks = [0, 2, 4] if i == 1 else [0, 10, 20]
            cb = fig.colorbar(
                image, cax=cax, ticks=ticks, extend="max" if i == 2 else "neither"
            )
            cb.set_label("dB/m", fontsize=7.5, labelpad=1.5)
            cb.ax.tick_params(labelsize=7.3, pad=1.2, length=1.7)
    legend = [
        Patch(facecolor=muted, edgecolor="#95A4B7", lw=0.45, label="未覆盖区域"),
        Line2D([], [], color=NAVY, lw=0.75, label="源与测点连线"),
        Line2D(
            [],
            [],
            marker="o",
            ms=3.6,
            mfc=cyan,
            mec="#183C52",
            mew=0.5,
            ls="",
            label="实测点",
        ),
        Patch(
            facecolor="none",
            edgecolor=visual.CABINET,
            ls=visual.CABINET_DASH,
            lw=0.9,
            label="主柜",
        ),
        Line2D(
            [],
            [],
            marker="o",
            ms=5.1,
            mew=1.15,
            mec=green,
            mfc="none",
            ls="",
            label="AP-2 参照位置",
        ),
        Line2D(
            [],
            [],
            **visual.legend_marker(visual.SOURCE_ESTIMATE),
            ms=6.9,
            mew=0.5,
            ls="",
            label="估计源位置",
        ),
        Line2D([], [], marker="+", ls="", ms=5, mew=1.1, color=INK, label="共同域峰值"),
    ]
    fig.legend(
        handles=legend,
        loc="center",
        bbox_to_anchor=(0.5, 7 / paper_h),
        ncol=len(legend),
        frameon=False,
        columnspacing=1.55,
        handletextpad=0.4,
        handlelength=1.65,
        fontsize=8.2,
    )
    save(fig, FILES[1])


def export(survey, receiver):
    replay_plate(survey["measured"], survey["curves"], survey["budgets"], receiver)
    maps_plate(survey["items"], survey["tiles"])
    return survey["audit"]


def check_labels(pages, audit):
    """Verify the actual Chinese captions, panel order, and AUC values printed in the PDF."""
    replay, maps = ("".join(page.split()) for page in pages[5:7])
    for text in (
        "前导频偏分布",
        "主柜两侧相对功率",
        "全区留一预测",
        "柜后留一预测",
        "频偏筛选后",
        "已选测点数",
        "MAE",
        *(style[0] for style in POLICIES.values()),
    ):
        assert text in replay, text
    check = audit["replay_check"]
    for number in [check["near_pair_share"], *check["quota_shares"]]:
        assert f"{number:.1%}" in maps, number
    for number in check["mae10"]:
        assert f"{number:.3f}" in maps, number
    for number in (
        check["repeat"],
        check["excess"],
        audit["channel_1"]["row7_difference_db"],
        audit["channel_11"]["row7_difference_db"],
    ):
        assert f"{number:.2f}" in replay, number
    assert f"{check['p'][0]:.5f}" in replay and f"{check['p'][1]:.3f}" in replay
    assert [z["key"] for z in audit["maps"]] == list(COLUMNS)
    for i, z in enumerate(audit["maps"]):
        title = "abcde"[i] + MAP_TITLES[i].replace(" ", "")
        assert title in maps, title
        for j, method in enumerate(METHODS):
            own = z["auc_own_and_pair"][method][0]
            common = z["auc82"][j]
            tag = "fghijklmno"[len(COLUMNS) * j + i]
            pair = f"{tag}AUC{own:.3f}/{common:.3f}"
            assert pair in maps, pair
    assert "、".join(str(z["unvisited"]) for z in audit["maps"]) + "格" in maps
    assert "82个未测格" in maps and "25.71" in maps and "25.13" in maps
    for word in (
        "CFOdistribution",
        "Active-Legacy",
        "Tilecolumn",
        "Common",
        "Unvis.",
        "GivenAP",
        "Measuredtile",
    ):
        assert word not in replay + maps

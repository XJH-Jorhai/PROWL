"""Build the course edition from archived maps and replay matched localization."""

import argparse
import csv
import json
import re
import subprocess
import zipfile
from hashlib import sha256
from pathlib import Path
from statistics import mean

import course_d101_figure as opening
import course_plot_styles as visual
import course_experiment_panels as tests
import course_lab_figures as lab_panels
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import course_rerun_figures as revisions
import course_scene_comparison as comparison
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "outputs/paper_course"
SOURCE = PAPER / "manuscript/course_question.tex"
INDEX = json.loads((ROOT / "experiments/WO06-run-index.json").read_bytes())
REPLAY_INDEX = ROOT / "experiments/course-replay-index.json"
INDEX["runs"]["course_replay"] = json.loads(REPLAY_INDEX.read_bytes())
EXTRA = [
    ROOT / f"experiments/course-{key}-index.json"
    for key in ("motion", "anchor", "diagnosis")
]
for stage, path in zip(
    ("course_motion", "course_anchor", "course_diagnosis"), EXTRA, strict=True
):
    INDEX["runs"][stage] = json.loads(path.read_bytes())
INPUTS = {}
ROWS = {}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def verify(p, h):
    if digest(p) != h:
        raise ValueError(f"changed source {p}")
    INPUTS[p.relative_to(ROOT).as_posix()] = h
    return p


def runfile(stage, filename="metrics.json"):
    r = INDEX["runs"][stage]
    folder = ROOT / r["directory"]
    rec = json.loads(verify(folder / "receipt.json", r["receipt"]).read_bytes())
    if stage == "i":
        assert rec["passed"]
        h = rec["output_hashes"][filename]
    else:
        assert rec["ok"]
        h = rec["outputs"][filename]
    if filename == "input.json":
        assert h == r["input"]
    if filename == "metrics.json":
        assert h == r["metrics"]
    return verify(folder / filename, h)


def read(stage):
    return json.loads(runfile(stage).read_bytes())


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    return lab_panels.load_sources(verify, runfile, read)


def table(filename, rows, breaks=()):
    """Select extrema before rounding. Compare models within each holdout row."""
    ROWS[filename] = []
    out = []
    matrix = np.array(
        [[np.nan if v is None else float(v) for v in row] for _, row in rows]
    )
    if filename == "blocked":
        best = matrix == matrix.min(axis=1, keepdims=True)
    else:
        direction = {"tomography": [1, 1, -1, -1], "cabinet": [-1, 1, 1]}[filename]
        best = (matrix * direction) == np.nanmax(matrix * direction, axis=0)
    for i, (caption, values) in enumerate(rows):
        if i in breaks:
            out.append(r"\midrule")
        if (filename == "tomography" and i >= 2) or (
            filename == "cabinet" and i in (1, 2)
        ):
            caption += r" \ours"
        labels = ["---" if v is None else f"{v:.3f}" for v in values]
        ROWS[filename].append([v for v in labels if v != "---"])
        cells = [
            r"\textbf{" + s + "}" if flag else s
            for flag, s in zip(best[i], labels, strict=True)
        ]
        out.append(" & ".join([caption, *cells]) + r" \\")
    (OUT / (filename + ".tex")).write_text("\n".join(out) + "\n", encoding="utf8")


def audit_routes(t, r, tex):
    """Check each map, all test paths and the reported comparisons against saved arrays."""
    assert sorted(t) == sorted(r) and len(r) == 18
    count = 0
    for key, group in r.items():
        with np.load(runfile("routes", key + ".npz")) as f:
            assert len(group["rows"]) == 11
            for j, row in enumerate(group["rows"]):
                truth = f[f"j{j}_truth"]
                assert j == row["j"] and truth.shape == (97, 2)
                assert np.unique(truth, axis=0).shape[0] == 97
                for method, score in row["scores"].items():
                    delta = f[f"j{j}_{method}"] - truth
                    errors = np.linalg.norm(delta, axis=1)
                    np.testing.assert_allclose(
                        [np.sqrt(np.mean(errors**2)), max(errors)],
                        [score["ate_m"], score["max_m"]],
                        rtol=0,
                        atol=1e-10,
                    )
                    assert (errors > 2).sum() == score["n_over_2m"]
                    count += 1
    keys = [k for k in t if k[0] in "DEF"]
    extra = [q["scores"] for k in keys for q in r[k]["rows"][1:]]
    main = [r[k]["rows"][0]["scores"] for k in keys]
    assert len(extra) == 90 and len(main) == 9
    assert sum(q["act"]["ate_m"] < q["off"]["ate_m"] for q in main) == 9
    assert sum(q["act"]["ate_m"] < q["act_power"]["ate_m"] for q in main) == 3
    assert sum(q["off"]["ate_m"] > 2 for q in extra) == 2
    stress = read("stress")
    assert all(
        stress[k]["equal1"]["used"] == stress[k]["equal2_paired"]["used"] for k in keys
    )
    detail = {
        # Figure 2 and Sec. 4.2-4.3 refer to the same map, on different routes.
        **{
            f"D101_j{j}_{name}_{metric}": r["D101"]["rows"][j]["scores"][name][metric]
            for j, metric in ((0, "ate_m"), (0, "max_m"), (5, "ate_m"))
            for name in ("off", "act_power")
        },
        "added_max_m": max(q["act_power"]["ate_m"] for q in extra),
        "added_diff_m": mean(
            q["off"]["ate_m"] - q["act_power"]["ate_m"] for q in extra
        ),
        "primary_diff_m": mean(q["off"]["ate_m"] - q["act"]["ate_m"] for q in main),
        "added_cov_m": mean(q["cov"]["ate_m"] for q in extra),
        **{
            "primary_" + m: mean(q[m]["ate_m"] for q in main) for m in ("cov", "random")
        },
        **{
            "budget_" + m: mean(stress[k][m]["ate_m"] for k in keys)
            for m in ("equal1", "equal2_paired")
        },
        **{
            "power_" + m: mean(r[k]["rmse"][m] for k in keys)
            for m in ("act", "idw", "distance")
        },
    }
    for k, v in detail.items():
        assert f"{v:.3f}" in tex, (k, v)
    # The F139 share is a descriptive, signed decomposition of the net change.
    gains = {
        k: r[k]["rows"][0]["scores"]["idw"]["ate_m"]
        - r[k]["rows"][0]["scores"]["act_power"]["ate_m"]
        for k in keys
    }
    share = 100 * gains["F139"] / sum(gains.values())
    for token in [
        f"{share:.1f}\\%",
        f"{np.median(list(gains.values())):.3f}",
        *(
            f"{r['F139']['rows'][0]['scores'][m]['ate_m']:.3f}"
            for m in ("idw", "act_power")
        ),
    ]:
        assert token in tex
    detail["idw_to_map_f139_net_share_pct"] = share
    return {"trajectories_checked": count, "comparisons": detail}


def paired_results(routes, by_scene):
    """Paired changes in ATE, always computed before display rounding."""
    with (OUT / "revisit_by_scene.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "场景及路线",
                "里程计（m）",
                "无功率观测（m）",
                "距离模型（m）",
                "IDW（m）",
                "衰减地图（m）",
                "功率加墙（m）",
                "衰减地图较无功率观测改善",
                "衰减地图超过 2 m",
            ]
        )
        for label, values in by_scene:
            writer.writerow([label.replace("--", "–"), *values])
    contrasts = [
        ("里程计", "衰减地图", "odom", "act_power"),
        ("无功率观测", "衰减地图", "off", "act_power"),
        ("距离模型", "衰减地图", "distance", "act_power"),
        ("IDW", "衰减地图", "idw", "act_power"),
        ("无功率观测", "功率加墙", "off", "act"),
        ("衰减地图", "功率加墙", "act_power", "act"),
        ("覆盖选点", "主动选点", "cov", "act"),
        ("随机选点", "主动选点", "random", "act"),
    ]
    trials = [
        (k, row) for k in sorted(routes) if k[0] in "DEF" for row in routes[k]["rows"]
    ]
    cohorts = [
        [row["scores"] for _, row in trials if bool(row["j"]) == extra]
        for extra in (False, True)
    ]
    assert list(map(len, cohorts)) == [9, 90]
    deltas = {}
    with (OUT / "revisit_contrasts.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        names = list(dict.fromkeys(m for _, _, a, b in contrasts for m in (a, b)))
        writer.writerow(
            ["layout_seed", "route_id", *(name + "_ate_m" for name in names)]
        )
        for k, row in trials:
            writer.writerow(
                [k, row["j"], *(row["scores"][name]["ate_m"] for name in names)]
            )
    for ref, name, a, b in contrasts:
        group = deltas[f"{a}_to_{b}"] = {"comparison": [ref, name]}
        for kind, cohort in zip(("preset", "extra"), cohorts):
            delta = np.array([s[a]["ate_m"] - s[b]["ate_m"] for s in cohort])
            group[kind] = {
                "mean_m": float(delta.mean()),
                "median_m": float(np.median(delta)),
                "improved": int((delta > 0).sum()),
                "routes": len(delta),
            }
    return deltas


def aggregate(t, r, survey):
    a = read("arena")
    lab = read("lab")
    cab = read("cabinet")
    rows = []
    pairs = {}
    for rooms, kind, label in [(k, 0, k) for k in "ABCDEF"] + [
        ("ABC", 0, "A--C 预设"),
        ("DEF", 0, "D--F 预设"),
        ("ABC", 1, "A--C 追加"),
        ("DEF", 1, "D--F 追加"),
    ]:
        ids = sorted(k for k in t if k[0] in rooms)
        scores = [
            q["scores"]
            for k in ids
            for q in (r[k]["rows"][1:] if kind else r[k]["rows"][:1])
        ]
        assert len(scores) == len(rooms) * (30 if kind else 3)
        methods = ["odom", "off", "distance", "idw", "act_power", "act"]
        mm = {k: mean(z[k]["ate_m"] for z in scores) for k in methods}
        wins = sum(z["act_power"]["ate_m"] < z["off"]["ate_m"] for z in scores)
        fail = sum(z["act_power"]["ate_m"] > 2 for z in scores)
        rows.append(
            (label, [*mm.values(), f"{wins}/{len(scores)}", f"{fail}/{len(scores)}"])
        )
        pairs[label] = dict(mm, n=len(scores), wins=wins, fail=fail)
    deltas = paired_results(r, rows)
    ids = sorted(k for k in t if k[0] in "DEF")
    for key in t:
        assert (
            t[key]["reference"]["off"]["ate_m"]
            == r[key]["rows"][0]["scores"]["off"]["ate_m"]
        )
        for k1, k2 in (("act_power", "power"), ("act", "wall")):
            assert (
                abs(
                    t[key]["runs"]["act"][k2]["ate_m"]
                    - r[key]["rows"][0]["scores"][k1]["ate_m"]
                )
                < 1e-10
            )
    rows = []
    for key, label in comparison.METHODS.items():
        s = [a[k]["external" if key in ("rti", "ikv") else "models"][key] for k in ids]
        rows.append(
            (
                label,
                [mean(q[b] for q in s) for b in ["auc", "f1", "rmse_db"]]
                + [mean(q["power"]["ate_m"] for q in s)],
            )
        )
    table("tomography", rows, [2])
    rows = []
    for key, label in [
        ("given_ap2", "给定 AP-2"),
        ("blind_prowl_n20", "上包络 $n{=}2$"),
        ("blind_prowl_n15", "上包络 $n{=}1.5$"),
        ("blind_l2_n20", r"$\ell_2$，$n{=}2$"),
        ("blind_l2_n15", r"$\ell_2$，$n{=}1.5$"),
    ]:
        q = survey["stats"][key]
        rows.append((label, [q["offset"] if key != "given_ap2" else None, *q["auc82"]]))
    table("cabinet", rows, [1, 3])
    rows = []
    spec = "blind_prowl_n20"
    for s, label in [
        ("loo", "逐点"),
        ("x", "按列"),
        ("y", "按行"),
        ("time", "按时间"),
        ("east", "整区"),
    ]:
        values = []
        for key in ["IDW", "Distance", "Classic_RTI", "Pixel_TV"]:
            if s == "loo":
                v = survey["loo"][key]
            elif s == "east":
                v = cab["conditions"]["all"]["blocked"]["rows"][spec]["mae_db"][key]
            else:
                v = lab[s]["models"][spec][key]["all_db"]
            values.append(v)
        rows.append((label, values))
    table("blocked", rows, [4])
    return pairs, deltas


def revisit_examples(t, r, groups):
    """Figure 2 uses only the blind single-band trials and matched reruns."""
    examples = []
    for room in "DEF":
        keys = [row["key"] for row in groups[room]]
        assert len(keys) == 3 and set(keys) == {k for k in r if k.startswith(room)}
        with np.load(runfile("bank", room + "0.npz")) as f:
            wall = f["internal_obstacle_mask"]
            ap = f["ap_xyz_m"][:, :2]
        pairs, ap_error = [], []
        for key in keys:
            with (
                np.load(runfile("trials", key + "/act.npz")) as a,
                np.load(runfile("trials", key + "/baseline.npz")) as b,
                np.load(runfile("trials", key + "/test.npz")) as test,
                np.load(runfile("routes", key + ".npz")) as routes,
            ):
                result = t[key]["runs"]["act"]
                assert result["bands"] == 1 and result["sample_n"] == 241
                rmse = float(np.sqrt(np.mean(np.sum((a["ap_hat"] - ap) ** 2, axis=1))))
                np.testing.assert_allclose(
                    rmse, result["ap_rmse_m"], rtol=0, atol=1e-10
                )
                ap_error.append(rmse)
                for name, values in [
                    ("truth", test["truth"]),
                    ("off", b["off"]),
                    ("act_power", a["power"]),
                ]:
                    np.testing.assert_array_equal(values, routes[f"j0_{name}"])
                if key == keys[0]:
                    tracks = (test["truth"], b["off"], a["power"])
                    # Figure 3 has different AP priors and exploration paths.
                    with np.load(runfile("trials", key + "/known2.npz")) as known:
                        assert not np.array_equal(a["path"], known["path"])
                for j, row in enumerate(r[key]["rows"]):
                    assert j == row["j"]
                    truth = routes[f"j{j}_truth"]
                    pair = {"scene": room, "layout_seed": key, "route_id": j}
                    for name in ("off", "act_power"):
                        delta = routes[f"j{j}_{name}"] - truth
                        ate = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
                        np.testing.assert_allclose(
                            ate, row["scores"][name]["ate_m"], atol=1e-10, rtol=0
                        )
                        pair[name + "_ate_m"] = ate
                    pairs.append(pair)
        # Keep the three configured seeds in order. Sort only the extra routes.
        preset = [p for p in pairs if p["route_id"] == 0]
        extra = sorted(
            (p for p in pairs if p["route_id"] > 0), key=lambda p: p["off_ate_m"]
        )
        assert len(preset) == 3 and len(extra) == 30
        examples.append(
            {
                "room": room,
                "key": keys[0],
                "wall": wall,
                "tracks": tracks,
                "ap_rmse_m": mean(ap_error),
                "pairs": preset + extra,
                "improved": sum(p["act_power_ate_m"] < p["off_ate_m"] for p in extra),
            }
        )
    return examples


def plot_revisits(examples):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D

    navy, teal, off_color = (visual.POSITION[k].color for k in ("truth", "old", "off"))
    dims = (516, 271)
    fig = plt.figure(figsize=(dims[0] / 72, dims[1] / 72))

    def panel(x, y, w, h):
        return fig.add_axes([x / dims[0], y / dims[1], w / dims[0], h / dims[1]])

    for i, row in enumerate(examples):
        # All three plans share the same metres-to-points scale on both axes.
        w = row["wall"].shape[1] * 0.25
        x = [28.0, 189.0, 350.0][i]
        width = w * 11.35
        plan = panel(x, 122, width, 113.5)
        plan.imshow(
            row["wall"],
            cmap=ListedColormap(["white", "#CAD3DE"]),
            extent=[0, w, 0, 10],
            interpolation="nearest",
            origin="lower",
        )
        plan.set(xlim=(0, w), ylim=(0, 10), xticks=[0, 4, 8, w], yticks=[0, 5, 10])
        plan.spines[["top", "right"]].set_visible(True)
        if i == 0:
            plan.set_ylabel("$y$ (m)", labelpad=2)
        plan.set_xlabel("$x$ (m)", labelpad=0)
        truth, off, on = row["tracks"]
        for track, key in ((truth, "truth"), (off, "off"), (on, "old")):
            color = visual.POSITION[key].color
            plan.plot(
                *track.T, **visual.line_style(key), lw=1.15 if key == "truth" else 1.0
            )
            plan.scatter(
                *track[-1],
                s=13,
                marker="s",
                color=color,
                edgecolors="white",
                lw=0.4,
                zorder=4,
            )
        plan.scatter(
            *truth[0], s=16, c=navy, marker="o", edgecolors="white", lw=0.4, zorder=5
        )
        top = row["pairs"][0]
        plan.text(
            0,
            1.065,
            f"{'abc'[i]}  {tests.NAMES[row['room']]}",
            transform=plan.transAxes,
            va="center",
            fontsize=8.25,
            fontweight="bold",
            color=navy,
        )
        for right, text, color in [
            (60, "ATE (m)", navy),
            (37, f"{top['off_ate_m']:.3f}", off_color),
            (25, "→", navy),
            (0, f"{top['act_power_ate_m']:.3f}", teal),
        ]:
            plan.text(
                1 - right / width,
                1.065,
                text,
                transform=plan.transAxes,
                ha="right",
                va="center",
                color=color,
                fontsize=7.25,
            )

        plot = panel(x, 14, width, 78.5)
        # A single x-coordinate per matched pair; leave a gap between cohorts.
        xx = np.r_[np.arange(3), np.arange(4, 34)]
        ate_off = [p["off_ate_m"] for p in row["pairs"]]
        ate_power = [p["act_power_ate_m"] for p in row["pairs"]]
        assert 0 <= min(*ate_off, *ate_power) and max(*ate_off, *ate_power) <= 4.05
        plot.set(xlim=(-1, 34), ylim=(0, 4.10), yticks=[0, 1, 2, 3, 4])
        plot.set_xticks([1, 18.5], ["预设", f"追加路线（{row['improved']}/30 条改善）"])
        plot.tick_params(axis="x", length=0, pad=3, labelsize=7.4)
        plot.text(
            0,
            1.075,
            "def"[i],
            va="center",
            transform=plot.transAxes,
            fontsize=8.25,
            weight="bold",
            color=navy,
        )
        if i == 0:
            plot.set_ylabel("ATE (m)", labelpad=2)
        plot.axvline(3, color="#CBD4DD", lw=0.65)
        for v in (1, 3, 4):
            plot.axhline(v, color="#E0E6ED", lw=0.43, zorder=0)
        plot.axhline(2, color="#8594A6", ls=(0, (3, 2)), lw=0.65, zorder=0)
        plot.vlines(xx, ate_off, ate_power, colors="#8E9EAE", linewidths=0.8, zorder=1)
        plot.scatter(
            xx,
            ate_off,
            s=8.1,
            facecolors="white",
            edgecolors=off_color,
            lw=0.8,
            marker="o",
            zorder=2,
        )
        plot.scatter(
            xx,
            ate_power,
            s=8.4,
            color=teal,
            edgecolors="white",
            lw=0.25,
            marker="D",
            zorder=3,
        )
        # Identify the worst added route in each scene without dropping outliers.
        worst = 3 + int(np.argmax(ate_power[3:]))
        dx = 4 if xx[worst] < 25 else -4
        plot.annotate(
            f"{ate_power[worst]:.3f}",
            (xx[worst], ate_power[worst]),
            xytext=(dx, 0),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            va="center",
            color=teal,
            fontsize=7.15,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25},
        )
    fig.legend(
        handles=[
            Line2D([], [], lw=1.2, **visual.line_style("truth")),
            Line2D(
                [],
                [],
                lw=1.0,
                **visual.line_style("off"),
                marker="o",
                ms=3.5,
                mfc="white",
            ),
            Line2D([], [], lw=1.05, **visual.line_style("old"), marker="D", ms=3.15),
            Line2D([], [], marker="o", ms=3.7, color=navy, ls="", label="起点"),
            Line2D([], [], marker="s", ms=3.5, color=navy, ls="", label="终点"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.51, 0.998),
        borderaxespad=0,
        frameon=False,
        ncol=5,
        handletextpad=0.45,
        columnspacing=1.8,
        fontsize=8.0,
    )
    fig.savefig(OUT / "irregular_routes.pdf", dpi=600, metadata={"CreationDate": None})
    plt.close(fig)


def figures(t, r, replay, survey):
    import matplotlib as mpl

    mpl.use("Agg")
    

    import os
    font = os.getenv("PROWL_FONT", "Microsoft YaHei" if sys.platform == "win32" else "Noto Sans CJK SC")
    mpl.rcParams.update(
        {
            "font.family": font,
            "font.size": 7.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8998aa",
            "axes.linewidth": 0.55,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.pad": 1.7,
            "ytick.major.pad": 1.7,
            "axes.labelcolor": "#243247",
            "text.color": "#243247",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "lines.solid_capstyle": "round",
        }
    )
    groups = comparison.gather(INDEX, verify, read, runfile, replay)
    examples = revisit_examples(t, r, groups)
    plot_revisits(examples)
    control = tests.export(groups, read, runfile)
    wide = read("wide")["C"]
    assert wide["present"] == 9806 and wide["errors"]["ideal_320"]["high"] == 2396
    if replay:
        with (OUT / "revisit_pairs.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(examples[0]["pairs"][0]))
            writer.writeheader()
            for row in examples:
                writer.writerows(row["pairs"])
    summary = {
        z["room"]: {
            "example": z["key"],
            "ap_rmse_m": z["ap_rmse_m"],
            "improved_extra": z["improved"],
            "paired_routes": len(z["pairs"]),
            "max_extra_power_ate_m": max(p["act_power_ate_m"] for p in z["pairs"][3:]),
        }
        for z in examples
    }
    return (
        comparison.export_comparison(groups, replay),
        summary,
        control,
        lab_panels.export(survey, control["lab"]),
        revisions.export(groups, read, runfile),
        opening.export(INDEX, verify, runfile, read, t, r),
    )



if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O")
    import course_guard_report as guard
    guard.build()
    assert (OUT/'guard.tex').read_bytes()==(ROOT/'tables/guard.tex').read_bytes()
    survey=prepare()
    t,r=read('trials'),read('routes')
    aggregate(t,r,survey)
    for key in ROWS:
        f=key+'.tex'
        assert (OUT/f).read_text(encoding='utf8')==(ROOT/'tables'/f).read_text(encoding='utf8'),f
    figures(t,r,True,survey)
    print("Tables and numerical figures rebuilt in",OUT)

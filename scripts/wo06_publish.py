"""WO-06 audit and machine-readable supplements. No resampling of old metrics."""

import csv
import json

import numpy as np
from run_wo06 import OUT, check_inputs
from wo06_comparison import check
from wo06_evidence import HOME, PLAN, ROOT, cli, evidence, save, sha, verified
from wo06_trials import CFG, FlightGraph, load, orig

DIR = {
    k: HOME
    / ("wo06_" + k)
    / ("attempt2" if k in {"arena", "comparison"} else "attempt1")
    for k in (
        "bank",
        "arena",
        "trials",
        "routes",
        "stress",
        "comparison",
        "lab",
        "cabinet",
        "wide",
        "wide_maps",
        "stable",
    )
}
DIR["wide_repeat"] = HOME / "wo06_wide/attempt2"


def read(p):
    return json.loads(p.read_bytes())


def file(dest, name, rows):
    assert rows
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (dest / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def registry():
    files, _ = check()
    book = {}
    for k, p in list(DIR.items()) + [(k, OUT / (k + "1")) for k in "fghi"]:
        if len(k) > 1:
            verified(p)
        record = read(p / "input.json")
        check_inputs(record)
        ref = p.relative_to(ROOT).as_posix()
        book[k] = {
            "directory": ref,
            "commit": record["commit"],
            "input": sha(p / "input.json"),
            "metrics": sha(p / "metrics.json"),
            "receipt": sha(p / "receipt.json"),
        }
    return files, book


def failed(stage, reason):
    source = HOME / ("wo06_" + stage) / "attempt1/input.json"
    return (
        [{"stage": stage + "/attempt1", "input": sha(source), "reason": reason}]
        if source.exists()
        else []
    )


def check_result(track, truth, m):
    dist = np.linalg.norm(track - truth, axis=1)
    assert len(dist) == 97 and np.isfinite(dist).all()
    assert abs(np.sqrt(np.mean(dist**2)) - m["ate_m"]) < 1e-8
    assert abs(dist.max() - m["max_m"]) < 1e-8 and int(sum(dist > 2)) == m["n_over_2m"]


def audit(d, old):
    e = read(old["wo03e"])
    f = read(old["wo03f"])
    names = {f"{k}{s}" for k, v in PLAN["seeds"].items() for s in v}
    assert len(names) == 18 and all(
        set(d[k]) == names for k in ("trials", "routes", "arena", "stress")
    )
    for k, ss in PLAN["seeds"].items():
        data = load(k)
        graph = FlightGraph(data[0]["free_space_mask"], CFG["step_m"])
        free = graph.free
        for j, s in enumerate(ss):
            name = f"{k}{s}"
            folder = DIR["trials"] / name
            with np.load(folder / "test.npz") as z:
                truth = z["truth"]
                assert len(np.unique(z["test"], axis=0)) == 97
                assert not graph.collisions(list(map(tuple, z["test"])))
                np.testing.assert_allclose(truth, graph.xy(z["test"]))
            t = d["trials"][name]
            assert len(t["runs"]) == 13
            mask = np.ones_like(free)
            mask[[0, -1], :] = mask[:, [0, -1]] = False
            paths = {}
            for key, m in t["runs"].items():
                with np.load(folder / f"{key}.npz") as a:
                    path = a["path"]
                    assert path.shape == (481, 2) and not graph.collisions(
                        list(map(tuple, path))
                    )
                    assert (
                        len(a["samples"])
                        == m["sample_n"]
                        == (240 // m["bands"] if key.startswith("equal") else 241)
                    )
                    paths[key] = path
                    mask[tuple(path.T)] = False
                    for col in ("wall", "power", "shift"):
                        check_result(a[col], truth, m[col])
            for key in ("plain", "act_known", "act_dual", "equal1", "equal2"):
                np.testing.assert_array_equal(paths["act"], paths[key])
            np.testing.assert_array_equal(paths["known"], paths["known_blind"])
            with np.load(folder / "baseline.npz") as a:
                np.testing.assert_array_equal(mask, a["mask"])
                for method, m in t["reference"].items():
                    check_result(a[method], truth, m)
            w = data[0]["internal_obstacle_mask"][mask]
            power = data[0]["rssi_dbm"][:, mask & free].T
            assert w.sum() == t["wall_n"]
            for key, m in t["runs"].items():
                with np.load(folder / f"{key}.npz") as a:
                    score = a["sigma"].reshape(-1, *free.shape).mean(0)[mask]
                    u = np.sort(score[~w])
                    auc = (
                        np.searchsorted(u, score[w], side="left")
                        + np.searchsorted(u, score[w], side="right")
                    ).mean() / (2 * len(u))
                    assert abs(auc - m["auc"]) < 1e-8
                    assert (
                        abs(
                            np.sqrt(
                                np.mean(
                                    (
                                        power
                                        - a["prediction"][mask & free, : power.shape[1]]
                                    )
                                    ** 2
                                )
                            )
                            - m["rmse_low_db"]
                        )
                        < 1e-5
                    )
            if k in "ABC":
                sname = orig.NAMES["ABC".index(k)]
                ref = e["scenes"][sname]["trials"][j]
                assert s == ref["seed"]
                for key, method in zip(
                    ("known", "known2", "act", "dual"), orig.KEYS, strict=True
                ):
                    np.testing.assert_array_equal(
                        paths[key], ref["runs"][method]["path"]
                    )
                assert (
                    d["arena"][name]["identity"]
                    == f["scenes"][sname]["trials"][j]["input_sha256"]
                )
            with np.load(DIR["routes"] / f"{name}.npz") as a:
                for row in d["routes"][name]["rows"]:
                    prefix = "j" + str(row["j"]) + "_"
                    for key, m in row["scores"].items():
                        check_result(a[prefix + key], a[prefix + "truth"], m)
            with np.load(DIR["stress"] / f"{name}.npz") as a:
                for key, m in d["stress"][name].items():
                    check_result(a[key], truth, m)
            with np.load(DIR["arena"] / f"{name}.npz") as a:
                models = d["arena"][name]["models"]
                assert len(models) == 11
                for method, m in models.items():
                    for field in ("wall", "power", "shift", "low_wall", "low_power"):
                        check_result(a[method + "_" + field], truth, m[field])
    for split in ("x", "y", "time"):
        assert sorted(h for v in d["lab"][split]["folds"] for h in v["test"]) == list(
            range(35)
        )
        for b in d["lab"][split]["folds"]:
            assert len(b["train"]) == 28 and not set(b["train"]) & set(b["test"])
            assert b["pairs"] == 378
            for k, r in b["rows"].items():
                for method, pred in r["pred"].items():
                    stored = d["lab"][split]["models"][k][method]["by_tile"]
                    np.testing.assert_allclose(
                        np.abs(np.array(pred) - b["observed"]),
                        np.array(stored)[b["test"]],
                    )
    assert len(d["stable"]["trials"]) == 9
    for name, record in d["stable"]["trials"].items():
        roots = [DIR["stable"] / folder for folder in ("rep1", "rep2")]
        same = read(roots[0] / f"{name}.json") == read(roots[1] / f"{name}.json")
        assert same == record["metrics_equal"]
        with (
            np.load(roots[0] / f"{name}.npz") as a,
            np.load(roots[1] / f"{name}.npz") as b,
        ):
            assert set(a.files) == set(b.files) == set(record["max_abs"])
            for key in a.files:
                assert float(abs(a[key] - b[key]).max()) == record["max_abs"][key]
    assert len(d["comparison"]["rows"]) == 369
    assert len(d["bank"]) == 6
    assert all(len(r["trials"]) == 3 for r in d["wide_maps"].values())


def slim(d):
    return {k: v for k, v in d.items() if not isinstance(v, (dict, list))}


def tables(dest, d):
    rows = {}
    out = []
    for name, r in d["trials"].items():
        for key, m in r["runs"].items():
            for readout in ("wall", "power", "shift", "low_wall", "low_power"):
                if readout in m:
                    out.append(
                        dict(
                            track=name,
                            method=key,
                            readout=readout,
                            **slim(m),
                            **m[readout],
                        )
                    )
        for key, m in r["reference"].items():
            out.append(dict(track=name, method=key, readout="reference", **m))
    rows["navigation"] = file(dest, "navigation", out)
    rows["routes"] = file(
        dest,
        "routes",
        [
            dict(track=k, route=t["j"], seed=t["seed"], method=m, **a)
            for k, v in d["routes"].items()
            for t in v["rows"]
            for m, a in t["scores"].items()
        ],
    )
    rows["stress"] = file(
        dest,
        "stress",
        [
            dict(track=k, method=m, **q)
            for k, v in d["stress"].items()
            for m, q in v.items()
        ],
    )
    out = []
    for name, r in d["arena"].items():
        for method, entry in (r["models"] | r["external"]).items():
            for readout in ("wall", "power", "shift", "low_wall", "low_power"):
                if readout in entry:
                    out.append(
                        dict(
                            track=name,
                            method=method,
                            readout=readout,
                            **slim(entry),
                            **entry[readout],
                        )
                    )
    rows["arena"] = file(dest, "arena", out)
    rows["deviations"] = file(
        dest,
        "deviations",
        [
            {
                "stage": r["k"],
                "track": r["room"] + str(r["seed"]),
                "kind": r["kind"],
                "method": r["key"],
                "metric": m,
                "old": a,
                "new": r["new"][m],
                "abs_delta": abs(a - r["new"][m]),
                "changed3": m in r["changes"],
            }
            for r in d["comparison"]["rows"]
            for m, a in r["old"].items()
        ],
    )
    rows["wide_maps"] = file(
        dest,
        "wide_maps",
        [
            dict(track=k + seed, run=run, model=model, **q)
            for k, r in d["wide_maps"].items()
            for seed, t in r["trials"].items()
            for run, c in t.items()
            for model, q in c.items()
        ],
    )
    rows["wide_links"] = file(
        dest,
        "wide_links",
        [
            dict(room=k, run=run, total=v["n"], present=v["present"], **q)
            for k, v in d["wide"].items()
            for run, q in v["errors"].items()
        ],
    )
    out = []
    for split in ("x", "y", "time"):
        for group in ("models", "replay"):
            for key, methods in d["lab"][split][group].items():
                for m, r in methods.items():
                    out.append(
                        dict(split=split, group=group, setting=key, method=m, **slim(r))
                    )
    rows["blocks"] = file(dest, "blocks", out)
    rows["cabinet"] = file(
        dest,
        "cabinet",
        [
            dict(
                view=k,
                setting=method,
                **slim(row),
                **q["mae_db"],
                **{
                    z + "_auc": row["models"][method][z]["auc"]
                    for z in ("Classic_RTI", "Pixel_TV")
                },
            )
            for k, row in d["cabinet"]["conditions"].items()
            for method, q in row["blocked"]["rows"].items()
        ],
    )
    out = []
    for j in (1, 2):
        for key in d["stable"]["trials"]:
            record = read(DIR["stable"] / f"rep{j}" / (key + ".json"))
            for m, entry in record["scores"].items():
                out.append(dict(track=key, rep=j, method=m, **entry))
    rows["stable"] = file(dest, "stable", out)
    paired = []
    for name, trial in d["trials"].items():
        runs = trial["runs"]
        held = d["routes"][name]["rows"][1:]
        base = trial["reference"]["off"]["ate_m"]
        active = runs["act"]["wall"]["ate_m"]
        models = d["arena"][name]["models"]
        record = {
            "track": name,
            "sample": "development" if name[0] in "ABC" else "new_layout",
            "mask_n": trial["n"],
            "mask_walls": trial["wall_n"],
            "mask_flyable": trial["free_n"],
            "odom_m": trial["reference"]["odom"]["ate_m"],
            "off_m": base,
            "power_m": runs["act"]["power"]["ate_m"],
            "act_m": active,
            "gain_m": base - active,
            "cov_m": runs["cov"]["wall"]["ate_m"],
            "random_m": runs["random"]["wall"]["ate_m"],
            "cov_minus_act_m": runs["cov"]["wall"]["ate_m"] - active,
            "n_over_2m": runs["act"]["wall"]["n_over_2m"],
            "max_m": runs["act"]["wall"]["max_m"],
            "shared_path": runs["act"]["shared_path"],
            "shared_samples": runs["act"]["shared_samples"],
            "auc_first": models["first"]["auc"],
            "auc_revised": models["pnp_prior"]["auc"],
            "rmse_first_db": models["first"]["rmse_db"],
            "rmse_revised_db": models["pnp_prior"]["rmse_db"],
        }
        for control in held[0]["scores"]:
            record["extra_" + control + "_m"] = float(
                np.mean([t["scores"][control]["ate_m"] for t in held])
            )
        paired.append(record)
    rows["paired"] = file(dest, "paired", paired)
    return rows


def chart(dest, d):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import PercentFormatter

    font = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc").get_name()
    mpl.rcParams.update(
        {
            "font.family": font,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.7,
            "axes.labelcolor": "#1F2937",
            "text.color": "#1F2937",
            "xtick.color": "#344155",
            "ytick.color": "#344155",
            "svg.hashsalt": "wo06",
            "svg.fonttype": "path",
            "axes.unicode_minus": False,
        }
    )
    blue, orange, teal, gray = "#1B365D", "#B45629", "#1D7874", "#66798D"
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(13.4, 4.35), gridspec_kw={"width_ratios": [1, 1.05, 1]}
    )
    fig.subplots_adjust(left=0.064, bottom=0.18, right=0.974, top=0.817, wspace=0.365)
    for ax, title in zip(
        [a, b, c],
        ["a   预设路线的定位误差", "b   更换重访路线后的误差分布", "c   同轨双频成像"],
    ):
        ax.set_title(title, loc="left", pad=33, weight="bold", fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.55, color="#DDE5ED")
        ax.tick_params(length=3, width=0.65)
    keys = sorted(k for k in d["trials"] if k[0] in "DEF")
    for ax, label in [
        (a, "每种策略 9 条路线，单频盲估"),
        (b, "同一组地图，每图追加 10 条路线"),
        (c, "给定源坐标，按每条航迹的未访格评分"),
    ]:
        ax.text(0, 1.045, label, transform=ax.transAxes, color=gray, fontsize=9)

    def pair(ax, left, right, colors, labels):
        y = np.arange(len(keys))[::-1]
        # Separate nearly coincident symbols without changing either x coordinate.
        shift = 0.18 * (
            np.abs(np.subtract(left, right)) < 0.036 * np.ptp(ax.get_xlim())
        )
        for v1, v2, h, delta in zip(left, right, y, shift):
            ax.plot([v1, v2], [h + delta, h - delta], lw=1.4, color="#B3C0CF")
        for v, s, mk, t, pos in zip(
            [left, right], colors, ["o", "D"], labels, [y + shift, y - shift]
        ):
            ax.scatter(
                v,
                pos,
                s=31,
                c=s,
                label=t,
                marker=mk,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
        ax.set_yticks(y, keys)
        ax.set_ylim(-0.65, 8.65)
        ax.hlines(
            [2.5, 5.5], *ax.get_xlim(), colors="#D4DEE8", linestyles="dashed", lw=0.7
        )
        ax.legend(
            loc="upper center",
            ncol=2,
            bbox_to_anchor=(0.5, -0.195),
            frameon=False,
            fontsize=9,
        )

    a.set_xlim(0, 2.1)
    a.set_xticks([0, 0.5, 1, 1.5, 2])
    pair(
        a,
        *[
            [d["trials"][k]["runs"][m]["wall"]["ate_m"] for k in keys]
            for m in ("act", "cov")
        ],
        [teal, orange],
        ["主动选点", "距离覆盖"],
    )
    a.set_xlabel("整轨位置 RMSE (m)")
    colors = [gray, orange, teal, blue]
    for m, label, color, ls in zip(
        ["off", "cov", "act", "act_power"],
        ["关闭无线", "覆盖加墙", "主动加墙", "主动仅功率"],
        colors,
        [":", "--", "-", "-."],
    ):
        x = sorted(
            t["scores"][m]["ate_m"] for k in keys for t in d["routes"][k]["rows"][1:]
        )
        b.step(
            x,
            np.arange(1, 91) / 90,
            where="post",
            color=color,
            ls=ls,
            lw=1.55,
            label=label,
        )
    b.set_ylim(0, 1.02)
    b.set_xscale("log")
    b.set_xticks(
        [0.1, 0.25, 0.5, 1, 2, 5, 10], ["0.1", "0.25", "0.5", "1", "2", "5", "10"]
    )
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="lower right", fontsize=8.7, frameon=False, handlelength=2.6)
    b.set_xlabel("整轨位置 RMSE (m，对数轴)")
    b.set_ylabel("累计路线占比")
    c.set_xlim(0.52, 1)
    c.set_xticks([0.55, 0.65, 0.75, 0.85, 0.95])
    pair(
        c,
        *[
            [d["arena"][k]["models"][m]["auc"] for k in keys]
            for m in ("first", "pnp_prior")
        ],
        [blue, orange],
        ["首轮 PnP", "修订 PnP"],
    )
    c.set_xlabel("未访格 AUC")
    fig.savefig(dest / "paired.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(
        dest / "paired.svg",
        bbox_inches="tight",
        pad_inches=0.12,
        metadata={"Date": None},
    )
    plt.close(fig)


def main():
    parser = cli()
    parser.set_defaults(attempt=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files, runbook = registry()
    d = {k: read(p / "metrics.json") for k, p in DIR.items()}
    audit(d, files)
    print(
        "Audited all input and output digests, reconstructed trajectories and scoring masks."
    )
    if args.check:
        dest = verified(HOME / "wo06_release" / f"attempt{args.attempt}")
        check_inputs(read(dest / "input.json"))
        assert read(dest / "run_index.json")["runs"] == runbook
        print("Verified", dest)
        return
    sources = [ROOT / "scripts/wo06_comparison.py", ROOT / "scripts/wo06_trials.py"]
    sources += [
        p / f
        for p in DIR.values()
        for f in ("input.json", "receipt.json", "metrics.json")
    ]
    with evidence("release", args.attempt, sources) as dest:
        counts = tables(dest, d)
        chart(dest, d)
        index = {
            "runs": runbook,
            "report_rows": counts,
            "original_metrics": {k: sha(f) for k, f in files.items()},
            "exceptions": failed(
                "comparison",
                "No arrays in IkV readback. Report generation failed. Superseded by attempt2.",
            )
            + failed(
                "arena",
                "Stopped before first output after local diagnostic found an invalid vector-to-float conversion in IkV reporting. Superseded by attempt2.",
            ),
        }
        save(dest / "run_index.json", index)
        print(counts)


if __name__ == "__main__":
    main()

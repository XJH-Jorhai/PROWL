"""Reproduce WO-04b3 and the WO-04b2 numerical control from the frozen CSV/JSON bundle, without accessing the radio.

Run python scripts/run_wo04b2_real_lab.py from the repo with NumPy, SciPy and
Matplotlib. Raw IQ verification is disabled for the public copy.
The WO-04b2 replay figure is preserved. Its original generator is replay_figure().
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import patheffects
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prowl_tomo import real_lab_eval as ev
from prowl_tomo.lab_geometry import LabGeometry

MANIFEST = ROOT / "data/manifests/u200_lab_35tiles_v1.json"
OUT = ROOT / "outputs/experiments/wo04b2_u200_real_lab"
FIG = OUT / "figures"
CFO_FIG = "fig_wo04b2_cfo_and_replay.png"
MAP_FIG = "fig_wo04b2_cabinet_tomography.png"
CHANNELS = (1, 11)
AP = {1: "AP-2", 11: "AP-1"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(verify):
    meta = read(MANIFEST)
    src = ROOT / meta["analysis_dir"]
    for name, digest in meta["sources"].items():
        if sha(src / name) != digest:
            raise ValueError(f"frozen file mismatch: {name}")
    geom = ROOT / meta["geometry"]
    if sha(geom) != meta["geometry_sha256"]:
        raise ValueError("geometry mismatch")
    lab = LabGeometry(geom)
    if (lab.rows, lab.cols) != ev.SHAPE or lab.size != ev.STEP:
        raise ValueError("grid mismatch")
    snapshot = read(src / "measurements.json")
    if verify:
        raise RuntimeError("Raw IQ is not distributed. Use load(False).")
    points = csv_rows(src / "gemini/points.csv")
    frames = {i: [] for i in range(1, 141)}
    for f in csv_rows(src / "gemini/frames.csv"):
        frames[int(f["segment"])].append([float(f["cfo_hz"]), float(f["rel_db"])])
    values = {}
    for rec, row, p in zip(meta["records"], snapshot["recordings"], points, strict=True):
        i = rec["segment"]
        tile, ch = tuple(rec["tile"]), rec["ch"]
        if (i, *tile, ch) != tuple(int(p[k]) for k in ("segment", "ix", "iy", "ch")):
            raise ValueError("segment registration")
        if row["sha256"] != rec["sha256"] or not np.allclose(lab.center(tile), row["xy_m"]):
            raise ValueError("capture metadata mismatch")
        f = np.array(frames[i]).reshape(-1, 2)
        if len(f) != row["frames"] or not np.isfinite(f).all() or row["clip_fraction"]:
            raise ValueError("frame quality")
        if len(f) and abs(ev.reduce_frames(f) - float(p["rel_db"])) > 2e-6:
            raise ValueError("aggregate power")
        values[tile, ch] = f
    tiles = [t for t, ch in values if ch == 1]
    if len(tiles) != 35 or len(values) != 140 or sum(map(len, values.values())) != 3259:
        raise ValueError("incomplete data")
    xy = np.array([lab.center(t) for t in tiles])
    channels = {ch: [values[t, ch] for t in tiles] for ch in CHANNELS}
    prior = next(q for q in read(src / "repeat_frames.json") if q["channel"] == 1)
    if prior["tile"] != [10, 2]:
        raise ValueError("repeat location")
    old = np.array(prior["frame_cfo_khz_and_rel_db"]) * [1000., 1.]
    history = next(q for q in snapshot["history"] if q["tile_xy"] == [10, 2] and q["channel"] == 1)
    if history["sha256"] != meta["history_10_2_ch1_sha256"] or history["frames"] != len(old):
        raise ValueError("history digest or length mismatch")
    old_power = history["rx_power_dbfs"] - history["gain_db"]
    return lab, np.array(tiles), xy, channels, old, old_power


def analyze(lab, tiles, xy, frames, old, old_power):
    aps = {k: np.array(lab.center(v)) for k, v in lab.aps.items()}
    bands, power, stats, shadow = {}, {}, {}, {}
    for ch in CHANNELS:
        group = frames[ch]
        pooled = np.vstack(group)
        band = ev.dominant(pooled[:, 0])
        bands[ch] = band
        stats[ch] = ev.describe(pooled, band)
        stats[ch]["kept_per_tile"] = [int(band.accepts(f[:, 0]).sum()) for f in group]
        shadow[ch], power[ch] = {}, {}
        for view, window in (("raw", None), ("clean", band)):
            y = [ev.reduce_frames(f, window) for f in group]
            power[ch][view] = y
            shadow[ch][view] = {k: ev.shadow(tiles, xy, y, ap) for k, ap in aps.items()}
    now = frames[1][tiles.tolist().index([10, 2])]
    rep = {}
    for name, f in (("history", old), ("current", now)):
        rep[name] = dict(**ev.describe(f, bands[1]), frames_hz_db=f)
    # The historical frame table was rounded to 0.01 dB. Preserve the original
    # unrounded session median for the before-filter comparison.
    rep["history"]["rounded_frames_median_db"] = rep["history"]["raw_db"]
    rep["history"]["raw_db"] = old_power
    for key in ["raw_db", "selected_db"]:
        rep["jump_"+key] = rep["current"][key] - rep["history"][key]
    replay = {}
    for tag, ids in (("35", np.arange(len(xy))),
                     ("33", np.flatnonzero(~((tiles[:, 0] == 6) & np.isin(tiles[:, 1], [6, 7]))))):
        replay[tag] = {}
        for view in ("raw", "clean"):
            print(f"LOO: {tag} {view}", flush=True)
            replay[tag][view] = ev.replay(tiles[ids], xy[ids], [frames[1][i] for i in ids], view == "clean")
    ref = replay["35"]["raw"]["budgets"]["10"]
    check = [shadow[1]["raw"]["AP-2"]["row7_drop_db"], ref["Active-Legacy"]["all"], ref["Random"]["all"]]
    if np.max(abs(np.subtract(check, [12.88, 4.21, 4.61]))) >= .02:
        raise ValueError(f"baseline mismatch {check}")
    cells = [(col+1, row+1) for row, col in np.ndindex(ev.SHAPE)]
    masks = {a.name: np.array([a.contains(t) for t in cells]) for a in lab.obstacles}
    print("Joint tomography and location-blocked refits", flush=True)
    tomo = ev.tomography(tiles, xy, [aps[AP[ch]] for ch in CHANNELS], [frames[ch] for ch in CHANNELS],
                         masks["cabinet_center_vertical"], masks["cabinet_south"] | masks["cabinet_north"])
    single = ev.ch1_tomography(tiles, xy, aps["AP-2"], frames[1], masks["cabinet_center_vertical"],
                               masks["cabinet_south"] | masks["cabinet_north"])
    if bands[1] != ev.CH1_BAND or single["full"]["n_links"] != 35:
        raise ValueError("frozen gate mismatch")
    for model in (single, tomo):
        if any(s["measured_max_abs"] != 0 for s in model["scores"].values()):
            raise ValueError("air constraint")
    blind = {}
    for ch in CHANNELS:
        rows = []
        for view in ("raw", "clean"):
            for n in (1.5, 2.0):
                for loss in ("L2", "PROWL"):
                    fit = ev.blind_ap(xy, power[ch][view], n, loss)
                    # Only score after the blind estimate is frozen. No AP label in search.
                    distance = np.linalg.norm(fit["xy_m"] - aps[AP[ch]])
                    metric = "error_m" if ch == 1 else "distance_to_ceiling_m"
                    rows.append(dict(**fit, view=view, exponent=n, method=loss, **{metric: distance}))
        blind[ch] = rows
    return dict(tiles=tiles, manual_xy_m=xy, cfo=stats, repeat_10_2=rep, power_db=power,
                shadow=shadow, replay=replay, tomography=single, dual_hypothesis=tomo,
                blind_ap=blind, baseline_check=check)


def replay_figure(lab, m, frames):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    colors = ["#00695c", "#536c9c", "#ad550c", "#8e3280"]
    fig, ax = plt.subplots(2, 2, figsize=(7.35, 5.1))
    fig.subplots_adjust(left=.086, right=.98, top=.866, bottom=.102, wspace=.32, hspace=.53)
    for ch, col in zip(CHANNELS, colors[:2]):
        band = m["cfo"][ch]
        hz = np.vstack(frames[ch])[:, 0]
        a = ax[0, 0]
        a.hist(hz/1000, bins=np.arange(-62, 54, .5), weights=np.full(len(hz), 100/len(hz)),
               color=col, histtype="step", lw=1.1, label=f"Ch {ch}")
        lo, hi = (band["center_hz"] + np.array([-1, 1])*band["bandwidth_hz"]/2)/1000
        a.axvspan(lo, hi, color=col, alpha=.17)
        a.text((lo+hi)/2, 1.01, f"{int((lo+hi)/2)}", transform=a.get_xaxis_transform(),
               ha="center", color=col, fontsize=7)
        a = ax[1, 0]
        for view, ls in [("raw", "--"), ("clean", "-")]:
            y = m["power_db"][ch][view]
            loc = {int(t[0]): v for t, v in zip(m["tiles"], y) if t[1] == 7 and v is not None}
            base = np.mean([loc[16], loc[17]])
            for ids in ([16, 17], [20, 21, 22]):
                a.plot(ids, [loc[i]-base for i in ids], ls, marker="o" if ls == "-" else "s",
                       ms=3.2 if ls == "-" else 5, mfc="white", color=col, lw=1.2)
    ax[0, 0].set(xlabel="CFO (kHz)   /   shaded = retained", ylabel="Frames per bin (%)", xlim=(-62, 53))
    ax[0, 0].legend(loc="upper left", frameon=False)
    ax[1, 0].axvspan(17.5, 19.5, color="#d8dfe5", zorder=-1)
    ax[1, 0].set(xticks=np.arange(16, 23), xlabel="Column   /   reference: columns 16–17",
                 ylabel="Relative power (dB)")
    ax[1, 0].text(18.5, -6, "Cabinet", ha="center", rotation=90, fontsize=7)
    handles = []
    for a, region in zip(ax[:, 1], ("all", "east")):
        for k, color, marker in zip(ev.POLICIES, colors, "os^D"):
            for view, ls in [("raw", "--"), ("clean", "-")]:
                rows = m["replay"]["35"][view]["budgets"]
                h, = a.plot(ev.BUDGETS, [rows[str(b)][k][region] for b in ev.BUDGETS],
                            ls, color=color, lw=1.1, label=k, marker=marker if ls == "-" else None, ms=3.4)
            if region == "all":
                handles.append(h)
        a.set(xticks=ev.BUDGETS, xlabel="Observed tiles (incl. starts)", ylabel="MAE (dB)")
    for a, title in zip(ax.flat, ["(a)  CFO distribution", "(b)  Ch 1  /  all 35 tiles",
                                 "(c)  Row 7  /  Ch 1 and 11", "(d)  Ch 1  /  east 14 tiles"]):
        a.set_title(title, pad=10)
        a.grid(axis="y", alpha=.2)
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.text(.5, .927, "Dashed: all preambles     /     Solid: CFO mode     /     MatchedQuota: oracle control",
             ha="center", fontsize=7.5)
    fig.savefig(FIG / CFO_FIG, dpi=300)
    plt.close(fig)

def figures(lab, m):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    est = next(q for q in m["blind_ap"][1] if q["view"] == "clean" and
               q["exponent"] == 2.0 and q["method"] == "PROWL")
    tomo = m["tomography"]
    fit = tomo["full"]
    covered = fit["covered"].reshape(ev.SHAPE)
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 4.72))
    fig.subplots_adjust(left=.05, right=.97, top=.90, bottom=.12, wspace=.15, hspace=.58)
    for k, (a, title) in enumerate(zip(axes.flat, ["(a)  Survey layout", "(b)  Ch 1 power and single-source rays",
                                                   "(c)  Classic RTI", "(d)  PROWL Pixel-TV"])):
        a.set_title(title, pad=5)
        a.set(xlim=(.5, 25.5), ylim=(.5, 12.5), xticks=[1, 5, 10, 15, 20, 25], yticks=[1, 4, 8, 12])
        a.set_aspect("equal")
        a.set_facecolor("#dce2e8")
        if k == 1:
            a.imshow(covered, origin="lower", extent=(.5, 25.5, .5, 12.5),
                     cmap=matplotlib.colors.ListedColormap(["#dce2e8", "#ffffff"]), interpolation="none")
            for xy in m["tiles"]:
                a.plot(*zip(lab.aps["AP-2"], xy), color="#344968", alpha=.35, lw=.5)
            star = np.asarray(est["xy_m"])/ev.STEP + .5
            a.scatter(*star, marker="*", s=89, color="#ffad15", edgecolors="#152235", lw=.7, zorder=7)
            a.annotate(f"Blind est. {est['error_m']:.2f} m", xy=star, xytext=(1., 1.45),
                       arrowprops=dict(arrowstyle="-", lw=.8, color="#122539"), fontsize=7,
                       bbox=dict(fc="white", ec="none", pad=1), zorder=6)
            p = a.scatter(*m["tiles"].T, c=m["power_db"][1]["clean"], cmap="viridis",
                          marker="s", s=30, ec="#334155", lw=.4, zorder=3)
        if k >= 2:
            name = ["Classic_RTI", "Pixel_TV"][k-2]
            image = np.ma.array(fit[name].reshape(ev.SHAPE), mask=~covered)
            vmax = max(fit[method][fit["covered"]].max() for method in ["Classic_RTI", "Pixel_TV"])
            heat = a.imshow(image, origin="lower", extent=(.5, 25.5, .5, 12.5), interpolation="none",
                            cmap="magma", vmin=0, vmax=vmax)
            a.set_title(title + f"   /   AUC {tomo['scores'][name]['covered']['auc']:.2f}")
        for area in lab.obstacles:
            metal = area.name.startswith("cabinet")
            if k and not metal:
                continue
            rect = Rectangle((area.x[0]-.5, area.y[0]-.5), area.x[1]-area.x[0]+1, area.y[1]-area.y[0]+1,
                             facecolor="none" if k else ("#324461" if metal else "#98a9bd"),
                             edgecolor="white", ls="--" if k else "-", lw=.9, zorder=4)
            if k:
                rect.set_path_effects([patheffects.withStroke(linewidth=1.65, foreground="#516070")])
            a.add_patch(rect)
        a.scatter(*lab.aps["AP-2"], s=58, facecolors="none", edgecolors="#00b45a", lw=1.35, zorder=5)
        if k == 0:
            a.scatter(*lab.aps["AP-1"], marker="x", color="#48505b", s=37, zorder=5)
            for label, text, pos in [("AP-2", "AP-2 (Ch 1, 2.4 GHz)", (1.4, 1.8)),
                                     ("AP-1", "Ceiling AP (unused)", (7., 11.1))]:
                a.annotate(text, xy=lab.aps[label], xytext=pos, fontsize=7,
                           bbox=dict(fc="white", ec="none", pad=1.2),
                           arrowprops=dict(arrowstyle="-", color="#465363", lw=.7, shrinkB=5), zorder=6)
    fig.text(.5, .96, "Green: AP-2    /    Star: PROWL, n = 2    /    Dashed: cabinets    /    Grey: no rays (b–d)",
             ha="center", fontsize=7.5)
    for obj, y, label in [(p, .514, "Power (relative dB)"), (heat, .047, "Attenuation (dB/m)")]:
        fig.colorbar(obj, cax=fig.add_axes([.415, y, .33, .015]), orientation="horizontal")
        fig.text(.39, y, label, ha="right", fontsize=7)
    fig.savefig(FIG / MAP_FIG, dpi=300)
    plt.close(fig)


def summary(m):
    rep = m["repeat_10_2"]
    lines = ["# WO-04b3 · 35 格单源主结果与双源假设对照", "",
             f"计算提交 {m['commit']}。清单 data/manifests/u200_lab_35tiles_v1.json。"
             "运行 python scripts/run_wo04b2_real_lab.py --verify-iq 可额外核查原始摘要。",
             "人工吊顶格坐标，2D 投影，20 MSPS、20 MHz、0.5 s、RX2。静止核验未并入冻结样本，无自身定位 ATE 证据。",
             "", "## CFO 与阴影", "",
             "CFO 以 1 kHz 众数邻域 ±4 kHz 的中位数取整为中心，半宽取 3 倍稳健标准差向上取整，"
             "最低 2 kHz。频偏一致不能确认发送者身份。空格按缺失处理。"]
    for ch, mode in m["cfo"].items():
        lines.append(f"Ch {ch} 主簇中心 {mode['center_hz']} Hz，全宽 {mode['bandwidth_hz']} Hz，"
                     f"保留 {mode['retained']}/{mode['n']}（{mode['fraction']:.1%}）。")
    lines += ["", f"(10,2) Ch 1 主簇帧数为 {rep['history']['retained']}/{rep['history']['n']} 和 "
              f"{rep['current']['retained']}/{rep['current']['n']}。两轮跳变从 {rep['jump_raw_db']:.2f} dB "
              f"变为 {rep['jump_selected_db']:.2f} dB。历史轮原始中位数来自会话快照，筛选使用 repeat_frames.json，精度 10 Hz 和 0.01 dB。"
              "两轮均有主簇且跳变仍在，缺乏主簇静默或仅由簇外帧混入导致的证据。无法排除同频偏混源。",
              "", "以下功率均为增益修正相对 dB。第 7 行用列 16、17 减 20–22 的等格均值。"
              "西侧拟合 P0 − 10n log10(d)，水平距离下限 0.55 m，自由空间固定 n=2 并拟合截距。"
              "残差取预测减观测，正值代表超额衰减。每格一票，双侧 Mann–Whitney U 以东侧为第一组。"
              "表中成对数值依次为拟合指数和自由空间。空间相关、西侧拟合复用、时变与多重比较使 p 仅可探索性解读。",
              "", "|信道|口径|假设源|西/东|行差|指数|行超额|东均差|U|p|",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for ch, group in m["shadow"].items():
        for view, hypotheses in group.items():
            for ap, s in hypotheses.items():
                entries = [" / ".join(format(s[h][k], fmt) for h in ["fitted", "free_space"])
                           for k, fmt in [("row7_excess_db", ".2f"), ("east_mean_db", ".2f"),
                                          ("u_east", ".1f"), ("p_two_sided", ".3g")]]
                lines.append(f"|{ch}|{view}|{ap}|{s['n_west']}/{s['n_east']}|{s['row7_drop_db']:.2f}|"
                             f"{s['fitted']['exponent']:.2f}|" + "|".join(entries) + "|")
    lines += ["", "Ch 11 首格无帧，筛选后另有一格缺失，均未补值。第 7 行 Ch 1 采集跨度约 75 分钟，"
              "时间变化与源混合未排除。AP-2 假设下，Ch 1 主簇东侧超额对路径损耗指数敏感，"
              "自由空间模型下双侧 p 大于 0.05。不能将两侧差值等同于铁柜材料穿透损耗。",
              "", "## 留一回放", "",
              "Ch 1 逐格留一并枚举剩余格所有起点对，每对 32 次随机后续，种子 404。预算含起点。"
              "clean 回放只从起点对拟合 CFO 窗口，同一对起点共用目标。描述性统计用全样本 CFO。"
              "Legacy 按最近距离乘 (1+局部功率标准差/6) 选点。Density 最大化全体候选最近距离之和的下降量。"
              "只有配额对照按区域分层，按同一随机排列在每个预算匹配 Legacy 的东侧个数，不是可部署策略。"
              "表格为全图 / 柜后 MAE（dB），全部预算和逐格结果见 metrics.json。", "",
              "|格数|口径|预算|Legacy|随机|匹配配额|Density|", "|---|---|---|---|---|---|---|"]
    for n, groups in m["replay"].items():
        for view, result in groups.items():
            for b, rows in result["budgets"].items():
                lines.append(f"|{n}|{view}|{b}|" + "|".join(f"{v['all']:.2f} / {v['east']:.2f}"
                                                               for v in rows.values()) + "|")
    lines.append("")
    for view, result in m["replay"]["35"].items():
        d = result["diagnostics_10"]
        legacy, random, matched, density = result["budgets"]["10"].values()
        fraction = d["east_quota_penalty_db"] / (legacy["east"]-random["east"])
        verdict = "同时改善" if d["density_improves_both"] else "未同时改善"
        lines.append(f"{view} 10 点，Density 对 Legacy {verdict}。东侧匹配配额减随机 "
                     f"{d['east_quota_penalty_db']:+.2f} dB，Legacy 减匹配配额 "
                     f"{d['east_legacy_minus_quota_db']:+.2f} dB。"
                     f"配额项占东侧误差差额的 {fraction:.1%}，与覆盖不足解释一致。"
                     f"各策略平均东侧采点数依表中顺序为 {legacy['mean_east_count']:.2f}、"
                     f"{random['mean_east_count']:.2f}、{matched['mean_east_count']:.2f}、{density['mean_east_count']:.2f}。"
                     f"(6,6)、(6,7) 在逐格随机减 Legacy 的净和 {d['legacy_net_sum_db']:.2f} 中"
                     f"贡献 {d['pair_6_6_7_contribution_db']:.2f} dB。")
    lines += ["33 格在枚举前删除两格，重新计算起点、密度、筛选和插值。重复起点不增加独立样本数。",
              "", "## 信号归属与无坐标先验反演", "",
              "静止核验见 outputs/probes/wo04b3_ap_verify/verify_summary.json。"
              "单点 CFO 与匿名网络计数未绑定物理设备。Ch 11 剥离，(13,7) 仅作距离参照。"
              "Ch 1 的 AP-2 坐标为工单提供的层析输入和盲定位评分参照。"
              "静止核验的频偏窗口不回写历史样本。",
              "在 [0,13.75] × [0,6.60] m 以 5 cm 间隔穷举含边界的格点，再局部细化两轮。"
              "沿用 WO-03 高差假设 0.70 m，未知实际高度。按每个候选位置自由拟合相对截距，"
              "不使用仿真的绝对功率先验。PROWL 沿用阶段一强信号权重，Huber 阈值 4 dB，"
              "预测高于观测的残差权重乘 0.15。图中预设 CFO 主簇、n=2，未按误差选参。",
              "", "|Ch|口径|n|损失|估计坐标 m|方格|参照距离 m|边界|",
              "|---|---|---|---|---|---|---|---|"]
    for ch, rows in m["blind_ap"].items():
        for q in rows:
            x, y = q["xy_m"]
            distance = q["error_m"] if ch == 1 else q["distance_to_ceiling_m"]
            lines.append(f"|{ch}|{q['view']}|{q['exponent']}|{q['method']}|{x:.3f}, {y:.3f}|"
                         f"{q['tile'].tolist()}|{distance:.3f}|{q['boundary']}|")
    lines += ["Ch 1 在 n=1.5 时上包络优于 L2，在 n=2 时反向，不能据此宣称稳定优势。"
              "Ch 11 主簇的两组上包络解均落在南边界，L2 解位于室内。"
              "不同损失下的估计分歧较大，缺乏将源固定到 (13,7) 的依据。"
              "Ch 11 的参照距离不代表真实误差。室内有界搜索无法证实室外源或确定设备身份。",
              "", "## 已知坐标层析", "",
              "主结果只用 Ch 1，所有折固定 9000 ± 2000 Hz。双源假设沿用 WO-04b2，"
              "仅作对照，假设 Ch 11 来自 AP-1。每折按位置同时留出全部信道，仅锁定训练格为空气。"
              "Pixel-TV 使用精确射线交长、非负约束、Huber 4 dB、TV 0.40、平滑 0.02、L1 0.32。"
              "Classic RTI 用椭圆超长 0.08 m、协方差长度 1.3 m、正则 1，原生系数按训练链路换算 dB/m。"
              "覆盖指正长度穿越，评分负类排除全部铁柜。偏移取峰值距最近主柜列的格数。",
              "", "|假设|方法|覆盖 /300|主柜 /16|横柜 /13|AUC|未访 AUC|对比 dB/m|峰列|偏移|已测最大值|",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    cases = [("Ch 1", m["tomography"]), ("假定双源", m["dual_hypothesis"])]
    for label, t in cases:
        for name, item in t["scores"].items():
            q = item["covered"]
            lines.append(f"|{label}|{name}|{t['covered_n']}|{t['central_covered']}|{t['horizontal_covered']}|"
                         f"{q['auc']:.3f}|{item['unvisited']['auc']:.3f}|{q['contrast_db_m']:+.3f}|"
                         f"{q['peak_column']}|{q['peak_offset_columns']}|{item['measured_max_abs']}|")
    lines += ["", "留一 MAE 为全图 / 柜后，单位 dB。合并时先对同格可用信道平均，再按格平均。"
              "跨模型优先比较相同 Ch 1 目标，仅覆盖区 AUC 的分母随射线改变。", "",
              "|假设|目标|格数|距离|IDW|Classic RTI|Pixel-TV|", "|---|---|---|---|---|---|---|"]
    for label, t in cases:
        for ch, rows in t["loo_mae_db"].items():
            if label == "Ch 1" and ch == "tile_mean":
                continue
            lines.append(f"|{label}|{ch}|{rows['IDW']['n']}|" + "|".join(
                f"{rows[k]['all']:.2f} / {rows[k]['east']:.2f}" for k in ["Distance", "IDW", "Classic_RTI", "Pixel_TV"])+"|")
    lines += ["", "单源下两种方法的峰值均落在主柜列，Classic RTI 的区域排序更好。"
              "柜后留出功率误差以 IDW 最低，主柜命中并未带来更准确的预测。"
              "双源对照的 Pixel-TV 在 Ch 11 拟合负指数，存在距离趋势与衰减场相互补偿的风险。"
              "反演只支持评价可观测区域，不代表完整恢复柜体或改善无人机自身定位。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-iq", action="store_true")
    args = parser.parse_args()
    lab, tiles, xy, frames, old, old_power = load(args.verify_iq)
    m = analyze(lab, tiles, xy, frames, old, old_power)
    FIG.mkdir(parents=True, exist_ok=True)
    verification = ROOT / "outputs/probes/wo04b3_ap_verify/verify_summary.json"
    m["verification"] = dict(attribution="unresolved", primary="Ch 1 only, AP-2 supplied",
                            verification_sha256=sha(verification) if verification.exists() else None)
    figures(lab, m)
    m.update(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
             input_manifest_sha256=sha(MANIFEST), iq_verified_this_run=args.verify_iq,
             versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                           matplotlib=matplotlib.__version__),
             methods=dict(seed=ev.SEED, random_draws=ev.DRAWS, dual_control_ap_hypothesis=AP,
                          grid_shape=ev.SHAPE, step_m=ev.STEP, tv=ev.TV, smooth=ev.SMOOTH, l1=ev.L1,
                          huber=ev.HUBER, ellipse_width=ev.WIDTH, delta=ev.DELTA, alpha=ev.ALPHA,
                          independent_unit="tile", residual="predicted minus measured dB",
                          u_test="two-sided asymptotic, east first, descriptive unadjusted",
                          replay_cfo="two initial tiles", tomo_cfo="fixed 9000 +/- 2000 Hz", dual_cfo="train only",
                          blind_grid_m=.05, blind_dz_m=ev.DZ, blind_bounds_m=ev.BOUNDS,
                          blind_shadow_weight=.15, blind_primary="PROWL clean n=2.0", positional_truth="manual"),
             figures={p: sha(FIG/p) for p in [CFO_FIG, MAP_FIG] if (FIG/p).exists()})
    payload = json.dumps(m, indent=2, allow_nan=False, default=lambda v: v.tolist())
    (OUT/"metrics.json").write_text(payload+"\n", encoding="utf-8")
    (OUT/"summary.md").write_text(summary(m), encoding="utf-8")
    print("Baseline:", m["baseline_check"], "SHA256:", sha(OUT/"metrics.json"))


if __name__ == "__main__":
    main()

"""WO-03e paired horizon study. Run from a clean checkout, or use --report for offline plots."""
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.ndimage import distance_transform_edt, label, maximum_filter

import run_wo03d_unified as base
from prowl_tomo.metrics import map_scores, position_rmse, binary_auc, rmse
from prowl_tomo.online import online_blind_active, oracle_ap_active, rng
from prowl_tomo.planner import FlightGraph

ROOT = base.ROOT
OUT = ROOT/"outputs/experiments/wo03e_long_horizon_120m"
CFG = json.loads((ROOT/"configs/experiments_wo03e.yaml").read_text())
DIST = [15, 30, 60, 90, 120]
KEYS = ["oracle_ap_active1", "oracle_ap_active2", "online_blind_active1", "online_blind_active2"]
METHODS = base.METHODS
NAMES = list(base.specifications()["scenes"])
if CFG != dict(base.CFG, edge_budget=480, checkpoints_edges=[4*d for d in DIST]):
    raise ValueError("Only the budget and checkpoint schedule may differ from WO-03d")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flight(signals, start, seed, key, known=None):
    # Strip AP metadata, material and obstacle labels before constructing the sensor callbacks.
    bands = int(key[-1])
    receive, sense = base.sensors(signals[:bands], seed)
    cells = []
    feedback = []

    def sample(cell):
        if cell != feedback[-1]:
            raise ValueError("off-track RF request")
        cells.append(cell)
        return receive(cell)

    def local(cell):
        feedback.append(cell)
        return sense(cell)

    args = (signals[0]["free_space_mask"].shape, start, sample, local, bands, CFG, seed, "cpu")
    if key.startswith("online"):
        if known is not None:
            raise ValueError("AP metadata in blind mode")
        run = online_blind_active(*args)
    else:
        run = oracle_ap_active(*args, known)
    if cells != run["path"][::2] or cells != run["samples"] or feedback != run["path"]:
        raise ValueError("noncausal sensor call")
    return run


def score(run, data, graph):
    path = run["path"]
    run["collisions"] = graph.collisions(path)
    if run["collisions"] or len(path)!=481 or len(run["samples"])!=241:
        raise ValueError("flight geometry")
    if [f["edge"] for f in run["frames"]]!=CFG["checkpoints_edges"]:
        raise ValueError("checkpoint schedule")
    d = data[0]
    ap = d["ap_xyz_m"][:, :2]
    wall = d["internal_obstacle_mask"]
    domain = np.s_[1:-1, 1:-1]
    far = distance_transform_edt(~wall[domain]) > 1
    fixed = np.ones_like(wall)
    fixed[tuple(np.array(path).T)] = False
    held = graph.free & (np.indices(graph.free.shape).sum(0)%2 == 1)
    ref = np.concatenate([band["rssi_dbm"][:, held].T for band in data], axis=1)
    for f in run["frames"]:
        seen = np.zeros_like(wall)
        seen[tuple(np.array(path[:f["edge"]+1]).T)] = True
        fields = f["sigma"].reshape(len(data), *wall.shape)
        if fields.min()<0 or fields[:, seen].any() or not np.isfinite(f["prediction"]).all():
            raise ValueError("field constraint")
        density = fields.mean(0)
        pred = f["prediction"][held]
        m = map_scores(pred, ref, density, wall, d["material_id_grid"], CFG, seen)
        m["ap_rmse_m"] = position_rmse(f["ap_hat"], ap)
        m["fixed_unvisited_auc"] = binary_auc(wall[domain][fixed[domain]], density[domain][fixed[domain]])
        m["false_wall_cells"] = int(((density[domain]>=CFG["occupancy_threshold_db_per_m"]) & far).sum())
        m["unique_flown_cells"] = int(seen.sum())
        for j, label in enumerate(["rmse24_db","rmse52_db"][:len(data)]):
            sl = slice(j*len(ap), (j+1)*len(ap))
            m[label] = rmse(pred[:, sl]-ref[:, sl])
        if "wood_auc" in m:
            for mid, material in enumerate(("concrete", "wood"), 1):
                mask = wall & (d["material_id_grid"]==mid) & ~seen
                m[material+"_sigma"] = fields[:, mask].mean(1).tolist()
        f.update(distance_m=f["edge"]*.25, metrics=m)


def trial(name, seed):
    torch.set_num_threads(1)
    data = base.load(name)
    graph = FlightGraph(data[0]["free_space_mask"], CFG["step_m"])
    starts = [q for q in graph.nodes if sum(q)%2==0]
    start = starts[rng(seed, 0).integers(len(starts))]
    signals = [{k:d[k] for k in ("free_space_mask","rssi_dbm","cfr_freq_std_db")} for d in data]
    runs = {k:flight(signals, start, seed, k) for k in KEYS[2:]}
    for k in KEYS[:2]:
        runs[k] = flight(signals, start, seed, k, data[0]["ap_xyz_m"][:, :2])
    for key, run in runs.items():
        score(run, data[:int(key[-1])], graph)
    # Select the path against the union of both FULL tracks even for the 60 m map.
    # Only the selected prefix snapshot enters the filter. All random streams are paired.
    loc = {}
    for distance in (60, 120):
        views = [dict(runs[k], frames=[runs[k]["frames"][DIST.index(distance)]]) for k in KEYS[:2]]
        loc[str(distance)] = base.localize(data, graph, seed, views)
    np.testing.assert_array_equal(loc["60"]["truth"], loc["120"]["truth"])
    np.testing.assert_array_equal(loc["60"]["trajectories"]["odom_only"], loc["120"]["trajectories"]["odom_only"])
    for run in runs.values():
        for f in run["frames"]:
            del f["prediction"]
    return dict(seed=seed, runs=runs, novel_path=loc)


def compute():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    if git("status", "--porcelain"):
        raise RuntimeError("Commit inputs first")
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT/"outputs/experiments/wo03d_unified_embodied/metrics.json"
    report = dict(commit=git("rev-parse","HEAD"), config=CFG, device="CPU", python=platform.python_version(),
                  torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                  historical_sha256=digest(source), manifests={p:digest(ROOT/"data/manifests"/p)
                  for p in ("sim_scenes_v1.json","sim_scenes_5ghz_v1.json")},
                  scenes={name:dict(trials=[]) for name in NAMES})
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(trial, name, seed):(name, seed) for name in NAMES for seed in CFG["seeds"]}
        for job in as_completed(jobs):
            name, seed = jobs[job]
            rec = job.result()
            section = report["scenes"][name]["trials"]
            section.append(rec)
            section.sort(key=lambda t:t["seed"])
            print(name, seed, rec["novel_path"]["120"]["ate_m"], flush=True)
            (OUT/"metrics.json").write_text(json.dumps(report, default=base.encode, allow_nan=False))




def aggregate(report):
    from prowl_tomo.reporting import stats
    archive = ROOT/"outputs/experiments/wo03d_unified_embodied/metrics.json"
    if digest(archive)!=report["historical_sha256"]:
        raise ValueError("WO-03d changed")
    old = json.loads(archive.read_text())
    novelty = []
    for name in NAMES:
        section = report["scenes"][name]
        trials = section["trials"]
        if [t["seed"] for t in trials]!=CFG["seeds"]:
            raise ValueError("Incomplete seed matrix")
        data = base.load(name)[0]
        graph = FlightGraph(data["free_space_mask"], .25)
        far = distance_transform_edt(~data["internal_obstacle_mask"][1:-1,1:-1]) > 1
        for t in trials:
            for k in KEYS:
                run = t["runs"][k]
                path = list(map(tuple,run["path"]))
                if (len(path)!=481 or graph.collisions(path) or run["collisions"]
                        or run["samples"]!=run["path"][::2] or len(run["samples"])!=241
                        or [f["distance_m"] for f in run["frames"]]!=DIST):
                    raise ValueError("Invalid exploration")
                for f in run["frames"]:
                    field = np.array(f["sigma"]).reshape(-1, *graph.free.shape)
                    if field[:, *np.array(path[:f["edge"]+1]).T].any() or field.min()<0:
                        raise ValueError("Visited-cell constraint")
                    density = field.mean(0)[1:-1,1:-1]
                    peaks = (density>=CFG["occupancy_threshold_db_per_m"]) & (density==maximum_filter(density, 3))
                    f["metrics"]["false_wall_peaks"] = label(peaks & far, np.ones((3,3), int))[1]
            loc = t["novel_path"]["120"]
            cells = list(map(tuple,np.rint(np.array(loc["truth"])[:, ::-1]/.25-.5).astype(int)))
            sampled = {tuple(q) for key in KEYS[:2] for q in t["runs"][key]["samples"]}
            fraction = np.mean([p not in sampled for p in cells])
            if (fraction<.7 or fraction!=loc["non_sample_fraction"] or graph.collisions(cells)
                    or loc["truth"]!=t["novel_path"]["60"]["truth"]):
                raise ValueError("Invalid revisit")
            novelty.append(fraction)
        section["aggregate"] = {k:[{m:stats([t["runs"][k]["frames"][i]["metrics"][m] for t in trials])
                                    for m in trials[0]["runs"][k]["frames"][i]["metrics"]}
                                   for i in range(len(DIST))] for k in KEYS}
        section["localization"] = {d:{m:{k:stats([t["novel_path"][d][m][k] for t in trials]) for k in METHODS}
                                      for m in ("ate_m","reduction_pct")} for d in ("60","120")}
        historical = old["scenes"][name]
        section["wo03d_60m"] = dict(maps={k:historical["aggregate"][k][-1] for k in KEYS},
                                    localization=historical["localization"])
        section["paired_change"] = {
            k:{m:stats([np.subtract(t["runs"][k]["frames"][-1]["metrics"][m],
                                    t["runs"][k]["frames"][2]["metrics"][m]) for t in trials])
               for m in section["aggregate"][k][-1]} for k in KEYS}
        section["ate_delta_m"] = {k:stats([t["novel_path"]["120"]["ate_m"][k]-
                                          t["novel_path"]["60"]["ate_m"][k] for t in trials]) for k in METHODS}
    report["audit"] = dict(explorations=36, revisits=9, collisions=0, observations_per_flight=241,
                           non_sample_fraction_range=[min(novelty),max(novelty)], finite=True)


LABELS = ["Known 2.4", "Known dual", "Blind 2.4", "Blind dual"]
SHORT = ["Odom", "Pure", "Wall", "Dual wall"]
COLORS = ["#526589", "#007f79", "#c25119", "#8442a2"]
FIG = OUT/"figures"


def summary(report):
    lines = ["# WO-03e · 120 m 长程饱和实验", "",
             f"计算提交 `{report['commit']}`。沿用 WO-03d 的 Sionna RT 缓存与模型，CPU 并行计算。"
             "场景 A/B/C 各用种子 17、43、89。均值按种子等权计算，逐种子值、样本标准差及配对变化在 metrics.json。", "",
             "## 60 m vs 120 m 饱和收益", "",
             "下表配对同一趟长程探索的两个快照，箭头右侧为 120 m。已知 AP 只固定坐标。"
             "未访域随航程缩小，固定域列在两个时刻均排除 120 m 内全部已飞格点。"
             "伪墙格为去除一格外壳后，密度 ≥4 dB/m 且距最近真墙格中心超过 0.25 m 的格点数。", "",
             "|场景|策略|未访墙 AUC|固定域 AUC|容差 IoU|混凝土 AUC（C）|木墙 AUC（C）|AP RMSE (m)|伪墙格|",
             "|---|---|---|---|---|---|---|---|---|"]

    def row(*cells):
        lines.append("|"+"|".join(map(str,cells))+"|")

    def pair(a,b):
        return f"{a:.3f} → {b:.3f}"

    scenes = list(report["scenes"].values())
    metrics = ["unvisited_wall_auc","fixed_unvisited_auc","wall_iou_025","unvisited_concrete_auc",
               "unvisited_wood_auc","ap_rmse_m","false_wall_cells"]
    for letter,s in zip("ABC",scenes):
        for key,label in zip(KEYS,LABELS):
            a,b = s["aggregate"][key][2::2]
            row(letter,label,*(pair(a[m]["mean"], b[m]["mean"]) if m in a else "—" for m in metrics))
    lines += ["", "### 末段收益与伪墙峰", "",
              "伪墙峰指上述伪墙格中达到 3×3 邻域最大值的位置，相邻的等高峰按八连通合并。"
              "末段变化为 120 m 减 90 m，AP 误差下降为改善。", "",
              "|场景|策略|60 → 120 m 伪墙峰数|末段未访 AUC 变化|末段 IoU 变化|末段 AP RMSE 变化 (m)|",
              "|---|---|---|---|---|---|"]
    for letter,s in zip("ABC",scenes):
        for key,caption in zip(KEYS,LABELS):
            a,b,c = s["aggregate"][key][2:]
            row(letter,caption,pair(a["false_wall_peaks"]["mean"],c["false_wall_peaks"]["mean"]),
                *(f"{c[m]['mean']-b[m]['mean']:+.3f}" for m in ("unvisited_wall_auc","wall_iou_025","ap_rmse_m")))
    lines += ["", "### 同一陌生路径的 ATE（m）", "",
              "使用已知 AP 的自建场。两个里程共用相同重访真值、含偏置的里程计、无线噪声和粒子随机流。"
              "路径按完整单、双频建图轨迹并集筛选。降幅相对同种子里程计，负值表示恶化。", "",
              "|场景|方法|60 → 120 m ATE|ATE 变化 (m)|降幅 (%)|120 m 逐种子 ATE|", "|---|---|---|---|---|---|"]
    for letter,s in zip("ABC",scenes):
        for k in METHODS:
            a,b = [s["localization"][d] for d in ("60","120")]
            row(letter,k,pair(a["ate_m"][k]["mean"],b["ate_m"][k]["mean"]),
                f"{s['ate_delta_m'][k]['mean']:+.3f}",pair(a["reduction_pct"][k]["mean"],b["reduction_pct"][k]["mean"]),
                " / ".join(f"{t['novel_path']['120']['ate_m'][k]:.3f}" for t in s["trials"]))
    lines += ["", "### 结果解读", ""]
    for letter,s in zip("ABC",scenes):
        a,b = s["aggregate"][KEYS[0]][2::2]
        loc = s["localization"]["120"]["ate_m"]
        lines.append(f"- {letter} 的已知 AP 单频伪墙格均值变化 {b['false_wall_cells']['mean']-a['false_wall_cells']['mean']:+.1f}，"
                     f"墙约束 ATE 随航程变化 {s['ate_delta_m'][METHODS[2]]['mean']:+.3f} m。"
                     f"在同一 120 m 地图上，加入墙约束相对纯层析改变 ATE {loc[METHODS[2]]['mean']-loc[METHODS[1]]['mean']:+.3f} m。")
    lines += ["", "全局伪墙格数未计入峰值位置与强度，重访粒子只受局部穿越路径影响。"
              "双频还改变观测维度和建图航线。不能仅凭墙 AUC 推断定位收益，也不能用三个种子确定渐近极限。", "",
              "## 五档检查点", "", "|场景|策略|m|全图墙 AUC|未访墙 AUC|容差 IoU|C 混凝土未访|C 木未访|AP RMSE (m)|RSSI RMSE (dB)|",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for letter,s in zip("ABC",scenes):
        for key,label in zip(KEYS,LABELS):
            for d,m in zip(DIST,s["aggregate"][key]):
                row(letter,label,d,*(f"{m[k]['mean']:.3f}" if k in m else "—" for k in
                                     ["wall_auc","unvisited_wall_auc","wall_iou_025","unvisited_concrete_auc",
                                      "unvisited_wood_auc","ap_rmse_m","radio_rmse_db"]))
    lines += ["", "## 历史 60 m 终点与本轮 120 m 终点", "",
              "WO-03d 原预算会限制候选终点，且有 45 m 检查点。以下跨工单比较的航线与重访路径可能不同，不能单独归因于增加航程。", "",
              "|场景|策略|未访墙 AUC|容差 IoU|C 混凝土未访|C 木未访|AP RMSE (m)|","|---|---|---|---|---|---|---|"]
    for letter,s in zip("ABC",scenes):
        for k,label in zip(KEYS,LABELS):
            a,b = s["wo03d_60m"]["maps"][k],s["aggregate"][k][-1]
            row(letter,label,*(pair(a[m]["mean"],b[m]["mean"]) if m in a else "—" for m in [metrics[0],*metrics[2:6]]))
    lines += ["", "|场景|里程计 ATE|纯层析 ATE|墙约束 ATE|双频墙约束 ATE|","|---|---|---|---|---|"]
    for letter,s in zip("ABC",scenes):
        row(letter,*(pair(s["wo03d_60m"]["localization"]["ate_m"][k]["mean"],
                          s["localization"]["120"]["ate_m"][k]["mean"]) for k in METHODS))
    lo,hi = report["audit"]["non_sample_fraction_range"]
    lines += ["", "## 复核条件", "",
              f"36 条探索各 480 步、241 次接收。9 条配对重访的非原采样比例为 {lo:.1%}–{hi:.1%}。真值轨迹逐边检查零碰撞。"
              "估计位置不裁剪到可飞域。探索位姿、外框和跨频 AP 关联已知，模拟器提供当前格观测和局部 ±5 格通行反馈。"
              "盲飞不传入真值 AP 或全局障碍图。P0 偏置均匀分布于 ±6 dB，先验标准差 15 dB。"
              "双频取两场算术均值，RSSI 采用奇色可飞格点留出集。图中真值仅在离线叠加。", "",
              "图 1、2 的热图与图 3 的轨迹固定用种子 17，曲线和柱高为三个种子的均值。"
              "使用 scripts/run_wo03e_long_horizon.py 重跑，添加 --report 仅重建汇总和图件。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def figures(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as effects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from PIL import Image

    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11, "axes.titlesize":12, "axes.titleweight":"bold",
                         "axes.spines.top":False, "axes.spines.right":False, "figure.titlesize":17,
                         "figure.titleweight":"bold", "text.color":"#142b42", "axes.labelcolor":"#28435c"})
    scenes = list(report["scenes"].values())
    truth = [base.load(name)[0] for name in NAMES]
    halo = [effects.withStroke(linewidth=2.4, foreground="#142538", alpha=.86)]
    wall_color, green, cyan = "#e0f2f4", "#7dff53", "#26e4f9"
    wall_key = Line2D([],[],ls="--",color=wall_color, path_effects=halo, label="True walls")
    ap_key = Line2D([],[],marker="o",ls="",mfc="none",mec="#2abe36",mew=2,ms=11,
                    label="True AP")
    est_key = Line2D([],[],marker="*",ls="",mfc="white",mec="#203447",ms=12,label="Estimated AP")
    path_key = Line2D([],[],color=cyan,lw=2,path_effects=halo,label="Flight path")

    def save(fig, stem):
        path = FIG/(stem+"_120m.png")
        fig.savefig(path,dpi=300,facecolor="white")
        plt.close(fig)
        with Image.open(path) as image:
            if min(image.size)<1800 or abs(image.info["dpi"][0]-300)>.1:
                raise ValueError(path)
            image.verify()
        print(path.name, flush=True)

    def overlay(ax, i, light=False):
        d = truth[i]
        c = ax.contour(d["grid_x_m"],d["grid_y_m"],d["internal_obstacle_mask"].astype(float),
                       levels=[.5], colors=["#455766" if light else wall_color],
                       linewidths=1.15, linestyles=[(0,(3,2))], zorder=3)
        if not light:
            c.set_path_effects(halo)
        if not light:
            ax.scatter(*d["ap_xyz_m"][:,:2].T,s=175,facecolors="none",edgecolors="#142538",linewidths=3.5,zorder=5)
        ax.scatter(*d["ap_xyz_m"][:,:2].T, s=175, facecolors="none",
                   edgecolors="#158341" if light else green, linewidths=1.9,zorder=6)

    def heat(ax, i, f, title):
        density = np.array(f["sigma"])
        if density.ndim==3:
            density = density.mean(0)
        h,w = np.array(density.shape)*.25
        im = ax.imshow(density,origin="lower",extent=(0,w,0,h),interpolation="nearest",
                       cmap="magma",vmin=0,vmax=15)
        overlay(ax,i)
        ax.set(title=title, xlabel="x (m)",ylabel="y (m)",xticks=np.arange(0,w+1,3),yticks=range(0,11,2))
        return im

    fig, axes = plt.subplots(2,4,figsize=(17.5,8.8),layout="constrained")
    fig.suptitle("01    /    Attenuation at 120 m     ·     Known APs, seed 17     ·     Unvisited AUC",x=.01,ha="left")
    for j,(letter,s) in enumerate(zip("ABC",scenes)):
        for i,key in enumerate(KEYS[:2]):
            f = s["trials"][0]["runs"][key]["frames"][-1]
            im = heat(axes[i,j],j,f,f"{letter}    {LABELS[i]}    /    {f['metrics']['unvisited_wall_auc']:.3f}")
    fig.colorbar(im,ax=axes[:,:3],location="bottom",shrink=.56,aspect=46,pad=.04,
                 label="Attenuation (dB/m)    ·    dual = band mean",extend="max")
    for ax,mat in zip(axes[:,3],["concrete","wood"]):
        v = np.array([t["runs"][KEYS[1]]["frames"][-1]["metrics"][mat+"_sigma"] for t in scenes[-1]["trials"]])
        ax.bar([0,1],v.mean(0),color=COLORS[:2],width=.6)
        for row,mark in zip(v,["o","s","^"]):
            ax.plot([0,1],row,marker=mark,color="#263952",lw=1.4,ms=6,mfc="white")
        ax.set(xticks=[0,1],xticklabels=["2.4 GHz","5.2 GHz"],ylabel="Mean density (dB/m)",
               title="C    /    "+mat.capitalize(),ylim=(0,v.max()*1.15))
    fig.legend(handles=[wall_key,ap_key,Patch(color=COLORS[1],label="Bar = 3-seed mean")]+[
        Line2D([],[],marker=m,color="#263952",mfc="white",label=f"Seed {n}")
        for m,n in zip("os^",CFG["seeds"])],loc="outside lower center",ncols=6)
    save(fig,"exp1_dualband_tomography")

    fig,axes = plt.subplots(3,6,figsize=(24,12),layout="constrained",width_ratios=[1,1,1,1,1.14,1.14])
    fig.suptitle("02    /    Online blind exploration     ·     Dual-band snapshots, seed 17     ·     Curves average 3 seeds",x=.01,ha="left")
    for i,(letter,s) in enumerate(zip("ABC",scenes)):
        run = s["trials"][0]["runs"][KEYS[3]]
        for ax,j in zip(axes[i,:4],[0,1,2,4]):
            f = run["frames"][j]
            im = heat(ax,i,f,f"{letter}    /    {DIST[j]} m")
            xy = (np.array(run["path"][:f["edge"]+1])[:,::-1]+.5)*.25
            ax.plot(*xy.T,lw=1.3,color=cyan,zorder=4,path_effects=halo)
            ax.scatter(*np.array(f["ap_hat"]).T,marker="*",c="white",s=105,edgecolors="#102235",lw=.7,zorder=7,clip_on=False)
        for ax,metric,title in zip(axes[i,4:],["ap_rmse_m","unvisited_wall_auc"],["AP RMSE (m)","Unvisited wall AUC"]):
            for j,k in enumerate(KEYS):
                ax.plot(DIST,[m[metric]["mean"] for m in s["aggregate"][k]],color=COLORS[j],
                        marker="so^D"[j],ls="--" if j<2 else "-",ms=5,lw=1.9,label=LABELS[j])
            ax.set(title=f"{letter}    /    {title}",xlabel="Flight distance (m)",xticks=DIST)
            ax.tick_params(axis="x",labelsize=9)
            ax.grid(alpha=.2)
    for col in (4,5):
        low,high = np.array([ax.get_ylim() for ax in axes[:,col]]).T
        for ax in axes[:,col]:
            ax.set_ylim(low.min(), high.max())
    fig.colorbar(im,ax=axes[:,:4],location="bottom",shrink=.52,aspect=60,pad=.035,
                 label="Band-mean attenuation (dB/m)",extend="max")
    fig.legend(handles=[wall_key,path_key,est_key,ap_key,*axes[0,4].lines],loc="outside lower center",ncols=8)
    save(fig,"exp2_online_blind_evolution")

    fig,axes = plt.subplots(2,3,figsize=(17,10.6),layout="constrained",height_ratios=[1.2,1])
    fig.suptitle("03    /    Novel-path localization     ·     120 m maps, seed 17     ·     Paired mean ATE below",x=.01,ha="left")
    top = max(s["localization"][d]["ate_m"][k]["mean"] for s in scenes for d in ("60","120") for k in METHODS)
    for i,(letter,s) in enumerate(zip("ABC",scenes)):
        ax,bar = axes[:,i]
        loc = s["trials"][0]["novel_path"]["120"]
        overlay(ax,i,True)
        ax.plot(*np.array(loc["truth"]).T,color="#112238",lw=3.3,label="True path",zorder=4)
        for k,c,label in zip(METHODS,COLORS,SHORT):
            ax.plot(*np.array(loc["trajectories"][k]).T,lw=1.7,color=c,label=label,zorder=5)
        ax.set(title="Scene "+letter,aspect="equal",xlabel="x (m)",ylabel="y (m)")
        ax.grid(alpha=.15)
        for d,shift,color in [("60",-.19,"#9db2ca"),("120",.19,"#007e78")]:
            v = [s["localization"][d]["ate_m"][k]["mean"] for k in METHODS]
            bars = bar.bar(np.arange(4)+shift,v,width=.36,color=color)
            bar.bar_label(bars,fmt="%.2f",padding=3,fontsize=10)
        bar.set(xticks=range(4),xticklabels=SHORT,ylabel="ATE (m)",ylim=(0,1.17*top))
        bar.set_axisbelow(True)
        bar.grid(axis="y",alpha=.2)
    fig.legend(handles=[Line2D([],[],color="#455766",ls="--",label="True walls"),
                        Line2D([],[],marker="o",mfc="none",mec="#158341",ls="",ms=10,label="True AP"),
                        *axes[0,0].lines,Patch(color="#9db2ca",label="60 m"),Patch(color="#007e78",label="120 m")],
               loc="outside lower center",ncols=9)
    save(fig,"exp3_novel_path_wall_aware")


def publish():
    path = OUT/"metrics.json"
    report = json.loads(path.read_text())
    aggregate(report)
    summary(report)
    figures(report)
    report["report_script_sha256"] = digest(Path(__file__))
    report["artifacts"] = {p.relative_to(OUT).as_posix():digest(p)
                           for p in [OUT/"summary.md", *sorted(FIG.glob("*.png"))]}
    path.write_text(json.dumps(report,allow_nan=False))
    print(report["audit"])


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--report"]):
        raise SystemExit("usage: run_wo03e_long_horizon.py [--report]")
    if not sys.argv[1:]:
        compute()
    publish()

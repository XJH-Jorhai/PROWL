"""Offline audit and figures. Run after scripts/run_wo03d_unified.py."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"outputs/experiments/wo03d_unified_embodied"
FIG = OUT/"figures"
KEYS = ["oracle_ap_active1", "oracle_ap_active2", "online_blind_active1", "online_blind_active2"]
LABELS = ["Known 2.4", "Known dual", "Blind 2.4", "Blind dual"]
METHODS = ["odom_only", "pure_tomo", "wall_aware_pure_tomo", "wall_aware_dualband"]
SHORT = ["Odom", "Tomo", "Wall", "Dual wall"]
COLORS = ["#5f7194", "#007d78", "#ce6026", "#7e47a2"]
LETTERS = "ABC"


def stats(rows):
    a = np.array(rows, float)
    if len(a)!=3 or not np.isfinite(a).all():
        raise ValueError(rows)
    return dict(mean=a.mean(axis=0).tolist(), sd=a.std(axis=0, ddof=1).tolist())


def audit(report):
    scenes = report["scenes"]
    if len(scenes)!=3:
        raise ValueError("Incomplete matrix")
    for name, scene in scenes.items():
        trials = scene["trials"]
        if [t["seed"] for t in trials]!=report["config"]["seeds"]:
            raise ValueError("Incomplete trials")
        with np.load(ROOT/"outputs/sim_scenes"/name/"scene_data.npz") as data:
            free = data["free_space_mask"]
        scene["aggregate"] = {}
        for key in KEYS:
            runs = [t["runs"][key] for t in trials]
            for run in runs:
                path = np.array(run["path"])
                assert len(path)==241 and np.all(np.abs(np.diff(path, axis=0)).sum(1)==1)
                assert free[tuple(path.T)].all() and not run["collisions"]
                assert run["samples"]==run["path"][::2]
                assert [f["edge"] for f in run["frames"]]==[60,120,180,240]
                for frame in run["frames"]:
                    sig = np.array(frame["sigma"]).reshape(-1, *free.shape)
                    assert sig.min()>=0 and not sig[:, *path[:frame["edge"]+1].T].any()
            scene["aggregate"][key] = [
                {metric:stats([run["frames"][i]["metrics"][metric] for run in runs])
                 for metric in runs[0]["frames"][i]["metrics"]} for i in range(4)]
        for t in trials:
            loc = t["novel_path"]
            cells = np.rint(np.array(loc["truth"])[:, ::-1]/.25-.5).astype(int)
            assert free[tuple(cells.T)].all() and not loc["collisions"]
            assert np.all(np.abs(np.diff(cells, axis=0)).sum(1)==1)
            sampled = set(tuple(p) for key in KEYS[:2] for p in t["runs"][key]["samples"])
            fraction = np.mean([tuple(q) not in sampled for q in cells])
            assert fraction>=.7 and fraction==loc["non_sample_fraction"]
        scene["localization"] = {metric:{k:stats([t["novel_path"][metric][k] for t in trials])
                                          for k in METHODS} for metric in ("ate_m","reduction_pct")}
    wood = list(scenes.values())[2]["probes"]["wood"]
    report["gates"] = dict(wood_gain=wood["p_greater"]<.05 and wood["mean_delta_db"]>0,
                           blind_ab=all(s["aggregate"][k][-1]["ap_rmse_m"]["mean"]<1
                                        and s["aggregate"][k][-1]["unvisited_wall_auc"]["mean"]>=.75
                                        for s in list(scenes.values())[:2] for k in KEYS[2:]))


def save(fig, stem):
    path = FIG/(stem+".png")
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    with Image.open(path) as img:
        assert abs(img.info["dpi"][0]-300)<.1
        img.verify()


def field(ax, frame, title):
    sig = np.array(frame["sigma"])
    if sig.ndim==3:
        sig = sig.mean(0)
    h, w = np.array(sig.shape)*.25
    im = ax.imshow(sig, origin="lower", extent=(0,w,0,h), cmap="magma", vmin=0, vmax=15,
                   interpolation="nearest")
    ax.set(title=title, xlabel="x (m)", ylabel="y (m)")
    return im


def maps(scenes):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), layout="constrained")
    fig.suptitle("01    |    Reconstructed attenuation at 60 m     /     known APs, seed 17", x=.01, ha="left")
    for j, (letter, s) in enumerate(zip(LETTERS, scenes)):
        for i, key in enumerate(KEYS[:2]):
            f = s["trials"][0]["runs"][key]["frames"][-1]
            im = field(axes[i,j], f, f"{letter}   /   {LABELS[i]}     ·     AUC {f['metrics']['unvisited_wall_auc']:.3f}")
    fig.colorbar(im, ax=axes[:,:3], label="Attenuation (dB/m)   ·   dual = band mean", shrink=.8)
    for ax, mat in zip(axes[:,3], ["concrete", "wood"]):
        values = np.array([t["runs"][KEYS[1]]["frames"][-1]["metrics"][mat+"_sigma"] for t in scenes[2]["trials"]])
        ax.bar([0,1], values.mean(0), color=COLORS[:2], width=.6)
        for row in values:
            ax.plot([0,1], row, "o-", lw=1, color="#283044", ms=4, markerfacecolor="white")
        ax.set(xticks=[0,1], xticklabels=["2.4 GHz", "5.2 GHz"], ylabel="Mean density (dB/m)",
               title="C   /   "+mat.capitalize()+"   ·   3 seeds")
    save(fig,"exp1_dualband_tomography")


def evolution(scenes):
    fig, axes = plt.subplots(3, 6, figsize=(22, 10), layout="constrained", width_ratios=[1,1,1,1,1.1,1.1])
    fig.suptitle("02    |    Blind dual-band flight     /     seed 17     •     cyan track, white AP estimates     /     curves average 3 seeds", x=.01, ha="left")
    for row, letter, s in zip(axes, LETTERS, scenes):
        run = s["trials"][0]["runs"][KEYS[3]]
        for ax, f in zip(row, run["frames"]):
            im = field(ax, f, f"{letter}    /    {f['edge']/4:.0f} m    ·    AP error {f['metrics']['ap_rmse_m']:.2f} m")
            track = (np.array(run["path"][:f["edge"]+1])[:, ::-1]+.5)*.25
            ax.plot(*track.T, color="#49dddd", lw=1.2)
            ax.scatter(*track[-1], color="#49dddd", s=28)
            ax.scatter(*np.array(f["ap_hat"]).T, marker="*", s=90, c="white", edgecolors="#181822", linewidth=.6)
        ap_ax = row[-2]
        for i, key in enumerate(KEYS):
            ap_ax.plot([15,30,45,60], [m["ap_rmse_m"]["mean"] for m in s["aggregate"][key]],
                       "o-" if i>=2 else "s--", color=COLORS[i], ms=4)
        ap_ax.set(title=letter+"    /    AP RMSE (m)", xlabel="Distance (m)", xticks=[15,30,45,60],
                  ylim=(-.2, max(5, 1.1*ap_ax.get_ylim()[1])))
        ap_ax.grid(alpha=.2)
        ax = row[-1]
        for i, key in enumerate(KEYS):
            ax.plot([15,30,45,60], [m["unvisited_wall_auc"]["mean"] for m in s["aggregate"][key]],
                    "o-" if i>=2 else "s--", color=COLORS[i], label=LABELS[i], ms=4)
        ax.set(title=letter+"    /    Unvisited wall AUC", xlabel="Distance (m)", xticks=[15,30,45,60], ylim=(.35,1))
        ax.grid(alpha=.2)
    axes[0,-1].legend(ncols=2, fontsize=8, loc="lower right")
    fig.colorbar(im, ax=axes[:,:4], location="bottom", shrink=.45, aspect=55, label="Band-mean attenuation (dB/m)")
    save(fig,"exp2_online_blind_evolution")


def tracks(scenes):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    fig.suptitle("03    |    Novel path     /     seed 17 tracks above, 3-seed ATE below", x=.01, ha="left")
    for j, (letter, s) in enumerate(zip(LETTERS, scenes)):
        loc = s["trials"][0]["novel_path"]
        ax, bar = axes[:,j]
        ax.plot(*np.array(loc["truth"]).T, color="#152236", lw=3, label="Truth")
        for i, key in enumerate(METHODS):
            ax.plot(*np.array(loc["trajectories"][key]).T, lw=1.4, color=COLORS[i], label=SHORT[i])
            values = [t["novel_path"]["ate_m"][key] for t in s["trials"]]
            bar.bar(i, np.mean(values), color=COLORS[i], width=.7)
            bar.scatter(i+np.array([-.12,0,.12]), values, s=22, facecolor="white", edgecolor="#243245")
        ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)", title="Scene "+letter)
        ax.grid(alpha=.2)
        bar.set(xticks=range(4), xticklabels=SHORT, ylabel="ATE (m)")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    for ax in axes[1]:
        ax.set_ylim(0, 1.1*max(v for s in scenes for t in s["trials"] for v in t["novel_path"]["ate_m"].values()))
    save(fig,"exp3_novel_path_wall_aware")


def probes(scenes):
    fig, axes = plt.subplots(1, 2, figsize=(10,4.6), layout="constrained")
    fig.suptitle("04    |    Scene C     /     paired cross-wall RSSI differences", x=.01, ha="left")
    for ax, (material, p) in zip(axes, scenes[-1]["probes"].items()):
        for i, pair in enumerate(zip(p["low_db"], p["high_db"])):
            ax.plot([0,1], pair, "o-", color=COLORS[i//9], alpha=.55, lw=1, ms=4,
                    label={0:"0.50 m",9:"0.75 m"}.get(i))
        ax.plot([0,1], p["medians_db"], "s-", color="#202538", lw=2.5, label="Median")
        ax.set(xticks=[0,1], xticklabels=["2.4 GHz","5.2 GHz"], xlim=(-.2,1.2),
               ylabel="Near minus far (dB)", title=material.capitalize()+"    /    18 pairs")
        ax.legend(fontsize=8, ncols=3)
    save(fig,"exp1_paired_wall_probes")


def summary(report):
    scenes = list(report["scenes"].values())
    lines = ["# WO-03d · 多频段被动 Wi-Fi 仿真", "",
             f"计算提交 `{report['commit']}`，{report['device']}。种子 17、43、89，表中为均值 ± 样本标准差。"
             "所有结果来自 Sionna RT 仿真，未做实测。位置单位 m，功率误差单位 dB。", "",
             "## 1　已知 AP 的主动层析", "",
             "|场景|频段|全图墙 AUC|未访墙 AUC|0.25 m IoU|联合 RMSE|2.4 RMSE|5.2 RMSE|",
             "|---|---|---|---|---|---|---|---|"]

    def fmt(value):
        return f"{value['mean']:.3f} ± {value['sd']:.3f}"

    def row(*values):
        lines.append("|"+"|".join(map(str, values))+"|")

    for letter, s in zip(LETTERS, scenes):
        for key, label in zip(KEYS[:2], LABELS):
            m = s["aggregate"][key][-1]
            row(letter, label, *(fmt(m[k]) if k in m else "—" for k in
                                 ["wall_auc","unvisited_wall_auc","wall_iou_025","radio_rmse_db","rmse24_db","rmse52_db"]))
    lines += ["", "墙评估去掉外壳一格，未访域排除全部已飞格点。双频用两场算术均值，容差 IoU 沿用 WO-03c 的对称匹配和 4 dB/m 阈值。"
              "每 0.5 m 接收一次，RMSE 在固定奇色可飞格点计算，联合列合并全部频段链路。各策略自选路线，未访域随轨迹变化。", "",
              "### C 场景材质对照", "", "|材质|单频未访 AUC|双频未访 AUC|双频场 2.4 / 5.2 均值 (dB/m)|5.2 / 2.4 比值|",
              "|---|---|---|---|---|"]
    c = scenes[-1]
    a, b = [c["aggregate"][k][-1] for k in KEYS[:2]]
    for mat in ("concrete", "wood"):
        k = "unvisited_"+mat+"_auc"
        row(mat, fmt(a[k]), fmt(b[k]), " / ".join(f"{x:.3f}" for x in b[mat+"_sigma"]["mean"]), fmt(b[mat+"_ratio"]))
    p = c["probes"]["wood"]
    lines += ["", "各材质仅与空气比较。比值先按各个种子计算材质区域两频段均值之比，再跨种子汇总。"
              "真值标签仅用于离线分组，未训练材质分类器。", "",
              f"WO-02 预设木墙 18 对近侧减远侧 RSSI 中位数为 {p['medians_db'][0]:.3f} 和 {p['medians_db'][1]:.3f} dB。"
              f"同一沿墙位置的 0.50/0.75 m 法向偏移取平均，9 个位置的配对差均值为 {p['mean_delta_db']:+.3f} dB，"
              f"单侧 Wilcoxon 符号秩检验 p={p['p_greater']:.6f}。相邻位置可能相关，显著性限于该探针。"
              "近远差混入传播距离与多径干涉，不能分离木材本征插损。有限视角下，较大的跨墙差也可能被分配至同一射线上的其他格点。", "",
              "## 2　在线盲飞与已知 AP 对照", "",
              "起点与探索位姿已知。模拟器仅返回当前格的 RSSI、CFR 起伏和局部 ±5 格通行反馈。已知外框，未知内部先按可达规划，遇阻改道。"
              "前 15 m 优先覆盖，盲飞用观测上包络反复重估 AP，随后以当前 AP 和场不确定性选择全局视点。"
              "AP 编号、跨频关联、高差和路径指数已知。每个截距初值和先验中心均在标称值附近独立均匀偏置 ±6 dB，标准差 15 dB。"
              "已知 AP 仅固定坐标，采用同样的截距不确定性。两种策略轨迹不同，已知 AP 不保证取得更高 AUC。", "",
              "|场景|策略|里程|AP RMSE|未访墙 AUC|联合 RSSI RMSE|2.4 RMSE|5.2 RMSE|", "|---|---|---|---|---|---|---|---|"]
    for letter, s in zip(LETTERS, scenes):
        for key, label in zip(KEYS, LABELS):
            for dist, m in zip([15,30,45,60], s["aggregate"][key]):
                row(letter, label, dist, *(fmt(m[k]) if k in m else "—" for k in
                                          ["ap_rmse_m","unvisited_wall_auc","radio_rmse_db","rmse24_db","rmse52_db"]))
    lines += ["", "## 3　陌生路径重访", "",
              "使用已知 AP 自建场隔离转移项。每种子共用起点、闭合轨迹、2 m 末端偏置、里程计增量、低频观测与粒子随机流。"
              "墙代价为自建密度的沿程积分加半格落点代价。双频同时改变地图、路径与观测维度，单频两行才直接隔离墙代价。"
              "无指纹残差。降幅先对每个种子与同轨里程计配对计算，负值表示恶化。", "",
              "|场景|方法|ATE (m)|降幅 (%)|三个种子 ATE (m)|", "|---|---|---|---|---|"]
    for letter, s in zip(LETTERS, scenes):
        for method in METHODS:
            row(letter, method, *(fmt(s["localization"][k][method]) for k in ("ate_m","reduction_pct")),
                " / ".join(f"{t['novel_path']['ate_m'][method]:.3f}" for t in s["trials"]))
    novelty = [t["novel_path"]["non_sample_fraction"] for s in scenes for t in s["trials"]]
    lines += ["", f"36 条 60 m 探索和 9 条重访真值轨迹逐边核验，碰撞数为零。相对单、双频建图采样并集，非采样比例 {min(novelty):.1%}–{max(novelty):.1%}。"
              "估计轨迹不受真值障碍裁剪。WO-03c 的纯层析新路降幅 A −20.4%、C +9.8%，B 未报告。"
              "本轮探索策略和新路筛选均已变化，历史数字仅供参照。错误墙峰可能持续压低正确粒子的权重，双频地图误差相关时叠加似然还可能过度自信。", "",
              "## 复核", "", "数据来自 data/manifests/sim_scenes_v1.json 与 sim_scenes_5ghz_v1.json。"
              "依次运行 simulation/generate_dualband_5ghz.py --verify、scripts/run_wo03d_unified.py。仅重新制图可运行 src/prowl_tomo/reporting.py。"
              "图 1–3 取固定首种子快照及三种子统计，图 4 为无噪声配对探针。逐种子轨迹、快照、门禁与环境见 metrics.json。"]
    if report["commit"].startswith("adc5cd4"):
        lines += ["", "## 结果解读", "",
              "双频在已知 AP 条件下小幅提高三个场景的未访 AUC。C 的木墙排序改善，但混凝土排序下降。"
              "B 的容差 IoU 下降，说明排序提升并不保证固定阈值下的墙体轮廓改善。"
              "双频盲飞在 A 减小 AP 误差却降低墙 AUC，在 B 则相反。C 的 AP 误差和未访 AUC 均未达到 A/B 的门槛。"
              "多房间遮挡下，接收截距、AP 距离和穿墙损耗可以互相补偿，路径不同也会改变交叉射线覆盖。", "",
              "单频墙惩罚只在 B 降低了平均 ATE。C 的种子 17 在两种单频方法下均明显失效，另两个种子的单频墙惩罚均有改善。"
              "双频墙约束在三场景的均值都劣于单频纯层析。三次重复不足以支持跨场景稳定增益。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def publish():
    path = OUT/"metrics.json"
    report = json.loads(path.read_text())
    audit(report)
    report["manifests"] = {name:hashlib.sha256((ROOT/"data/manifests"/name).read_bytes()).hexdigest()
                           for name in ("sim_scenes_v1.json", "sim_scenes_5ghz_v1.json")}
    report["reporting_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":9, "axes.titlesize":10, "axes.titleweight":"bold",
                         "axes.spines.top":False, "axes.spines.right":False,
                         "figure.titlesize":15, "figure.titleweight":"bold", "text.color":"#192c42"})
    scenes = list(report["scenes"].values())
    for draw in (maps, evolution, tracks, probes):
        draw(scenes)
    summary(report)
    report["sha256"] = {f.relative_to(OUT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in [OUT/"summary.md", *sorted(FIG.glob("*.png"))]}
    path.write_text(json.dumps(report, allow_nan=False))
    print(report["gates"])


if __name__ == "__main__":
    publish()

"""WO-03g. Reconstruct from WO-03e sampled links, audit WO-03f fields, score offline."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import run_wo03d_unified as base
import run_wo03f_arena as arena
from prowl_tomo.baselines_external import Survey,fit_rti,fit_r07,predict_rti,predict_r07
from prowl_tomo.metrics import map_scores

CFG = json.loads((ROOT/"configs/experiments_wo03g.yaml").read_text())
OUT = ROOT/"outputs/experiments/wo03g_external_baselines"
FIG = OUT/"figures/wo03g_external_baselines_arena.png"
METHODS = ["classic_rti_2010","r07_inverse_k_vis","prowl_pixel_tv","prowl_masked_inr","prowl_pnp_prior"]
NAMES = ["Classic RTI","R07 inverse k","Pixel-TV","Masked-Ray INR","Zero-shot PnP"]
METRICS = ["unvisited_wall_auc","obstacle_f1","wall_iou_025","free_iou","air_false_alarm_rate","radio_rmse_db"]
MATERIAL = ["unvisited_concrete_auc","unvisited_wood_auc"]
EXTRA = ["classic_rti_2010_24","r07_inverse_k_vis_24","rti_h1","rti_h1_24",
         "r07_all_fixed","r07_all_segmented","r07_focus_segmented","r07_raw_focus","r07_raw_focus_24"]


def common_free_iou(pred,truth,decided):
    union = ((~pred|~truth)&decided).sum()
    if not union:
        raise ValueError("No decided free cells")
    return float((~pred & ~truth & decided).sum()/union)


def score_map(score,threshold,pred,reference,visited,truth,material,decided=None):
    if not np.isfinite(score).all() or not np.isfinite(pred).all() or score[visited].any():
        raise ValueError("invalid reconstruction")
    m = map_scores(pred,reference,score,truth,material,dict(occupancy_threshold_db_per_m=threshold),visited)
    inside = np.s_[1:-1,1:-1]
    wall = score[inside]>=threshold
    air = ~truth[inside] & ~visited[inside]
    m["air_false_alarm_rate"] = float(wall[air].mean())
    for key in ("concrete_db_per_m","wood_db_per_m","concrete_wood_ratio"):
        m.pop(key,None)
    if decided is not None:
        m["r07_decided_free_iou"] = common_free_iou(wall,truth[inside],decided[inside])
        m["decided_fraction"] = float(decided[inside].mean())
    return m


def reconstruct(s,seed):
    fits = {}
    low = replace(s,rssi=s.rssi[:,:,:1])
    for h1,name in [(False,METHODS[0]),(True,"rti_h1")]:
        mono,dual = fit_rti(s,CFG["rti"],seed,h1)
        fits[name+"_24"] = mono
        fits[name] = dual
    fits[METHODS[1]] = fit_r07(s,CFG["r07"])
    fits[METHODS[1]+"_24"] = fit_r07(low,CFG["r07"])
    fits["r07_all_fixed"] = fit_r07(s,CFG["r07"],focus=False)
    fits["r07_all_segmented"] = fit_r07(s,CFG["r07"],"segmented",False)
    fits["r07_focus_segmented"] = fit_r07(s,CFG["r07"],"segmented",True)
    fits["r07_raw_focus"] = fit_r07(s,dict(CFG["r07"],raw_rssi=True))
    fits["r07_raw_focus_24"] = fit_r07(low,dict(CFG["r07"],raw_rssi=True))
    return fits


def evaluate(s,links,fits,previous,data):
    d = data[0]
    held = d["free_space_mask"] & (np.indices(s.visited.shape).sum(0)%2==1)
    rc = np.argwhere(held)
    xy = (rc[:,::-1]+.5)*s.step
    ref = np.stack([a["rssi_dbm"][:,held].T for a in data],axis=-1)
    truth,material = d["internal_obstacle_mask"],d["material_id_grid"]
    results = {}
    for name,f in fits.items():
        is_r07 = name.startswith("r07")
        predictor = predict_r07 if is_r07 else predict_rti
        prediction = predictor(s,f,xy)
        bands = prediction.shape[-1]
        metrics = score_map(f["score"],f["threshold"],prediction,ref[:,:,:bands],
                            s.visited,truth,material,f.get("decided"))
        record = dict(metrics=metrics,score=f["score"],threshold=f["threshold"],bands=bands,
                      diagnostics=f["diagnostics"],reference=f["reference"])
        if is_r07:
            record["occupancy_grid"] = np.where(f["decided"],np.where(f["score"]>.5,0,255),127)
        else:
            record["native_voxels"] = f["native"].T.reshape(bands,*s.visited.shape)
        results[name] = record
    for k,old_key in zip(METHODS[2:],arena.METHODS):
        old = previous["methods"][old_key]
        field = links.xy.new_tensor(old["sigma"])
        power = links.xy.new_tensor(old["power"])
        pred = links.predict(field,power,links.xy.new_tensor(xy)).cpu().numpy()
        reference = ref.transpose(0,2,1).reshape(len(xy),-1)
        score = field.mean(0).cpu().numpy()
        m = score_map(score,4.,pred,reference,s.visited,truth,material)
        for metric in METRICS+([*MATERIAL] if "unvisited_wood_auc" in m else []):
            np.testing.assert_allclose(m[metric],old["metrics"][metric],rtol=0,atol=1e-5)
        results[k] = dict(metrics=m,score=score,threshold=4.,bands=2)
    return results


def compute():
    if arena.git("status","--porcelain"):
        raise RuntimeError("Commit inputs first")
    paths = dict(wo03e=arena.SOURCE,wo03f=arena.OUT/"metrics.json",
                 r07_pdf=ROOT/"docs/literature/files/R07__2024__Inverse-k-Visibility.pdf")
    if any(arena.sha(p)!=CFG[k] for k,p in paths.items()):
        raise ValueError("Archive identity mismatch")
    source,prior = [json.loads(paths[k].read_text()) for k in ("wo03e","wo03f")]
    report = dict(commit=arena.git("rev-parse","HEAD"),config=CFG,source_commits=[source["commit"],prior["commit"]],
                  python=sys.version,numpy=np.__version__,scipy=scipy.__version__,torch=str(torch.__version__),
                  manifests=source["manifests"],scenes={})
    OUT.mkdir(parents=True,exist_ok=True)
    for name,scene in source["scenes"].items():
        data = base.load(name)
        section = report["scenes"][name] = dict(trials=[])
        for t,previous in zip(scene["trials"],prior["scenes"][name]["trials"],strict=True):
            run = t["runs"]["oracle_ap_active2"]
            links,_,identity = arena.replay(run,data,t["seed"],source["config"])
            if previous["seed"]!=t["seed"] or identity!=previous["input_sha256"]:
                raise ValueError("Non-paired observations")
            rx,ap,y,visited = [v.cpu().numpy() for v in (links.xy,links.ap,links.observed,links.visited)]
            s = Survey(rx.astype(float),ap.astype(float),y.reshape(len(rx),2,-1).transpose(0,2,1).astype(float),
                       visited,links.step,links.dz,links.exponent)
            fits = reconstruct(s,t["seed"])
            methods = evaluate(s,links,fits,previous,data)
            section["trials"].append(dict(seed=t["seed"],input_sha256=identity,methods=methods))
            print(name,t["seed"],{k:[round(methods[k]["metrics"][m],3) for m in METRICS]
                                  for k in METHODS[:2]},flush=True)
            (OUT/"metrics.json").write_text(json.dumps(report,default=base.encode,allow_nan=False))



TITLES = ["未访墙 AUC ↑","障碍 F1 ↑","容差 IoU ↑","自由 IoU ↑","空气误报率 ↓","RSSI RMSE (dB) ↓"]
VARIANTS = ["RTI 2.4","R07 2.4","RTI H1 双频","RTI H1 2.4","R07 全 AP 固定",
            "R07 全 AP 分段","R07 聚焦分段","R07 原始 RSSI 双频","R07 原始 RSSI 2.4"]


def audit(report):
    if len(report["scenes"])!=3 or report["config"]!=CFG:
        raise ValueError("Experiment mismatch")
    previous = json.loads((arena.OUT/"metrics.json").read_text())
    for name,section in report["scenes"].items():
        trials = section["trials"]
        if [t["seed"] for t in trials]!=[17,43,89]:
            raise ValueError("Seed matrix")
        agg = section["aggregate"] = {}
        for t,source in zip(trials,previous["scenes"][name]["trials"],strict=True):
            if t["input_sha256"]!=source["input_sha256"] or set(t["methods"])!=set(METHODS+EXTRA):
                raise ValueError("Pairing")
        for k in METHODS+EXTRA:
            rows = [t["methods"][k]["metrics"] for t in trials]
            required = METRICS+(MATERIAL if name.startswith("scene_c") else [])
            if k.startswith("r07"):
                required += ["r07_decided_free_iou","decided_fraction"]
            agg[k] = {}
            for m in required:
                values = np.array([row[m] for row in rows])
                if not np.isfinite(values).all() or min(values)<0 or (m!="radio_rmse_db" and max(values)>1):
                    raise ValueError((name,k,m,values))
                agg[k][m] = dict(mean=float(values.mean()),sd=float(values.std(ddof=1)))
            if k.startswith("r07"):
                counts = np.array([t["methods"][k]["diagnostics"]["mapped_counts"] for t in trials])
                agg[k]["mapped_k_total"] = counts.sum(0).tolist()
        section["best_main"] = {m:(min if m in METRICS[-2:] else max)(METHODS,key=lambda k:agg[k][m]["mean"])
                                for m in METRICS}
    report["checks"] = dict(paired_tracks=9,dual_main=45,extra_runs=9*len(EXTRA),finite=True,
                            input_hash_match=True,prowl_rescore_atol=1e-5)


def summary(report):
    lines = ["# WO-03g · 已知 AP 同轨无线建图对照", "",
             f"本地算法复现与适配，计算提交 `{report['commit']}`。全部表内指标均来自本机 Sionna RT 仿真。"
             "未复现实物采集，也未取得原作者程序。每个场景 3 个配对种子（17、43、89），下列数值为均值 ± 样本标准差。", "",
             "## 双频五方法主表", "",
             "粗体标记各场景五方法的最优均值。R07 标注 † 的 RSSI 误差来自额外拟合的读出器。"
             "主表自由 IoU 在完整内部域计算，R07 另列论文判定域。没有用测试墙体评分选择主表版本。", ""]
    scenes = list(report["scenes"].values())

    def row(*cells):
        lines.append("|"+"|".join(map(str,cells))+"|")

    def table(headers):
        row(*headers)
        row(*(["---"]*len(headers)))

    def fmt(x):
        return f"{x['mean']:.3f} ± {x['sd']:.3f}"

    def scores(keys,labels,highlight):
        table(["场景","方法",*TITLES])
        for letter,s in zip("ABC",scenes):
            for k,label in zip(keys,labels):
                values = []
                for m in METRICS:
                    val = fmt(s["aggregate"][k][m])
                    if highlight and s["best_main"][m]==k:
                        val = "**"+val+"**"
                    values.append(val)
                row(letter,label+(" †" if k.startswith("r07") else ""),*values)
    scores(METHODS,NAMES,True)
    lines += ["", "## 外部基线单频与实现差异", "",
              "2.4 表示只用低频，同一条双频航线只取其 2.4 GHz 列，其他均为双频。单频 RMSE 只评低频。"
              "H1 采用论文差分正则，原始 RSSI 版不做距离补偿。其余 R07 对照分别改变使用的 AP 数量或射线证据模型。", ""]
    scores(EXTRA,VARIANTS,False)
    lines += ["", "## Scene C 分材质未访 AUC", ""]
    table(["方法","混凝土","木隔断"])
    for k,label in zip(METHODS+EXTRA,NAMES+VARIANTS):
        row(label,*(fmt(scenes[-1]["aggregate"][k][m]) for m in MATERIAL))
    lines += ["", "## R07 判定域与射线组成", "",
              "原文式 (10)–(13) 仅在双方已判定格计算自由 IoU。仿真真值全已知，预测为 127 的格点被排除。"
              "覆盖率是参与判定的内部格点比例。k 计数按三种子合计，统计实际参与投票的射线，非真值穿墙次数。", ""]
    table(["场景","方法","判定域自由 IoU","覆盖率","全域自由 IoU","k=0 / 1 / 2"])
    for letter,s in zip("ABC",scenes):
        for k,label in zip(METHODS+EXTRA,NAMES+VARIANTS):
            if k.startswith("r07"):
                a = s["aggregate"][k]
                row(letter,label,*(fmt(a[m]) for m in ("r07_decided_free_iou","decided_fraction","free_iou")),
                    " / ".join(map(str,a["mapped_k_total"])))
    lines += ["", "## 结果解读", ""]
    for letter,s in zip("ABC",scenes):
        best = s["best_main"]
        auc,f1,iou,free,far,rmse = [NAMES[METHODS.index(best[m])] for m in METRICS]
        counts = s["aggregate"][METHODS[1]]["mapped_k_total"]
        lines.append(f"- 场景 {letter} 的未访墙 AUC 最高为 {auc}，F1 最高为 {f1}，容差 IoU 最高为 {iou}，"
                     f"RSSI RMSE 最低为 {rmse}。{free} 的自由 IoU 最高，{far} 的空气误报率最低。"
                     f"R07 聚焦射线中 {counts[0]}/{sum(counts)} 判为 k=0。")
    lines += ["", "### 主表 RTI 选参记录", ""]
    table(["场景","种子","λ (m)","δ (m)","α","三折 RMSE (dB)","2.4 / 5.2 GHz 换算系数"])
    for letter,s in zip("ABC",scenes):
        for t in s["trials"]:
            d = t["methods"][METHODS[0]]["diagnostics"]
            row(letter,t["seed"],d["lambda_m"],d["delta_m"],d["alpha"],f"{d['cv_rmse_db']:.3f}",
                " / ".join(f"{v:.3f}" for v in d["scale"]))
    lines += ["", "R07 采用最强 AP 时，许多远端穿墙链路未投票。未判定格在全域二值化时按非墙处理，空气占比又很高。"
              "因此高自由 IoU、低误报率可能伴随极低的墙 F1。判定域 IoU 同样必须结合覆盖率阅读。"
              "全 AP 结果检验这种取舍，分段估计还受稀疏交点、聚类误差和混合材质影响。"
              "RTI 的连续排序与固定阈值分割是不同问题。三种子不能支持普遍优越或统计显著性结论。", "",
              "## 输入和公平性", "",
              "WO-03e 每条已知 AP 双频轨迹为 120 m、480 步、241 次接收。沿用原接收器及噪声流，逐条核对 WO-03f 的轨迹、"
              "RSSI、AP、初始截距、CFR 起伏和全部已飞格点哈希。外部重建只接收采样位置、带噪 RSSI、已知 AP、已访掩码及距离模型。"
              "各方法共享 RSSI，Pixel-TV 和以其为起点的 PnP 沿用 WO-03f 的 CFR 起伏加权，其他方法未使用 CFR。"
              "我方三种方法从存档场和截距重算，六项及材质指标与 WO-03f 的绝对差不超过 1e-5。PnP 使用评分后修订、合成集校准的版本，"
              "本次复用相同场景，不能当作新场景独立验证。", "",
              "全图去掉外壳一格。空气误报率分母为未飞内部空气格。材质 AUC 各自与空气比较。容差 IoU 沿用双向 0.25 m 匹配。"
              "RSSI 留出集为所有奇色可飞格点，采样点均为偶色。留出链路只供事后评分。双频 RMSE 合并两个频段的所有链路。", "",
              "## Classic RTI 的复现边界", "",
              "Wilson & Patwari，[IEEE TMC 9(5), 621–632 (2010)](https://doi.org/10.1109/TMC.2009.174)，"
              "[作者稿公式](https://citeseerx.ist.psu.edu/document?doi=8f6346cdd72f5c01dcf953d4f7da6ac496ebd86e&repid=rep1&type=pdf)。"
              "式 (9) 椭圆内权重为 1/√d，严格小于 d+λ 才入选。平面端点重合时行置零。"
              "原实验用静态网络及空场校准提取变化量。本基准无空场，按已采数据对每 AP、每频段的距离补偿 RSSI 取 85% 分位作参考，"
              "再减去补偿观测得到有符号损耗。路径损耗用已知 0.7 m 高差与指数 2，椭圆保持二维。", "",
              "按工单主表将式 (20) 单位方差指数协方差 C 与 Tikhonov 结合。用 Cholesky 求 C Wᵀ(W C Wᵀ+αI)⁻¹ΔP，"
              "等价于工单闭式解，随后非负截断、已飞硬零。论文 §4.2 式 (29) 使用水平与竖直一阶差分惩罚，另列 H1 版。"
              "同一接收位置的重复样本、AP 和频段按组三折交叉验证，训练折内重估参考，仅用验证折 RSSI RMSE 选择 λ、δ 和 α。"
              "网格 λ=0.007/0.025/0.08 m，δ=0.3/1.3 m，α=0.1/1/10/100。各折保留共同的已飞几何约束。"
              "单频只按低频误差选参；双频共享超参、各频段单独解算后平均。每次选参与损失曲线见 JSON。", "",
              "椭圆系数不直接等于 dB/m。只在已采链路上，逐频段以最小二乘将格点均值乘平面射线长度匹配原生 W 输出，"
              "得到正比例换算，再按统一 4 dB/m 阈值分割。换算只用于墙图，留出 RSSI 用原生椭圆正向模型。", "",
              "## R07 的复现边界", "",
              "Kim 等，[Autonomous Robots 50, 17 (2026)](https://doi.org/10.1007/s10514-026-10243-w)。"
              "实现依据本地 R07__2024__Inverse-k-Visibility.pdf，即 [arXiv v2](https://arxiv.org/pdf/2408.07757v2) 第 4–7 页 §IV–V、"
              "第 8 页式 (10)–(13) 与第 9 页三类设置。§IV 算法 1 需要稠密 k 图。本基准采用 §V 稀疏算法 2，绝不对未测格查询 RSSI。", "",
              "主表按工单扣除距离趋势，使用最近三次滑动均值，每 12 个接收位置在当前数据前缀上重新聚类，最后一批用剩余样本。"
              "以各 AP 各频段的补偿功率 85% 分位为基准，双频平均损耗，三类一维 K-Means 排序，以相邻中心中点划分 k=0/1/2。"
              "聚类对当前块回填，射线交点只取先前真实采样格。双频按原始 RSSI 的频段均值选择最强 AP，单频直接取最强。"
              "另列不扣距离、直接聚类平滑 RSSI 的对照。无激光雷达对齐、无标签定阈值，地图已共用物理坐标。", "",
              "规则 1 以正文自由语义为准，轨迹硬置自由。初始未知 127，k=0 给射线内部格负证据，k≥1 给正证据。"
              "按已测交点分段，同 k 邻接端点间再给一次负证据，按算法 2 的固定步长抵消。累积对数几率经 sigmoid 得占据分数，"
              "大于 0.5 为墙，等于 0.5 保持未知。全域二值图将未知并入非墙。", "",
              "第 6 页式 (6) 按印刷形式在中点为零，与正文和图 6 的中点峰值相反。分段对照采用正文与图 6–7 的解释。"
              "Δk=0 视作自由，其他段取 |Δk| 个等间距高斯峰，标准差为每峰段长的 1/6。短段按段长平方倒数加权，"
              "自由证据单位权重，按式 (7) 逆方差方式融合。负增量按绝对值处理。这些尺度、窗口与冲突处理属于本地适配。"
              "另列所有 AP 都投票的版本，未从结果反选主表。", "",
              "† 原文没有连续 RSSI 预测器。按二值图每条射线连续墙段数，在已测链路拟合每频段非负单墙损耗及各 AP 截距，"
              "再在留出格前向预测。20 MHz Sionna 多径、绕墙路径和 Scene C 木隔断会破坏固定单墙损耗假设。", "",
              "仅作来源区分，R07 第 10 页表 I 的六项作者实测自由 IoU 范围为 0.8321–0.9627，来自 TurtleBot3 和 LiDAR 对齐环境，"
              "未写入横评。第 12 页表 III 报告较大累积里程计噪声下失败。", "",
              "## 能力矩阵", "",
              "限本地实现和已经验证的能力。两张频段图不能单独证明材质可辨。此次固定真实探索位姿与 AP，未施加漂移。", ""]
    table(["方法","连续 RSSI 前向预测","双频与材质","未知 AP 反演","里程计漂移"])
    for cells in [
        ("RTI","可，椭圆模型","分频场，未验证材质分类","否","未建模"),
        ("R07","仅附加读出器","双频融合 k，无材质输出","否","原文有失败案例"),
        ("Pixel-TV","可，射线积分","分频场，可比较比值，未分类","WO-03e 同底座支持","可接重访滤波，收益不稳定"),
        ("Masked-Ray INR","可，射线积分","分频场，未验证分类","本实现否","未验证"),
        ("PnP","可，射线积分","分频场，未验证分类","本实现否","未验证")]:
        row(*cells)
    lines += ["", "运行 scripts/run_wo03g_external_baselines.py 复算，--report 只读已有单次结果重建统计和图。"
              "图中地图固定种子 17，柱高为三种子均值。输入清单、哈希、配置和逐次诊断见 metrics.json。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def figure(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from PIL import Image

    FIG.parent.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"text.color":"#172f46","axes.labelcolor":"#243a54",
                         "axes.titlesize":12,"axes.titleweight":"bold","axes.spines.top":False,
                         "axes.spines.right":False})
    fig = plt.figure(figsize=(21,14),layout="constrained")
    grid = fig.add_gridspec(5,30,height_ratios=[1,1,1,.19,1.13])
    fig.suptitle("Dual-band indoor reconstruction    /    120 m, known APs     ·     Maps show seed 17, bars average 3 seeds",
                 x=.01,ha="left",fontsize=18,weight="bold")
    colors = ["#52688d","#ac5933","#09867e","#8656a2","#ce9032"]
    halo = [pe.withStroke(linewidth=2.4,foreground="#0f2038",alpha=.88)]
    scenes = list(report["scenes"].values())
    for i,(name,section) in enumerate(report["scenes"].items()):
        d = base.load(name)[0]
        for j,(key,label) in enumerate(zip(METHODS,NAMES)):
            ax = fig.add_subplot(grid[i,j*6:j*6+6])
            field = np.array(section["trials"][0]["methods"][key]["score"])
            h,w = np.array(field.shape)*.25
            im = ax.imshow(field,origin="lower",extent=(0,w,0,h),interpolation="nearest",
                           cmap="cividis" if j==1 else "magma",vmin=0,vmax=1 if j==1 else 15)
            if j==1:
                occ = im
            contour = ax.contour(d["grid_x_m"],d["grid_y_m"],d["internal_obstacle_mask"].astype(float),
                                 levels=[.5],colors="white",linewidths=1.1,linestyles=[(0,(3,2))])
            contour.set_path_effects(halo)
            for color,width in [("#102034",3.6),("#80ff54",1.9)]:
                ax.scatter(*d["ap_xyz_m"][:,:2].T,s=114,facecolors="none",edgecolors=color,linewidths=width)
            ax.set(xticks=np.arange(0,w+1,3),yticks=range(0,11,2))
            if i==0:
                ax.set_title(label,pad=8,color=colors[j])
            if j==0:
                ax.set_ylabel("Scene "+"ABC"[i]+"   /   y (m)",weight="bold")
            if i==2:
                ax.set_xlabel("x (m)")
    fig.colorbar(im,cax=fig.add_subplot(grid[3,1:14]),orientation="horizontal",
                 label="RTI and PROWL   /   band-mean attenuation (dB/m)",extend="max")
    fig.colorbar(occ,cax=fig.add_subplot(grid[3,16:29]),orientation="horizontal",
                 label="R07   /   occupancy score     ·     0.5 = unknown",ticks=[0,.25,.5,.75,1])
    labels = ["Unvisited wall AUC","Obstacle F1","Tolerance IoU","Free IoU","Air false-alarm rate","RSSI RMSE (dB) *"]
    for j,(m,title) in enumerate(zip(METRICS,labels,strict=True)):
        ax = fig.add_subplot(grid[4,j*5:j*5+5])
        values = np.array([[s["aggregate"][k][m]["mean"] for s in scenes] for k in METHODS])
        for l,row in enumerate(values):
            bars = ax.bar(np.arange(3)+(l-2)*.17,row,width=.16,color=colors[l])
            ax.bar_label(bars,fmt="%.2f" if j==5 else "%.3f",rotation=90,fontsize=8,padding=3)
        ax.set(title=title,xticks=range(3),xticklabels=list("ABC"),ylim=(0,1.28*values.max()))
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
    handles = [Line2D([],[],ls="--",color="white",path_effects=halo,label="True walls"),
               Line2D([],[],ls="",marker="o",mfc="none",mec="#2ac446",ms=10,mew=2,label="True AP")]
    handles += [Patch(color=c,label=n) for c,n in zip(colors,NAMES)]
    handles.append(Line2D([],[],ls="",label="* R07 uses an added wall-count readout"))
    fig.legend(handles=handles,loc="outside lower center",ncols=8,frameon=False)
    fig.savefig(FIG,dpi=300,facecolor="white")
    plt.close(fig)
    with Image.open(FIG) as image:
        if abs(image.info["dpi"][0]-300)>.1:
            raise ValueError("Image DPI")
        print(image.size,image.info["dpi"])
        image.verify()


def publish():
    p = OUT/"metrics.json"
    report = json.loads(p.read_text())
    if arena.sha(arena.SOURCE)!=CFG["wo03e"] or arena.sha(arena.OUT/"metrics.json")!=CFG["wo03f"]:
        raise ValueError("Archive changed")
    audit(report)
    summary(report)
    figure(report)
    report["artifacts"] = {f.relative_to(OUT).as_posix():arena.sha(f) for f in [OUT/"summary.md",FIG]}
    report["report_script_sha256"] = arena.sha(Path(__file__))
    p.write_text(json.dumps(report,allow_nan=False))
    print(report["checks"])


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--report"]):
        raise SystemExit("usage: run_wo03g_external_baselines.py [--report]")
    if not sys.argv[1:]:
        compute()
    publish()

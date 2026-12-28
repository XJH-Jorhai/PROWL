"""WO-03f. Train without opening any test-scene data, then perform paired replay."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from prowl_tomo.inr_field import Links, fit_inr
from prowl_tomo.pnp_prior import SmallUNet, train_prior, refine, synthetic, calibrate
from prowl_tomo.rf_field import RadioField
from prowl_tomo.metrics import map_scores

CFG = json.loads((ROOT/"configs/experiments_wo03f.yaml").read_text())
OUT = ROOT/"outputs/experiments/wo03f_representation_arena"
WEIGHTS = OUT/"pnp_prior.pt"
SOURCE = ROOT/"outputs/experiments/wo03e_long_horizon_120m/metrics.json"
METHODS = ["pixel_tv","masked_ray_inr","pnp_neural_prior"]


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train():
    device = torch.cuda.get_device_name()
    if "5080" not in device:
        raise RuntimeError(device)
    state,info = train_prior(CFG["synthetic"],"cuda")
    info.update(commit=git("rev-parse","HEAD"),device=device,torch=str(torch.__version__),
                config=CFG["synthetic"])
    OUT.mkdir(exist_ok=True,parents=True)
    torch.save(dict(state=state,training=info),WEIGHTS)
    print("synthetic prior",info["best_epoch"],info["seconds"],sha(WEIGHTS),flush=True)



def replay(run, data, seed, cfg):
    from run_wo03d_unified import sensors
    if len(run["path"])!=481 or run["path"][::2]!=run["samples"]:
        raise ValueError("Invalid WO-03e track")
    receive,_ = sensors(data,seed)
    obs,std = map(np.array,zip(*(receive(tuple(q)) for q in run["samples"])))
    visited = np.zeros(data[0]["free_space_mask"].shape,bool)
    visited[tuple(np.array(run["path"]).T)] = True
    xy = (np.array(run["samples"])[:,::-1]+.5)*cfg["step_m"]
    ap = np.array(run["initial_xy"])
    p0 = np.array(run["initial_p0"])
    if not np.isfinite(obs).all() or not np.isfinite(std).all():
        raise ValueError("invalid observed links")
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device="cuda")
    links = Links(tensor(xy),tensor(ap),tensor(obs),torch.as_tensor(visited,device="cuda"),
                  tensor(p0),cfg["step_m"],cfg["ray_samples"],cfg["dz_m"],
                  cfg["path_exponent"],cfg["p0_prior_sd_db"])
    identity = {k:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
                for k,a in dict(track=np.array(run["path"],dtype="<i4"),rssi_dbm=obs,
                                visited=visited,ap=ap,p0=p0,spread=std).items()}
    return links,std,identity


def pixel_tv(links, path, spread, cfg, seed):
    """Replay the original optimizer and Bayesian bootstrap, never fit to an archived map."""
    model = RadioField(tuple(links.visited.shape),links.ap.cpu().numpy(),cfg,seed,"cpu",
                       initial_p0=links.initial.cpu().numpy(),bands=2)
    model.prior.copy_(links.initial.cpu())
    xy,observed = links.xy.cpu().numpy(),links.observed.cpu().numpy()
    for edge in range(cfg["coverage_edges"],len(path),cfg["replan_edges"]):
        n = edge//cfg["sample_every_edges"]+1
        steps = cfg["checkpoint_steps"] if edge in cfg["checkpoints_edges"] else cfg["field_steps"]
        model.fit(xy[:n],observed[:n],spread[:n],steps,visited_cells=path[:edge+1])
    return (model.field().detach().mean(0).to(links.xy.device),
            model.power.detach().mean(0).to(links.xy.device),{})


def reconstruct(links, path, spread, cfg, seed, prior, threshold):
    # No scene handle, reference fields, labels or unobserved RF enter this function.
    baseline = pixel_tv(links,path,spread,cfg,seed)
    inr = fit_inr(links,CFG["inr"],seed)
    pnp = refine(links,baseline[0],baseline[1],prior,CFG["pnp"])
    consensus = refine(links,baseline[0],baseline[1],prior,CFG["pnp"],soft_threshold=threshold)
    return dict(zip(METHODS,(baseline,inr,consensus))),pnp


@torch.no_grad()
def evaluate(links, result, data, cfg):
    sigma,power,details = result
    if (not torch.isfinite(sigma).all() or not torch.isfinite(power).all()
            or sigma.min()<0 or sigma[:,links.visited].count_nonzero()):
        raise ValueError("Invalid reconstruction")
    d = data[0]
    free = d["free_space_mask"]
    held = free & (np.indices(free.shape).sum(0)%2==1)
    xy = (np.argwhere(held)[:,::-1]+.5)*links.step
    pred = links.predict(sigma,power,links.xy.new_tensor(xy)).cpu().numpy()
    ref = np.concatenate([band["rssi_dbm"][:,held].T for band in data],axis=1)
    density = sigma.mean(0).cpu().numpy()
    visited = links.visited.cpu().numpy()
    truth = d["internal_obstacle_mask"]
    m = map_scores(pred,ref,density,truth,d["material_id_grid"],cfg,visited)
    inside = np.s_[1:-1,1:-1]
    detected = density[inside]>=cfg["occupancy_threshold_db_per_m"]
    wall = truth[inside]
    tp = int((wall & detected).sum())
    air = ~wall & ~visited[inside]
    flyable = free[inside] & ~visited[inside]
    m.update(air_false_alarm_rate=float(detected[air].mean()),
             flyable_false_alarm_rate=float(detected[flyable].mean()),
             false_alarm_count=int(detected[air].sum()),air_count=int(air.sum()),
             wall_precision=tp/max(int(detected.sum()),1),wall_recall=tp/int(wall.sum()),
             observed_rmse_db=float((links.predict(sigma,power)-links.observed).square().mean().sqrt()))
    return dict(metrics=m,sigma=sigma.cpu().tolist(),power=power.cpu().tolist(),diagnostics=details)


def arena():
    import run_wo03d_unified as base
    torch.set_num_threads(1)
    if sha(SOURCE)!=CFG["source_sha256"]:
        raise ValueError("WO-03e source mismatch")
    record = json.loads(SOURCE.read_text())
    cfg = record["config"]
    package = torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    info = package["training"]
    if info["config"]!=CFG["synthetic"] or len(info["geometry"])!=360:
        raise ValueError("incompatible training provenance")
    prior = SmallUNet()
    prior.load_state_dict(package["state"])
    prior.cuda().eval().requires_grad_(False)
    calibration = calibrate(prior,CFG["synthetic"],CFG["support_calibration"])
    print("Synthetic calibration",calibration,flush=True)
    report = dict(calibration=calibration,commit=git("rev-parse","HEAD"),source_commit=record["commit"],config=CFG,
                  manifests=record["manifests"],weights_sha256=sha(WEIGHTS),training=info,
                  python=sys.version,numpy=np.__version__,cuda=torch.version.cuda,scenes={})
    for name,section in record["scenes"].items():
        data = base.load(name)
        entries = []
        report["scenes"][name] = dict(trials=entries)
        geometry = hashlib.sha256(data[0]["internal_obstacle_mask"].tobytes()).hexdigest()
        if any(m["sha256"]==geometry for m in info["geometry"]):
            raise ValueError("Geometry overlap")
        for t in section["trials"]:
            seed = t["seed"]
            run = t["runs"][CFG["track"]]
            links,spread,identity = replay(run,data,seed,cfg)
            results,raw_prior = reconstruct(links,run["path"],spread,cfg,seed,prior,
                                            calibration["soft_threshold"])
            original = run["frames"][-1]
            actual = results[METHODS[0]][0].cpu().numpy()
            difference = float(np.max(abs(actual-np.array(original["sigma"]))))
            if difference>1e-4:
                raise ValueError(f"WO-03e replay differs by {difference}")
            scores = {k:evaluate(links,v,data,cfg) for k,v in results.items()}
            for metric in ("unvisited_wall_auc","wall_iou_025","obstacle_f1","radio_rmse_db"):
                np.testing.assert_allclose(scores[METHODS[0]]["metrics"][metric],original["metrics"][metric],atol=1e-4)
            entries.append(dict(seed=seed,input_sha256=identity,observations=241,
                                visited_cells=int(links.visited.sum()),replay_max_difference=difference,
                                methods=scores,first_pass_pnp=evaluate(links,raw_prior,data,cfg)))
            print(name,seed,[[round(v["metrics"][m],4) for m in
                             ("air_false_alarm_rate","obstacle_f1","wall_iou_025","radio_rmse_db")]
                             for v in scores.values()],flush=True)
    (OUT/"metrics.json").write_text(json.dumps(report,allow_nan=False))
    if sha(WEIGHTS)!=report["weights_sha256"] or sha(SOURCE)!=CFG["source_sha256"]:
        raise ValueError("Input changed")


LABELS = ["Pixel-TV","Masked-Ray INR","Zero-shot PnP"]
METRICS = ["unvisited_wall_auc","obstacle_f1","wall_iou_025","air_false_alarm_rate",
           "wall_precision","wall_recall","radio_rmse_db","observed_rmse_db"]
COLORS = ["#526a8b","#d26828","#007e79"]
FIG = OUT/"figures"


def summarize(report):
    from scipy.stats import binomtest
    effect = CFG["effect"]
    passed = {k:[] for k in METHODS[1:]}
    if len(report["scenes"])!=3:
        raise ValueError("Incomplete scene matrix")
    for letter,section in zip("ABC",report["scenes"].values()):
        trials = section["trials"]
        if [t["seed"] for t in trials]!=[17,43,89]:
            raise ValueError("Incomplete seeds")
        section["aggregate"] = {}
        for method in METHODS:
            rows = [t["methods"][method]["metrics"] for t in trials]
            if not all(set(METRICS)<=set(row) for row in rows):
                raise ValueError("Missing metrics")
            section["aggregate"][method] = {k:dict(mean=float(np.mean([row[k] for row in rows])),
                                                   sd=float(np.std([row[k] for row in rows],ddof=1)))
                                            for k in rows[0]}
        section["comparisons"] = {}
        for method in METHODS[1:]:
            result = {}
            for metric in METRICS:
                a,b = [np.array([t["methods"][k]["metrics"][metric] for t in trials])
                       for k in (METHODS[0],method)]
                delta = b-a
                sign = -1 if metric in ("air_false_alarm_rate","radio_rmse_db","observed_rmse_db") else 1
                wins = int((delta*sign>0).sum())
                n = int((delta!=0).sum())
                result[metric] = dict(delta=float(delta.mean()),wins=wins,
                                      p_one_sided=binomtest(wins,n,alternative="greater").pvalue if n else 1.)
                if metric=="air_false_alarm_rate":
                    result[metric]["relative_reduction"] = float(-delta.mean()/a.mean())
            qualifying = []
            for metric in ("air_false_alarm_rate","obstacle_f1","wall_iou_025"):
                val = result[metric]
                improvement = (val["relative_reduction"]>=effect["relative_far_reduction"]
                               if metric=="air_false_alarm_rate" else val["delta"]>=effect["absolute_f1_or_iou_gain"])
                if improvement and val["wins"]>=effect["min_paired_wins"]:
                    qualifying.append(metric)
            result["qualifying_metrics"] = qualifying
            result["heldout_warning"] = result["radio_rmse_db"]["delta"]>effect["heldout_warning_db"]
            section["comparisons"][method] = result
            if qualifying:
                passed[method].append(letter)
    report["effect_gate"] = dict(scenes=passed,passed=any(len(v)>=2 for v in passed.values()))


def summary(r):
    info = r["training"]
    scenes = list(r["scenes"].values())
    lines = ["# WO-03f · 同轨双频墙体重建", "",
             f"计算提交 `{r['commit']}`，训练提交 `{info['commit']}`。仅为仿真结果。"
             "每个场景采用 WO-03e 已知 AP 双频的 17、43、89 三个种子，均值 ± 样本标准差。", "",
             "## 三方对照", "",
             "|场景|方法|未访 AUC|F1|容差 IoU|空气误报率|精确率|召回率|留出 RMSE (dB)|观测 RMSE (dB)|",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def row(*values):
        lines.append("|"+"|".join(map(str,values))+"|")

    def fmt(item):
        return f"{item['mean']:.3f} ± {item['sd']:.3f}"

    for letter,s in zip("ABC",scenes):
        for method,label in zip(METHODS,LABELS):
            row(letter,label,*(fmt(s["aggregate"][method][m]) for m in METRICS))
    lines += ["", "## Scene C 材质分组", "", "|方法|混凝土未访 AUC|木墙未访 AUC|","|---|---|---|"]
    for k,label in zip(METHODS,LABELS):
        row(label,*(fmt(scenes[2]["aggregate"][k][m]) for m in ("unvisited_concrete_auc","unvisited_wood_auc")))
    lines += ["", "## 配对效应与门禁", "",
              "工单未给出显著性阈值。计算前在配置中固定实际改善标准，要求同一方法至少两个场景满足下列任一项，且该项至少两个种子方向一致。"
              "空气误报率相对下降至少 20%，或 F1、容差 IoU 任一绝对提高至少 0.03。留出 RMSE 均值增加超过 1 dB 单独警示。"
              "每场景仅三对样本，单侧精确符号检验最小 p=0.125，无法证明 p<0.05。以下只报告实际效应，正的误报降幅表示改善。", "",
              "|场景|方法|误报相对降幅|ΔF1|ΔIoU|Δ留出 RMSE (dB)|达到实际门槛的指标|","|---|---|---|---|---|---|---|"]
    for letter,s in zip("ABC",scenes):
        for k,label in zip(METHODS[1:],LABELS[1:]):
            c = s["comparisons"][k]
            row(letter,label,f"{c['air_false_alarm_rate']['relative_reduction']:+.1%}",
                *(f"{c[m]['delta']:+.3f}" for m in ("obstacle_f1","wall_iou_025","radio_rmse_db")),
                ", ".join(c["qualifying_metrics"]) or "—")
    lines += ["", "按上述标准，G2 "+("通过" if r["effect_gate"]["passed"] else "未通过")+"。"
              "空气误报率与召回率应联合解读。平滑或收缩衰减场可能同时抹掉弱墙和空气亮点。"
              "射线约束主要反映沿程积分，重建位置不同仍可能产生相近的 RSSI。", "",
              "## 首轮 PnP 与修订说明", "",
              "首轮按普通凸组合注入 U-Net 输出，INR 只在 B、首轮 PnP 只在 C 达到实际门槛。"
              "看到首轮结果后增加保守去噪，以下保留原算法同轨复算结果。新方案未用 A/B/C 训练或选择数值参数，"
              "但方案修订发生在首次评分之后，仍需独立新场景确认。", "",
              "|场景|首轮未访 AUC|首轮 F1|首轮 IoU|首轮误报率|首轮精确率|首轮召回率|首轮留出 RMSE (dB)|",
              "|---|---|---|---|---|---|---|---|"]
    for letter,s in zip("ABC",scenes):
        row(letter,*(f"{np.mean([t['first_pass_pnp']['metrics'][m] for t in s['trials']]):.3f}" for m in METRICS[:-1]))
    lines += ["", f"冻结同一权重，用合成验证集平均 F0.5 最大化选择 {r['calibration']['soft_threshold']:.1f} dB/m 的软阈值。"
              "修订版取物理场与软阈值后先验的逐格较小值作为去噪建议，新增支撑只能来自物理更新。"
              "每轮用已采链路闭式更新发射截距。三法最终墙判定阈值始终相同。"
              "修订同时改变收缩规则和截距更新，不能把差异全部归因于网络。", "",
              "## 输入、训练与隔离", "",
              "WO-03e 保留轨迹和快照。用原始接收器按采样顺序重放 241 次接收，沿用每个种子的两条噪声流。"
              "三法共用 481 个轨迹位置形成的已访掩码、相同 AP 和初始截距。每条输入的 SHA256 见 metrics.json。"
              "基线逐次重放 WO-03e 的横纵基函数、TV、CFR 权重与自助采样优化。"
              f"九次重放与存档终点场最大绝对差为 {max(t['replay_max_difference'] for s in scenes for t in s['trials']):.3g} dB/m。", "",
              "INR 用 Fourier 坐标编码和三层宽度 112 的 SiLU 网络。接收点与 AP 相同的重复观测和两个频段一起分组，约 20% 留作早停验证。"
              "梯度仅来自可见链路、已访硬零约束、L1 和截距先验。", "",
              f"先验由 {info['device']} 用 {info['seconds']:.1f} 秒生成数据并训练。320 个合成户型训练，40 个独立户型验证，"
              f"共 {sum(m['oblique']>0 for m in info['geometry'])} 个包含斜向墙段。按验证损失选择第 {info['best_epoch']} 轮。"
              "独立生成器随机设置网格尺寸、间距、门洞、柱体、3–4 个 AP 及 3–15 dB/m 材质。"
              "使用简化线积分和空间相关衰落，经非负加速梯度反演构造粗场。训练只使用合成数据，未读取 Sionna 测试几何。"
              "冻结 U-Net 后，以同轨 Pixel-TV 为起点交替三次物理拟合和先验去噪。混合系数仅按已采链路 RMSE 回退。", "",
              "评价使用双频平均场，去掉外壳一格。≥4 dB/m 判为墙。误报率分母是未访内部空气格，含净空安全边距，另存可飞格的误报率。"
              "精确率、召回率与 F1 采用精确格点，IoU 采用 0.25 m 对称容差。留出 RSSI 只在奇色可飞格点评分。"
              "所有模型完成后才读取真值墙和留出链路进行评分，图中真值仅作离线叠加。", "",
              "图 1 固定展示种子 17 的场，柱高为三种子均值。图 2 来自合成训练集。"
              "运行 scripts/run_wo03f_arena.py 完成全流程，--reuse-prior 复用权重，--report 仅制图与汇总。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")

def figures(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from PIL import Image
    from run_wo03d_unified import load
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.titlesize":13,"axes.titleweight":"bold",
                         "axes.spines.top":False,"axes.spines.right":False,"figure.titlesize":18,
                         "figure.titleweight":"bold","text.color":"#172f46","axes.labelcolor":"#27425a"})
    halo = [pe.withStroke(linewidth=2.4,foreground="#122334",alpha=.85)]
    wall = Line2D([],[],color="white",ls="--",path_effects=halo,label="True walls")
    ap = Line2D([],[],marker="o",mfc="none",mec="#37bf49",mew=2,ms=10,ls="",label="True AP")

    def heat(ax,field,truth,xy,step,title,small=False):
        h,w = field.shape
        im = ax.imshow(field,origin="lower",extent=(0,w*step,0,h*step),interpolation="nearest",
                       cmap="magma",vmin=0,vmax=15)
        contour = ax.contour((np.arange(w)+.5)*step,(np.arange(h)+.5)*step,truth.astype(float),
                             levels=[.5],colors="white",linewidths=.85 if small else 1.1,
                             linestyles=[(0,(3,2))])
        contour.set_path_effects(halo)
        for color,lw in [("#142834",3.5),("#79ff54",1.8)]:
            ax.scatter(*xy.T,s=65 if small else 125,facecolors="none",edgecolors=color,linewidths=lw)
        ax.set_title(title,pad=7)
        if small:
            ax.set(xticks=[],yticks=[])
        else:
            ax.set(xticks=np.arange(0,w*step+1,3),yticks=np.arange(0,h*step+1,2))
        return im

    def save(fig,stem):
        path = FIG/(stem+".png")
        fig.savefig(path,dpi=300,facecolor="white")
        plt.close(fig)
        with Image.open(path) as image:
            if abs(image.info["dpi"][0]-300)>.1 or min(image.size)<2000:
                raise ValueError(path)
            print(path.name,image.size)
            image.verify()

    fig = plt.figure(figsize=(15.4,15.4),layout="constrained")
    grid = fig.add_gridspec(4,12,height_ratios=[1,1,1,.85])
    fig.suptitle("01    /    Dual-band tomography     ·     120 m, known APs     ·     Maps show seed 17",x=.02,ha="left")
    for i,(name,s) in enumerate(report["scenes"].items()):
        d = load(name)[0]
        for j,k in enumerate(METHODS):
            ax = fig.add_subplot(grid[i,4*j:4*j+4])
            v = s["trials"][0]["methods"][k]
            title = ["Pixel-TV","Route A   /   Masked-Ray INR","Route B   /   Zero-Shot PnP Prior"][j] if not i else ""
            im = heat(ax,np.mean(v["sigma"],axis=0),d["internal_obstacle_mask"],d["ap_xyz_m"][:,:2],.25,title)
            if j==0:
                ax.set_ylabel("Scene "+"ABC"[i]+"    /    y (m)",weight="bold")
            if i==2:
                ax.set_xlabel("x (m)")
    fig.colorbar(im,ax=fig.axes[:9],label="Band-mean attenuation (dB/m)",shrink=.74,extend="max",aspect=44)
    panels = [("unvisited_wall_auc","Unvisited wall AUC"),("wall_iou_025","Tolerance IoU"),
              ("obstacle_f1","Obstacle F1"),("air_false_alarm_rate","Air false-alarm rate")]
    for j,(metric,title) in enumerate(panels):
        ax = fig.add_subplot(grid[3,3*j:3*j+3])
        values = np.array([[s["aggregate"][k][metric]["mean"] for s in report["scenes"].values()] for k in METHODS])
        for l,row in enumerate(values):
            bars = ax.bar(np.arange(3)+.26*(l-1),row,width=.24,color=COLORS[l])
            ax.bar_label(bars,fmt="%.3f",fontsize=9,rotation=90,padding=3)
        ax.set(title=title,xticks=range(3),xticklabels=list("ABC"),ylim=(0,values.max()*1.36))
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    fig.legend(handles=[wall,ap]+[Patch(color=c,label=k+"   (mean, n=3)") for c,k in zip(COLORS,LABELS)],
               loc="outside lower center",ncols=5,frameon=False)
    save(fig,"wo03f_representation_arena")

    info = report["training"]
    pool = [m for m in info["geometry"][:CFG["synthetic"]["train"]] if m["oblique"] and m["pillars"]>=2]
    examples = np.random.default_rng(306).choice(pool,4,replace=False)
    net = SmallUNet()
    net.load_state_dict(torch.load(WEIGHTS,map_location="cpu",weights_only=True)["state"])
    net.eval().requires_grad_(False)
    fig = plt.figure(figsize=(15,13),layout="constrained")
    grid = fig.add_gridspec(4,4,height_ratios=[1,1,1,.9])
    fig.suptitle("02    /    Synthetic training check     ·     Oblique walls and multiple pillars",x=.02,ha="left")
    for j,meta in enumerate(examples):
        x,y,m = synthetic(meta["seed"])
        if meta!=m:
            raise ValueError("Synthetic replay mismatch")
        predicted = net(torch.tensor(x[None]))[0].numpy()
        for i,(a,label) in enumerate(zip([y,x[:2],predicted],["Clean target","Coarse inversion","U-Net output"])):
            ax = fig.add_subplot(grid[i,j])
            step = m["spacing"]
            xy = (np.array(m["ap_yx"])[:,::-1]+.5)*step
            title = f"Seed {m['seed']}    /    {len(xy)} APs" if i==0 else ""
            im = heat(ax,10*a.mean(0),y[0]>0,xy,step,title,True)
            if j==0:
                ax.set_ylabel(label,weight="bold")
    fig.colorbar(im,ax=fig.axes[:12],label="Band-mean attenuation (dB/m)",shrink=.75,extend="max",aspect=40)
    ax = fig.add_subplot(grid[3,:])
    curves = np.array(info["history"])
    for i,label in enumerate(["Training  ·  320 layouts","Validation  ·  40 layouts"]):
        ax.plot(np.arange(1,len(curves)+1),curves[:,i],lw=2.4,color=COLORS[i],label=label)
    ax.axvline(info["best_epoch"],color=COLORS[2],ls="--",label=f"Selected epoch {info['best_epoch']}")
    ax.set(xlabel="Epoch",ylabel="Weighted MSE   /   normalized density")
    ax.grid(alpha=.2)
    ax.legend(loc="upper right",ncols=3,frameon=True)
    fig.legend(handles=[wall,ap],loc="outside lower center",ncols=2,frameon=False)
    save(fig,"wo03f_pnp_training_check")


def publish():
    path = OUT/"metrics.json"
    report = json.loads(path.read_text())
    if sha(WEIGHTS)!=report["weights_sha256"] or sha(SOURCE)!=CFG["source_sha256"]:
        raise ValueError("Provenance mismatch")
    summarize(report)
    summary(report)
    figures(report)
    report["report_script_sha256"] = sha(Path(__file__))
    report["artifacts"] = {f.relative_to(OUT).as_posix():sha(f)
                           for f in [OUT/"summary.md",*sorted(FIG.glob("*.png"))]}
    path.write_text(json.dumps(report,allow_nan=False))
    print(report["effect_gate"])

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-prior",action="store_true")
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    if not args.report:
        if git("status","--porcelain"):
            raise RuntimeError("Commit inputs first")
        if not args.reuse_prior:
            train()
        arena()
    publish()

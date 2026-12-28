"""WO-03h. Select on procedural validation only, then freeze and replay the paired arena."""
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import run_wo03d_unified as base
import run_wo03f_arena as arena
from prowl_tomo.rf_field import RadioField,ray_loss,los_gate,los_penalty
from prowl_tomo.inr_field import fit_inr
from prowl_tomo.pnp_prior import layout,refine,SmallUNet

CFG = json.loads((ROOT/"configs/experiments_wo03h.yaml").read_text())
OUT = ROOT/"outputs/experiments/wo03h_los_carving"
FIG = OUT/"figures/wo03h_los_carving_ablation.png"
PATHS = dict(wo03e=arena.SOURCE,wo03f=arena.OUT/"metrics.json",
             wo03g=ROOT/"outputs/experiments/wo03g_external_baselines/metrics.json",weights=arena.WEIGHTS)
PAIRS = ["pixel_tv","masked_inr","pnp_prior"]
KEYS = [name+suffix for name in PAIRS for suffix in ("","_los")]+["r07"]
LABELS = ["Pixel-TV","Pixel-TV + LoS","Masked INR","Masked INR + LoS","PnP","PnP + LoS","R07"]
METRICS = ["air_false_alarm_rate","obstacle_f1","wall_iou_025","unvisited_wall_auc",
           "free_iou","wall_precision","wall_recall","radio_rmse_db"]
MATERIAL = ["unvisited_concrete_auc","concrete_recall","unvisited_wood_auc","wood_recall"]


def synthetic_scores(meta,settings,cfg):
    """One batched, paired physical inversion per synthetic validation layout."""
    clean,info = layout(meta["seed"])
    if info!=meta:
        raise ValueError("Geometry mismatch")
    rng = np.random.default_rng([meta["seed"],308])
    step = info["spacing"]
    wall = clean[0]>0
    free = np.argwhere(~wall)
    rx = free[rng.choice(len(free),241,replace=False)]
    visited = np.zeros_like(wall)
    visited[tuple(rx.T)] = True
    n = len(settings)
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device="cuda")
    xy = tensor((rx[:,::-1]+.5)*step)
    ap = tensor((np.array(info["ap_yx"])[:,::-1]+.5)*step)
    # Use a finer forward quadrature than the inverse and spatially correlated fading.
    truth = ray_loss(tensor(clean)[None],xy,ap[None],step,128)
    fade = gaussian_filter(rng.normal(size=(2,len(ap),*wall.shape)),(0,0,1.7,1.7))
    fade *= rng.uniform(1.5,4.)/fade.std()
    noise = fade[:,:,rx[:,0],rx[:,1]].reshape(-1,len(rx)).T+rng.normal(0,1.,truth.shape[1:])
    observed = -truth+tensor(noise)[None]
    # Work in distance-compensated coordinates: true free intercept is zero.
    prior = tensor(rng.uniform(-6,6,(1,1,2*len(ap))))
    power = torch.nn.Parameter(prior.expand(n,-1,-1).clone())
    pixels = torch.nn.Parameter(tensor(np.zeros((n,2,*wall.shape))))
    mask = torch.as_tensor(visited,device="cuda")
    opt = torch.optim.Adam([dict(params=[pixels],lr=.24),dict(params=[power],lr=.045)])
    args = {k:tensor([c[k] for c in settings])[:,None,None] for k in settings[0]}
    for _ in range(cfg["steps"]):
        opt.zero_grad(set_to_none=True)
        sigma = pixels.masked_fill(mask,0)
        attenuation = ray_loss(sigma,xy,ap[None].expand(n,-1,-1),step,64)
        residual = power-attenuation-observed
        data = F.huber_loss(residual,torch.zeros_like(residual),delta=4.,reduction="none")
        cost = data+los_penalty(power,observed,attenuation,args)
        tv = sum(sigma.diff(dim=d).abs().mean((1,2,3)) for d in (2,3))
        loss = cost.mean((1,2))+.4*tv+.32*sigma.mean((1,2,3))+.5*((power-prior)/15).square().mean((1,2))
        loss.sum().backward()
        opt.step()
        with torch.no_grad():
            pixels.clamp_(min=0)
    pred = pixels.detach().mean(1).cpu().numpy()>=4
    tp = (pred & wall).sum((1,2))
    return np.stack([pred[:,~wall & ~visited].mean(1),2*tp/(pred.sum((1,2))+wall.sum()),tp/wall.sum()],axis=1)


def choose(training):
    cfg = CFG["selection"]
    settings = [dict(tau_los=t,s_los=cfg["s_los"],lambda_los=w,beta_asym=b)
                for t,w,b in itertools.product(cfg["tau_los"],cfg["lambda_los"],cfg["beta_asym"])]
    settings.insert(0,dict(tau_los=0,s_los=1,lambda_los=0,beta_asym=1))
    cases = training["geometry"][training["config"]["train"]:]
    if len(cases)!=40:
        raise ValueError("Expected WO-03f validation split")
    scores = np.stack([synthetic_scores(m,settings,cfg) for m in cases])
    means = scores.mean(0)
    valid = [i for i,(_,f1,recall) in enumerate(means) if i and
             f1>=cfg["min_f1_ratio"]*means[0,1] and recall>=cfg["min_recall_ratio"]*means[0,2]]
    if not valid:
        raise ValueError("No admissible synthetic setting")
    index = min(valid,key=lambda i:(means[i,0],-means[i,1]))
    return dict(selected=settings[index],index=index,candidates=settings,admissible=valid,
                columns=["far","f1","recall"],means=means,per_layout=scores,seeds=[m["seed"] for m in cases])


def carved_pixel(links,path,spread,cfg,seed,los):
    # Match the exact sequence of WO-03f bootstrap draws and prefix projections.
    model = RadioField(tuple(links.visited.shape),links.ap.cpu().numpy(),cfg,seed,"cpu",
                       initial_p0=links.initial.cpu().numpy(),bands=2)
    model.prior.copy_(links.initial.cpu())
    xy,observed = links.xy.cpu().numpy(),links.observed.cpu().numpy()
    for edge in range(cfg["coverage_edges"],len(path),cfg["replan_edges"]):
        n = edge//cfg["sample_every_edges"]+1
        steps = cfg["checkpoint_steps"] if edge in cfg["checkpoints_edges"] else cfg["field_steps"]
        model.fit(xy[:n],observed[:n],spread[:n],steps,visited_cells=path[:edge+1],los=los)
    return (model.field().detach().mean(0).to(links.xy.device),
            model.power.detach().mean(0).to(links.xy.device),{})


def reconstruct(links,path,spread,cfg,seed,prior,threshold,los):
    out = {}
    for suffix,option in [("",None),("_los",los)]:
        if option is None:
            px = arena.pixel_tv(links,path,spread,cfg,seed)
        else:
            px = carved_pixel(links,path,spread,cfg,seed,option)
        out["pixel_tv"+suffix] = px
        out["masked_inr"+suffix] = fit_inr(links,arena.CFG["inr"],seed,los=option)
        out["pnp_prior"+suffix] = refine(links,px[0],px[1],prior,arena.CFG["pnp"],
                                         soft_threshold=threshold,los=option)
    return out


def materials(score,threshold,data,metrics):
    for mid,mat in enumerate(("concrete","wood"),1):
        region = data["internal_obstacle_mask"] & (data["material_id_grid"]==mid)
        if region.any():
            metrics[mat+"_recall"] = float((score[region]>=threshold).mean())


def r07(reference,data):
    score = np.asarray(reference["score"])
    m = reference["metrics"].copy()
    detected = score>=reference["threshold"]
    truth = data["internal_obstacle_mask"][1:-1,1:-1]
    pred = detected[1:-1,1:-1]
    tp = int((pred & truth).sum())
    m.update(wall_precision=tp/max(1,int(pred.sum())),wall_recall=tp/int(truth.sum()))
    materials(score,reference["threshold"],data,m)
    return dict(metrics=m,source="WO-03g r07_inverse_k_vis")


def evaluate(fits,links,data,cfg,previous,external,los):
    methods = {}
    for k,result in fits.items():
        row = arena.evaluate(links,result,data,cfg)
        field,power,_ = result
        materials(field.mean(0).cpu().numpy(),4.,data[0],row["metrics"])
        if k.endswith("_los"):
            excess = links.free_path(power)-links.observed
            gate = los_gate(excess,los)
            row["mean_gate"] = gate.reshape(len(gate),2,-1).mean((0,2)).tolist()
        methods[k] = row
    deviations = {}
    for k,fkey,gkey in zip(PAIRS,arena.METHODS,["prowl_pixel_tv","prowl_masked_inr","prowl_pnp_prior"]):
        row = methods[k]
        old = previous["methods"][fkey]
        g = external["methods"][gkey]
        deviations[k] = dict(field_max_abs=float(np.max(np.abs(np.array(row["sigma"])-old["sigma"]))),
                             power_max_abs=float(np.max(np.abs(np.array(row["power"])-old["power"]))),
                             f_metrics=max(abs(row["metrics"][m]-old["metrics"][m]) for m in METRICS),
                             g_metrics=max(abs(row["metrics"][m]-g["metrics"][m]) for m in METRICS if m in g["metrics"]))
    methods["r07"] = r07(external["methods"]["r07_inverse_k_vis"],data[0])
    return methods,deviations


def compute():
    if arena.git("status","--porcelain"):
        raise RuntimeError("Commit inputs first")
    if {k:arena.sha(p) for k,p in PATHS.items()}!=CFG["inputs"]:
        raise ValueError("Input identity mismatch")
    torch.set_num_threads(1)
    package = torch.load(PATHS["weights"],map_location="cpu",weights_only=True)
    selection = choose(package["training"])
    print("Frozen on synthetic validation",selection["selected"],selection["means"][[0,selection["index"]]],flush=True)
    e,f,g = [json.loads(PATHS[k].read_text()) for k in ("wo03e","wo03f","wo03g")]
    prior = SmallUNet()
    prior.load_state_dict(package["state"])
    prior.cuda().eval().requires_grad_(False)
    report = dict(commit=arena.git("rev-parse","HEAD"),config=CFG,selection=selection,
                  sources=[d["commit"] for d in (e,f,g)],manifests=e["manifests"],
                  python=sys.version,numpy=np.__version__,torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(),scenes={})
    OUT.mkdir(parents=True,exist_ok=True)
    for name,scene in e["scenes"].items():
        data = base.load(name)
        section = report["scenes"][name] = dict(trials=[])
        for t,previous,external in zip(scene["trials"],f["scenes"][name]["trials"],g["scenes"][name]["trials"],strict=True):
            run = t["runs"]["oracle_ap_active2"]
            links,spread,identity = arena.replay(run,data,t["seed"],e["config"])
            if not identity==previous["input_sha256"]==external["input_sha256"]:
                raise ValueError("Pairing mismatch")
            fits = reconstruct(links,run["path"],spread,e["config"],t["seed"],prior,
                               f["calibration"]["soft_threshold"],selection["selected"])
            methods,deviations = evaluate(fits,links,data,e["config"],previous,external,selection["selected"])
            section["trials"].append(dict(seed=t["seed"],methods=methods,input_sha256=identity,deviations=deviations))
            print(name,t["seed"],deviations,flush=True)
            (OUT/"metrics.json").write_text(json.dumps(report,default=base.encode,allow_nan=False))


def audit(report):
    torch.set_num_threads(1)
    e,f,g = [json.loads(PATHS[k].read_text()) for k in ("wo03e","wo03f","wo03g")]
    if list(report["scenes"])!=list(e["scenes"]) or len(report["scenes"])!=3 or report["config"]!=CFG:
        raise ValueError("Incomplete scenes or changed configuration")
    wins = dict.fromkeys(PAIRS,0)
    drift = {}
    # Reference generated with the same single-thread CPU inputs at 4a0fc1b.
    digest = hashlib.sha256()
    net = SmallUNet()
    net.load_state_dict(torch.load(PATHS["weights"],map_location="cpu",weights_only=True)["state"])
    for i,(name,section) in enumerate(report["scenes"].items()):
        trials = section["trials"]
        data = base.load(name)
        if [t["seed"] for t in trials]!=[17,43,89]:
            raise ValueError("Seed mismatch")
        for t,et,ft,gt in zip(trials,e["scenes"][name]["trials"],f["scenes"][name]["trials"],
                              g["scenes"][name]["trials"],strict=True):
            links,_,identity = arena.replay(et["runs"]["oracle_ap_active2"],data,t["seed"],e["config"])
            if not identity==t["input_sha256"]==ft["input_sha256"]==gt["input_sha256"]:
                raise ValueError("Replay mismatch")
            if t["methods"]["r07"]!=r07(gt["methods"]["r07_inverse_k_vis"],data[0]):
                raise ValueError("Reference mismatch")
            for k in KEYS[:-1]:
                row = t["methods"][k]
                x = np.asarray(row["sigma"])
                if x.min()<0 or not np.isfinite(x).all() or x[:,links.visited.cpu().numpy()].any():
                    raise ValueError("Invalid attenuation")
            local = replace(links,**{key:x.cpu() for key,x in vars(links).items() if torch.is_tensor(x)})
            pixel = ft["methods"]["pixel_tv"]
            replay = (fit_inr(local,arena.CFG["inr"],t["seed"]),
                      refine(local,torch.tensor(pixel["sigma"]),torch.tensor(pixel["power"]),net,
                             arena.CFG["pnp"],soft_threshold=f["calibration"]["soft_threshold"]))
            for fit in replay:
                for value in fit[:2]:
                    digest.update(value.numpy().tobytes())
            for k,fk,gk in zip(PAIRS,arena.METHODS,["prowl_pixel_tv","prowl_masked_inr","prowl_pnp_prior"]):
                old = ft["methods"][fk]
                args = tuple(links.xy.new_tensor(old[m]) for m in ("sigma","power"))
                m = arena.evaluate(links,(*args,{}),data,e["config"])["metrics"]
                if m!=old["metrics"] or any(m[j]!=v for j,v in gt["methods"][gk]["metrics"].items() if j in m):
                    raise ValueError("Archived control scoring changed")
                if k=="pixel_tv" and any(t["deviations"][k].values()):
                    raise ValueError("CPU Pixel-TV replay changed")
                t.setdefault("fresh_controls",{}).setdefault(k,t["methods"][k])
                materials(args[0].mean(0).cpu().numpy(),4.,data[0],m)
                t["methods"][k] = dict(old,metrics=m,source="WO-03f default forward replay")
                for j,v in t["deviations"][k].items():
                    d = drift.setdefault(k,{})
                    d[j] = max(d.get(j,0),v)
        agg = section["aggregate"] = {}
        for k in KEYS:
            agg[k] = {}
            for m in METRICS+(MATERIAL if i==2 else []):
                a = np.array([t["methods"][k]["metrics"][m] for t in trials])
                if not np.isfinite(a).all() or a.min()<0 or (m!="radio_rmse_db" and a.max()>1):
                    raise ValueError(m)
                agg[k][m] = dict(mean=float(a.mean()),sd=float(a.std(ddof=1)))
        changes = section["paired"] = {}
        for k in PAIRS:
            before,after = agg[k],agg[k+"_los"]
            delta = {m:after[m]["mean"]-before[m]["mean"] for m in before}
            reduction = -delta[METRICS[0]]/before[METRICS[0]]["mean"]
            changes[k] = dict(delta=delta,relative_far_reduction=reduction)
            wins[k] += int(reduction>=CFG["min_far_reduction"])
    reference = "2c4aa934b3fa233d96ee63c1d4ad6840a8b0f91f2cfa61c5be41da52a5101e14"
    if digest.hexdigest()!=reference:
        raise ValueError("Default CPU outputs differ from 4a0fc1b on the reference environment")
    report["checks"] = dict(cpu_inr_pnp_sha256=reference,cpu_parent="4a0fc1b",paired_tracks=9,projected_finite_maps=54,archive_rescore_exact=27,
                            fresh_fit_max_abs=drift,scenes_far_down_20pct=wins)


def summary(r):
    selection = r["selection"]
    p = selection["selected"]
    check = r["checks"]
    lines = ["# WO-03h · 非对称 LoS 自由空间雕刻", "",
             "120 m 双频 Sionna RT 仿真，已知 AP。每场景使用种子 17、43、89，逐轨复用 481 个位置、241 次观测、噪声、已访掩码、AP、P0 初值和离散度。"
             "每组先重建后评分。表内为均值 ± 样本标准差，三种子仅作描述性对比。", "",
             "## 选参与机制", "",
             f"仅在 WO-03f 留出的 40 个程序化户型上做 150 步粗反演。在合成 F1 和召回分别保留至少 90% 和 75% 的候选中取平均空气误报率最低者，平局优先 F1。"
             f"在加载测试场景前固定 τ={p['tau_los']} dB，s={p['s_los']} dB，λ={p['lambda_los']}，β={p['beta_asym']}。", ""]
    for label,index in [("合成原版",0),("合成入选",selection["index"])]:
        far,f1,recall = selection["means"][index]
        lines.append(f"- {label}误报率 {far:.3%}，F1 {f1:.4f}，召回 {recall:.4f}。")
    lines += ["", "令 D = Pfree − Pobs，A 为非负射线积分。额外损失为 (β−1) Huber(max(A−D,0)) + λ sigmoid((τ−D)/s) A。"
              "门控随可学习的 P0 更新。INR 只对可见链路求梯度，PnP 从对应 Pixel-TV 场出发，在每轮物理步使用相同开关，冻结 WO-03f 先验。", "",
              "## 同轨结果", "",
              "每格预测取双频均值，墙阈值 4 dB/m。空气误报率分母为内域未访非墙格。RSSI RMSE 沿用历史奇偶格评估集，含部分已采样点，不能视为全未访误差。"
              "R07 直接引用 WO-03g 双频最强 AP 版及其附加 RSSI 读出，用原占据判定补算精确率和召回。", ""]
    def table(agg,cols,titles):
        lines.extend(["| 方法 | "+titles+" |","|---|"+"---:|"*len(cols)])
        for k,label in zip(KEYS,LABELS):
            cells = [f"{agg[k][m]['mean']:.4f} ± {agg[k][m]['sd']:.4f}" for m in cols]
            lines.append("| "+label+" | "+" | ".join(cells)+" |")
        lines.append("")
    scenes = list(r["scenes"].values())
    for letter,s in zip("ABC",scenes):
        lines += [f"### Scene {letter}", ""]
        table(s["aggregate"],METRICS,"空气误报率 | 墙 F1 | IoU@0.25 m | 未访墙 AUC | 自由 IoU | 墙精确率 | 墙召回 | RSSI RMSE (dB)")
    lines += ["## 配对变化", "", "误报降幅为 1 − 雕刻均值 / 原均值，其余列为雕刻减原版。", "",
              "| 场景 | 方法 | 误报降幅 | ΔF1 | ΔIoU | Δ未访 AUC | Δ召回 | ΔRMSE (dB) |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for letter,s in zip("ABC",scenes):
        for k,u in s["paired"].items():
            cells = [f"{u['delta'][m]:+.4f}" for m in METRICS[1:4]+METRICS[-2:]]
            lines.append(f"| {letter} | {k} | {u['relative_far_reduction']:.1%} | "+" | ".join(cells)+" |")
    lines += ["","达到 20% 误报降幅的场景数为 "+"、".join(f"{k} {v}/3" for k,v in check["scenes_far_down_20pct"].items())+"。",
              "", "## Scene C 材质", ""]
    table(scenes[2]["aggregate"],MATERIAL,"混凝土未访 AUC | 混凝土召回 | 轻木未访 AUC | 轻木召回")
    for k,u in scenes[2]["paired"].items():
        d = u["delta"]
        lines.append(f"- {k} 的轻木 AUC 变化 {d['unvisited_wood_auc']:+.4f}，轻木召回变化 {d['wood_recall']:+.2%}（绝对差）。")
    lines += ["", "本次运行中，Pixel-TV 三场景 F1 均提高，C 的容差 IoU 仅微升。INR 和 PnP 在 B、C 的 F1 与容差 IoU 均回落。全部九组的未访墙 AUC 与召回下降，RSSI RMSE 上升。轻木的低余损可能与 LoS 混淆，不能把低误报解释成完整恢复墙体。", "",
              "## 复核", "", f"计算提交 {r['commit']}。9 轨输入摘要与 WO-03f/g 一致，54 张重建场有限、非负且已访格严格为零。"
              "27 份历史场以当前默认前向模型重评分，与 WO-03f/g 的共有指标逐值一致。主表以历史场重新评分为原版对照。Pixel-TV 完整重跑与存档逐值一致，INR、PnP 在相同单线程 CPU 输入下与 4a0fc1b 的场和功率逐位一致。独立 GPU 重跑保存在 fresh_controls，以下为重跑相对存档的最大绝对偏差。", ""]
    for k,d in check["fresh_fit_max_abs"].items():
        lines.append(f"- {k} 场 {d['field_max_abs']:.6g} dB/m，P0 {d['power_max_abs']:.6g} dB，核心指标 {d['f_metrics']:.6g}。")
    lines += ["", "完整选参记录、输入哈希与逐种子偏差见 metrics.json。图中地图采用种子 17，柱为三种子均值。", "",
              "![同轨雕刻消融](figures/wo03h_los_carving_ablation.png)", ""]
    (OUT/"summary.md").write_text("\n".join(lines),encoding="utf8")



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
    fig = plt.figure(figsize=(18,14),layout="constrained")
    grid = fig.add_gridspec(5,24,height_ratios=[1,1,1,.19,1.13])
    fig.suptitle("Asymmetric LoS carving    /    120 m, known APs     ·     Maps show seed 17, bars average 3 seeds",
                 x=.01,ha="left",fontsize=18,weight="bold")
    colors = ["#94c0ed","#204e91","#f5bd89","#c55a21","#84cfbd","#03746d","#797389"]
    halo = [pe.withStroke(linewidth=2.4,foreground="#0f2038",alpha=.88)]
    scenes = list(report["scenes"].values())
    for i,(name,section) in enumerate(report["scenes"].items()):
        d = base.load(name)[0]
        for j,l in enumerate([0,1,3,5]):
            key,label = KEYS[l],LABELS[l]
            ax = fig.add_subplot(grid[i,j*6:j*6+6])
            field = np.array(section["trials"][0]["methods"][key]["sigma"]).mean(0)
            h,w = np.array(field.shape)*.25
            im = ax.imshow(field,origin="lower",extent=(0,w,0,h),interpolation="nearest",
                           cmap="magma",vmin=0,vmax=15)
            contour = ax.contour(d["grid_x_m"],d["grid_y_m"],d["internal_obstacle_mask"].astype(float),
                                 levels=[.5],colors="white",linewidths=1.1,linestyles=[(0,(3,2))])
            contour.set_path_effects(halo)
            for color,width in [("#102034",3.6),("#80ff54",1.9)]:
                ax.scatter(*d["ap_xyz_m"][:,:2].T,s=114,facecolors="none",edgecolors=color,linewidths=width)
            ax.set(xticks=np.arange(0,w+1,3),yticks=range(0,11,2))
            if i==0:
                ax.set_title(label,pad=8,color=colors[l or 1])
            if j==0:
                ax.set_ylabel("Scene "+"ABC"[i]+"   /   y (m)",weight="bold")
            if i==2:
                ax.set_xlabel("x (m)")
    fig.colorbar(im,cax=fig.add_subplot(grid[3,5:19]),orientation="horizontal",
                 label="band-mean attenuation (dB/m)",extend="max")
    labels = ["Air false-alarm rate (%)","Obstacle F1","Tolerance IoU (0.25 m)","Unvisited wall AUC"]
    for j,(m,title) in enumerate(zip(METRICS[:4],labels,strict=True)):
        ax = fig.add_subplot(grid[4,j*6:j*6+6])
        values = np.array([[s["aggregate"][k][m]["mean"] for s in scenes] for k in KEYS]) * (100 if j==0 else 1)
        for l,row in enumerate(values):
            bars = ax.bar(np.arange(3)+(l-3)*.126,row,width=.119,color=colors[l])
            ax.bar_label(bars,fmt="%.2f" if j==0 else "%.3f",rotation=90,fontsize=8,padding=3)
        ax.set(title=title,xticks=range(3),xticklabels=list("ABC"),ylim=(0,1.28*values.max()))
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
    handles = [Line2D([],[],ls="--",color="white",path_effects=halo,label="True walls"),
               Line2D([],[],ls="",marker="o",mfc="none",mec="#2ac446",ms=10,mew=2,label="True AP")]
    handles += [Patch(color=c,label=n) for c,n in zip(colors,LABELS)]
    fig.legend(handles=handles,loc="outside lower center",ncols=9,frameon=False)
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
    if {k:arena.sha(p) for k,p in PATHS.items()}!=CFG["inputs"]:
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
        raise SystemExit("usage: run_wo03h_los_carving.py [--report]")
    if not sys.argv[1:]:
        compute()
    publish()

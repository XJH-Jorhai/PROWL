"""WO-03i paired replay. No ray classes, truth masks or unvisited links in fit()."""
import hashlib
import json
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

import run_wo03d_unified as base
import run_wo03f_arena as arena
from prowl_tomo.inr_field import Links, FourierField, withheld, fit_inr
from prowl_tomo.rf_field import RadioField, ray_loss

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/"configs/experiments_wo03i.yaml").read_text())
MANIFEST = ROOT/"data/manifests/sim_scenes_scaling_v1.json"
OUT = ROOT/"outputs/experiments/wo03i_physical_scaling"
FIG = OUT/"figures"
METHODS = ["pixel_tv","masked_inr"]
LABELS = ["Pixel-TV","Masked INR"]
METRICS = ["obstacle_f1","wall_iou_025","unvisited_wall_auc","air_false_alarm_rate","radio_rmse_db"]
MATERIAL = ["unvisited_concrete_auc","unvisited_wood_auc"]
CASES = ["dual2","dual_native","dual6","total20","fp20","fp160","fp320","joint"]
NAMES = ["2 AP dual","Native dual","6 AP dual","20 MHz total","20 MHz FP","160 MHz FP","320 MHz FP","6 AP 320 MHz FP"]


def conditions(n):
    dual = ["total_24","total_20"]
    return dict(zip(CASES,[(2,dual),(n,dual),(6,dual),(n,["total_20"]),(n,["fp_20"]),
                           (n,["fp_160"]),(n,["fp_320"]),(6,["fp_320"])],strict=True))


class SingleLinks(Links):
    def predict(self,sigma,power,xy=None):
        q = self.xy if xy is None else xy
        path = 5*self.exponent*((q[:,None]-self.ap).square().sum(-1)+self.dz**2).log10()
        return power-path-ray_loss(sigma[None],q,self.ap[None],self.step,self.samples)[0]


def fit_single(l,cfg,seed):
    # Same grouped split and optimizer as WO-03f, with a single softplus head.
    torch.manual_seed(seed)
    net = FourierField(l.visited.shape,cfg["width"],cfg["frequencies"])
    net.net[-2] = torch.nn.Linear(cfg["width"],1)
    net.to(l.xy.device)
    p = torch.nn.Parameter(l.initial.clone())
    opt = torch.optim.Adam([dict(params=net.parameters(),lr=cfg["lr"]),dict(params=[p],lr=.055)])
    mask = torch.as_tensor(withheld(l.xy.cpu().numpy(),len(l.ap),seed)[:,:len(l.ap)],device=l.xy.device)
    best,stale = float("inf"),0
    for i in range(1,cfg["steps"]+1):
        opt.zero_grad(set_to_none=True)
        x = net(l.visited)
        cost = F.huber_loss(l.predict(x,p),l.observed,delta=4.,reduction="none")
        loss = (cost*(~mask)).sum()/(~mask).sum()+cfg["l1"]*x.mean()+l.prior(p)
        loss.backward()
        opt.step()
        if i%cfg["check_every"]==0:
            with torch.no_grad():
                x = net(l.visited)
                rmse = (l.predict(x,p)-l.observed)[mask].square().mean().sqrt().item()
                if rmse<best:
                    best,stale = rmse,0
                    result = x,p.detach().clone(),dict(best_step=i,validation_rmse_db=best,masked_links=int(mask.sum()))
                else:
                    stale += 1
                if stale>=cfg["patience"]:
                    break
    return result


def fit(l,cfg,seed,bands):
    initial = l.initial.cpu().numpy()
    model = RadioField(tuple(l.visited.shape),l.ap.cpu().numpy(),cfg,seed,"cpu",initial_p0=initial,bands=bands)
    model.prior.copy_(l.initial.cpu())
    model.rng = base.rng(seed,300)
    model.fit(l.xy.cpu(),l.observed.cpu(),None,CFG["pixel_steps"],visited_cells=l.visited.cpu().nonzero())
    sigma = model.field().detach().mean(0).reshape(bands,*l.visited.shape)
    pixel = sigma.cuda(),model.power.detach().mean(0).cuda(),dict(steps=CFG["pixel_steps"])
    inr = (fit_single if bands==1 else fit_inr)(l,arena.CFG["inr"],seed)
    return dict(zip(METHODS,[pixel,inr]))


def paired_inputs(run,seed,cfg,n):
    path = np.asarray(run["path"])
    if len(path)!=481 or path[::2].tolist()!=run["samples"]:
        raise ValueError("Expected 120 m")
    init = np.asarray(run["initial_p0"]).reshape(2,n)
    offsets = base.rng(seed,321).uniform(-6,6,(2,6-n))
    p0 = np.concatenate((init,np.asarray(cfg["p0_prior_dbm"])[:,None]+offsets),axis=1)
    noise = np.stack([np.column_stack((base.rng(seed,j).normal(size=(241,n)),
                                       base.rng(seed,j+400).normal(size=(241,6-n)))) for j in (2,102)])
    return path,p0,noise*cfg["noise_sd_db"]


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def trial(args):
    torch.set_num_threads(1)
    name,seed,run,cfg,entry = args
    file = ROOT/entry["npz"]
    if arena.sha(file)!=entry["sha256"]:
        raise ValueError("Bank checksum")
    with np.load(file) as z:
        grid = dict(z)
    n = entry["original_count"]
    path,p0,noise = paired_inputs(run,seed,cfg,n)
    aps = grid["ap_xyz_m"][:,:2]
    np.testing.assert_array_equal(aps[:n],run["initial_xy"])
    visited = np.zeros_like(grid["valid_rx"])
    visited[tuple(path.T)] = True
    if not grid["valid_rx"][visited].all():
        raise ValueError("Invalid path")
    y,x = path[::2].T
    xy = (path[::2,::-1]+.5)*cfg["step_m"]
    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a),device="cuda",dtype=torch.float32)
    record = dict(seed=seed,path_sha256=digest(path),visited_sha256=digest(visited),
                  noise_sha256=digest(noise),initial_p0=p0.tolist(),cases={})
    truth = base.load(name)[0]
    for key,(count,signals) in conditions(n).items():
        bands = len(signals)
        obs = np.concatenate([grid[k][:count,y,x].T+noise[i,:,:count]
                              for i,k in enumerate(signals,2-bands)],axis=1)
        initial = p0[-bands:,:count].ravel()
        l = (Links if bands==2 else SingleLinks)(tensor(xy),tensor(aps[:count]),tensor(obs),
            torch.as_tensor(visited,device="cuda"),tensor(initial),cfg["step_m"],cfg["ray_samples"],
            cfg["dz_m"],cfg["path_exponent"],cfg["p0_prior_sd_db"])
        fits = fit(l,cfg,seed,bands)
        refs = [dict(truth,rssi_dbm=grid[k][:count]) for k in signals]
        methods = {m:arena.evaluate(l,v,refs,cfg) for m,v in fits.items()}
        record["cases"][key] = dict(aps=count,signals=signals,observed_sha256=digest(obs),methods=methods)
        print(name,seed,key,flush=True)
    return record


def compute():
    if arena.git("status","--porcelain") or arena.sha(arena.SOURCE)!=CFG["source_sha256"]:
        raise ValueError("Commit inputs and verify trajectories first")
    manifest = json.loads(MANIFEST.read_text())
    e = json.loads(arena.SOURCE.read_text())
    report = dict(commit=arena.git("rev-parse","HEAD"),config=CFG,source_commit=e["commit"],
                  manifest_sha256=arena.sha(MANIFEST),inr=arena.CFG["inr"],torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(),scenes={})
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,scene in e["scenes"].items():
            entry = manifest["scenes"][name]
            jobs = [(name,t["seed"],t["runs"][CFG["track"]],e["config"],
                     {k:entry[k] for k in ("original_count","npz","sha256")}) for t in scene["trials"]]
            trials = list(pool.map(trial,jobs))
            report["scenes"][name] = dict(trials=trials,diagnostic=entry["diagnostic"])
            (OUT/"metrics.json").write_text(json.dumps(report,default=base.encode,allow_nan=False))


def audit(r):
    manifest = json.loads(MANIFEST.read_text())
    if (r["manifest_sha256"]!=arena.sha(MANIFEST) or r["config"]!=CFG or
        arena.sha(arena.SOURCE)!=CFG["source_sha256"]):
        raise ValueError("Input mismatch")
    e = json.loads(arena.SOURCE.read_text())
    if list(r["scenes"])!=list(e["scenes"]) or len(r["scenes"])!=3:
        raise ValueError("Incomplete scenes")
    count = 0
    for name,s in r["scenes"].items():
        entry = manifest["scenes"][name]
        n = entry["original_count"]
        path = ROOT/entry["npz"]
        if arena.sha(path)!=entry["sha256"] or s["diagnostic"]!=entry["diagnostic"]:
            raise ValueError("Bank mismatch")
        with np.load(path) as z:
            grid = dict(z)
        if not all(np.isfinite(x).all() for x in grid.values()):
            raise ValueError("Invalid grid")
        d = base.load(name)[0]
        if [t["seed"] for t in s["trials"]]!=CFG["seeds"]:
            raise ValueError("Seeds")
        for t,old in zip(s["trials"],e["scenes"][name]["trials"],strict=True):
            run = old["runs"][CFG["track"]]
            track,p0,noise = paired_inputs(run,old["seed"],e["config"],n)
            visited = np.zeros_like(grid["valid_rx"])
            visited[tuple(track.T)] = True
            if (t["seed"]!=old["seed"] or t["path_sha256"]!=digest(track) or t["noise_sha256"]!=digest(noise)
                    or t["visited_sha256"]!=digest(visited) or t["initial_p0"]!=p0.tolist()
                    or not d["free_space_mask"][visited].all() or list(t["cases"])!=CASES):
                raise ValueError("Paired control mismatch")
            y,x = track[::2].T
            for key,(size,signals) in conditions(n).items():
                case = t["cases"][key]
                obs = np.concatenate([grid[k][:size,y,x].T+noise[i,:,:size]
                                      for i,k in enumerate(signals,2-len(signals))],axis=1)
                if (case["signals"]!=signals or case["aps"]!=size or digest(obs)!=case["observed_sha256"]
                        or list(case["methods"])!=METHODS):
                    raise ValueError("Condition mismatch")
                for row in case["methods"].values():
                    field = np.asarray(row["sigma"])
                    if (field.shape!=(len(signals),*visited.shape) or not np.isfinite(field).all()
                            or field.min()<0 or field[:,visited].any()):
                        raise ValueError("Hard projection")
                    count += 1
        agg = s["aggregate"] = {}
        for k in CASES:
            agg[k] = {}
            for m in METHODS:
                dst = agg[k][m] = {}
                for q in METRICS+(MATERIAL if name.startswith("scene_c") else []):
                    vals = np.array([t["cases"][k]["methods"][m]["metrics"][q] for t in s["trials"]])
                    if not np.isfinite(vals).all() or vals.min()<0 or (q!="radio_rmse_db" and vals.max()>1):
                        raise ValueError(q)
                    dst[q] = dict(mean=float(vals.mean()),sd=float(vals.std(ddof=1)))
        # Adjacent flyable-cell differences mix spatial fading with real shadow transitions.
        s["neighbor_rms_db"] = {}
        free = d["free_space_mask"]
        for key in ["total_20","fp_20","fp_160","fp_320"]:
            v = grid[key].astype(float)
            delta = np.concatenate([(v[:,:,1:]-v[:,:,:-1])[:,free[:,1:]&free[:,:-1]],
                                    (v[:,1:,:]-v[:,:-1,:])[:,free[1:]&free[:-1]]],1)
            s["neighbor_rms_db"][key] = float(np.sqrt(np.mean(delta**2)))
    if count!=144:
        raise ValueError("Incomplete matrix")
    r["checks"] = dict(finite_projected_maps=count,tracks=9,paired_conditions=72,verified_banks=3)


def summary(r):
    lines = ["# WO-03i · 机会 AP 数量与首达径带宽", "",
             "三场景各用 WO-03e 已知 AP 的 120 m 轨迹，种子 17、43、89。每条轨迹 481 个位置、241 次观测。"
             "结果为三种子均值 ± 样本标准差。联合条件是测试点，表中峰值仅限本次仿真范围。", "",
             "## 主要发现", "",
             "从 2 个 AP 增至 6 个 AP，两种方法在三场景的 F1、容差 IoU 和未访墙 AUC 均提高。"
             "从原布局增至 6 个 AP，B 的两种方法 F1 均略降。AP 数量与补点位置共同变化，不能据此断言任意新增 AP 都有益。", "",
             "固定原布局，从 20 MHz 首径扩到 320 MHz 后，A/B 的两种方法 F1 均下降，C 的 Pixel-TV 提高。"
             "三场景的首径参考误差均收窄，但 B/C 的 320 MHz 邻格功率波动仍大于 20 MHz 总功率。"
             "联合条件未取得各场景最高 F1。木墙 AUC 峰值出现在原布局的 160 MHz INR。", "",
             "## 各指标最高三种子均值", "",
             "| 场景 | F1 | 容差 IoU | 未访墙 AUC | 木墙 AUC |","|---|---|---|---|---|"]
    scenes = list(r["scenes"].values())
    for letter,s in zip("ABC",scenes):
        cells = []
        for q in METRICS[:3]+MATERIAL[1:]:
            if q in MATERIAL and letter!="C":
                cells.append("—")
                continue
            best = max((s["aggregate"][k][m][q]["mean"],l,c) for k,c in zip(CASES,NAMES)
                       for m,l in zip(METHODS,LABELS))
            cells.append(f"{best[0]:.4f} · {best[1]} / {best[2]}")
        lines.append(f"| {letter} | "+" | ".join(cells)+" |")
    lines += ["","## 三场景等权平均", "",
              "每场景先平均三个种子，随后三场景等权。木墙列只用 C。双频与单频的信号类型不同，不能据两者差异单独归因于带宽。","",
              "| 方法 | 条件 | F1 | 容差 IoU | 未访 AUC | 空气误报率 | C 木墙 AUC |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for m,l in zip(METHODS,LABELS):
        for k,c in zip(CASES,NAMES):
            means = [np.mean([s["aggregate"][k][m][q]["mean"] for s in scenes]) for q in METRICS[:4]]
            means.append(scenes[2]["aggregate"][k][m][MATERIAL[1]]["mean"])
            lines.append(f"| {l} | {c} | "+" | ".join(f"{v:.4f}" for v in means)+" |")
    lines += ["","## 同轨方向一致性", "",
              "计数为提高的场景数。每项只做配对方向统计，不解释为显著性。","",
              "| 方法 | 改变条件 | F1 ↑ | 容差 IoU ↑ | 未访 AUC ↑ | 空气误报 ↓ |","|---|---|---:|---:|---:|---:|"]
    for m,l in zip(METHODS,LABELS):
        for a,b in [(0,2),(1,2),(3,4),(4,6),(6,7)]:
            counts = []
            for q in METRICS[:4]:
                sign = -1 if q==METRICS[3] else 1
                counts.append(sum(sign*(s["aggregate"][CASES[b]][m][q]["mean"]-
                                        s["aggregate"][CASES[a]][m][q]["mean"])>0 for s in scenes))
            lines.append(f"| {l} | {NAMES[a]} → {NAMES[b]} | "+" | ".join(f"{v}/3" for v in counts)+" |")
    for title,keys in [("AP 密度 · 双频 20 MHz",CASES[:3]),("带宽 · 原 AP 数，固定 5.2 GHz",CASES[3:7]),
                       ("联合条件 · 6 AP，5.2 GHz，320 MHz 首达径",["joint"])]:
        lines += ["","## "+title,"","| 场景 | 方法 | 条件 | F1 | IoU@0.25 m | 未访 AUC | 空气误报率 | RSSI RMSE (dB) | 混凝土 AUC | 木墙 AUC |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for letter,s in zip("ABC",scenes):
            for m,l in zip(METHODS,LABELS):
                for k in keys:
                    v = s["aggregate"][k][m]
                    cells = [f"{v[q]['mean']:.4f} ± {v[q]['sd']:.4f}" if q in v else "—" for q in METRICS+MATERIAL]
                    lines.append(f"| {letter} | {l} | {NAMES[CASES.index(k)]} | "+" | ".join(cells)+" |")
    lines += ["","## 多径诊断", "",
              "全六 AP 的非实体接收格参与路径诊断。仅在 CFR 提取完成后将无交互或纯透射的路径功率和作参考。"
              "无参考链路排除出误差统计。邻格 RMS 取可飞区域相距 0.25 m 的水平和垂直邻格，包含真实阴影边界。", "",
              "| 场景 | 信号 | 有参考 / 缺失 | MAE (dB) | 误差 SD (dB) | 绝对误差 P95 (dB) | 高估 >6 dB | 邻格 RMS (dB) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for letter,s in zip("ABC",scenes):
        d = s["diagnostic"]
        for k,v in d["errors"].items():
            lines.append(f"| {letter} | {k} | {d['available']} / {d['missing']} | {v['mae_db']:.2f} | {v['sd_db']:.2f} | "
                         f"{v['p95_abs_db']:.2f} | {v['over_6db']:.1%} | {s['neighbor_rms_db'][k]:.2f} |")
    lines += ["","## 实验边界", "",
              "- 原 AP 数 A/B/C 为 3/3/4。严格嵌套，2 AP 取前两个。原 AP 的功率初值与噪声流保持不变，新增 AP 独立抽取，所有带宽共用对应链路噪声。"
              "几何与材质复用 WO-02。重追踪的原 AP 总功率与历史缓存有数值差异，清单列出分频 RMSE。",
              "- 原求解深度为 3。5.2 GHz 仅在额外 AP 的空链路重试深度 5、131072 个样本，A/B/C 分别为 5/3/1 条。"
              "反射及透射开启，绕射关闭。无纯透射或直达参考表示本次求解未找到该路径。",
              "- 5.2 GHz 一次求解得到 1024 个频点，中心截取 64/512/1024 点，间隔 312.5 kHz。此为固定载频的受控带宽实验，不代表商用 6E/7 的实际信道配置。"
              "无噪 CFR 共享仿真相位参考，功率提取之后加 1 dB 观测噪声，未模拟接收机同步误差。",
              "- Hann 窗，8 倍补零，门限取峰值 −22 dB 与中位底噪 12 倍中的较大者。最早过门限局部峰左右各积分两格原生时延，遇后峰截到中点，按窗能量归一。"
              "扩展带宽不能保证分离相近反射。深阴影可能使首径低于门限，反射被误当作首径。时延展宽为门限化 PDP 估计。",
              "- 两方法均关闭 LoS 雕刻。Pixel-TV 对全轨统一拟合 650 步，不使用在线前缀和 CFR 离散度加权。INR 沿用 WO-03f 分组遮盖和早停，单频使用单输出头。"
              "仅向拟合器提供已采链路、AP、功率先验和已访掩码。墙阈值 4 dB/m，双频取均值，材质 AUC 只在未访区域计算。"
              "RSSI RMSE 按各自观测量在奇偶格评估，含部分已采点，不同信号的 RMSE 不宜直接排序。",
              "",f"计算提交 {r['commit']}。清单 SHA256 {r['manifest_sha256']}。","",
              "![缩放曲线](figures/wo03i_scaling_curves.png)","","![重建对照](figures/wo03i_ceiling_reconstruction.png)",""]
    (OUT/"summary.md").write_text("\n".join(lines),encoding="utf8")


def figures(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from PIL import Image

    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.titlesize":14,"axes.titleweight":"bold",
                         "axes.labelcolor":"#153452","text.color":"#153452",
                         "axes.spines.top":False,"axes.spines.right":False})
    colors = ["#115ba6","#c05b18","#00826c"]
    markers = ["o","s","^"]
    fig,axes = plt.subplots(3,4,figsize=(18,10.5),layout="constrained",sharey="row")
    fig.suptitle("Passive tomography    /    AP density and first-path bandwidth     ·     120 m, three seeds",
                 x=.01,ha="left",fontsize=19,weight="bold")
    for i,(m,title) in enumerate(zip([METRICS[2],*METRICS[:2]],["Unvisited wall AUC","Obstacle F1","Tolerance IoU (0.25 m)"])):
        for j,ax in enumerate(axes[i]):
            method = METHODS[j%2]
            wide = j>=2
            keys = CASES[3:7] if wide else CASES[:3]
            ticks = ["20 total","20 FP","160 FP","320 FP"] if wide else ["2","3 / 4","6"]
            if i==0:
                ax.set_title(("5.2 GHz   ·   " if wide else "Dual band   ·   ")+LABELS[j%2],pad=10)
            if j==0:
                ax.set_ylabel(title,weight="bold")
            if i==2:
                ax.set_xlabel("Bandwidth (MHz)   /   native APs" if wide else "AP count   /   20 MHz")
            ax.set_xticks(range(len(ticks)),ticks)
            ax.grid(axis="y",color="#dbe4eb",lw=.8)
            ax.set_axisbelow(True)
            ax.set_xlim(-.22,len(ticks)-.55 if wide else len(ticks)-.78)
            ax.margins(y=.14)
            for h,s in enumerate(r["scenes"].values()):
                a = s["aggregate"]
                y = [a[k][method][m]["mean"] for k in keys]
                sd = [a[k][method][m]["sd"] for k in keys]
                x = np.arange(len(keys))+(h-1)*.065
                color = colors[h]
                ax.errorbar(x,y,yerr=sd,fmt=markers[h],color=color,ms=6,capsize=3,elinewidth=1.1)
                start = int(wide)
                ax.plot(x[start:],y[start:],color=color,lw=2)
                if wide:
                    ax.plot(x[:2],y[:2],color=color,lw=1.4,ls=":")
                    joint = a["joint"][method][m]["mean"]
                    ax.hlines(joint,.79,3.28,colors=color,linestyles="--",lw=1.35,alpha=.8)
                    ax.scatter(3.28,joint,marker="D",edgecolor=color,facecolor="white",zorder=5,s=38)
    handles = [Line2D([],[],color=c,marker=q,label="Scene "+l) for c,q,l in zip(colors,markers,"ABC")]
    handles += [Line2D([],[],color="#496276",ls=":",label="Total to first path (FP)"),
                Line2D([],[],color="#496276",ls="--",marker="D",mfc="white",label="6 AP + 320 MHz FP"),
                Line2D([],[],color="#496276",marker="|",ms=12,ls="",label="Mean ± 1 SD   ·   Native APs  A/B/C = 3/3/4")]
    fig.legend(handles=handles,loc="outside lower center",ncols=6,frameon=False)
    curves = FIG/"wo03i_scaling_curves.png"
    fig.savefig(curves,dpi=300)
    plt.close(fig)

    fig = plt.figure(figsize=(17,11.6),layout="constrained")
    grid = fig.add_gridspec(4,4,height_ratios=[1,1,1,.085])
    fig.suptitle("Pixel-TV    /    Added viewpoints and wider spectra     ·     Seed 17, 120 m",
                 x=.01,ha="left",fontsize=19,weight="bold")
    halo = [pe.withStroke(linewidth=2.6,foreground="#0f2038",alpha=.9)]
    manifest = json.loads(MANIFEST.read_text())
    for i,(name,s) in enumerate(r["scenes"].items()):
        d = base.load(name)[0]
        ap = np.asarray(manifest["scenes"][name]["ap_xyz_m"])
        for j,(key,label) in enumerate(zip(["dual_native","dual6","fp320","joint"],
                    ["Native APs   ·   Dual 20 MHz","6 APs   ·   Dual 20 MHz",
                     "Native APs   ·   320 MHz FP","6 APs   ·   320 MHz FP"])):
            ax = fig.add_subplot(grid[i,j])
            row = s["trials"][0]["cases"][key]
            field = np.array(row["methods"]["pixel_tv"]["sigma"]).mean(0)
            h,w = np.array(field.shape)*.25
            im = ax.imshow(field,origin="lower",extent=(0,w,0,h),interpolation="nearest",cmap="magma",vmin=0,vmax=15)
            contour = ax.contour(d["grid_x_m"],d["grid_y_m"],d["internal_obstacle_mask"].astype(float),
                                 levels=[.5],colors="white",linewidths=1.2,linestyles=[(0,(3,2))])
            contour.set_path_effects(halo)
            for color,width in [("#102034",3.6),("#80ff54",1.9)]:
                ax.scatter(*ap[:row["aps"],:2].T,s=104,facecolors="none",edgecolors=color,linewidths=width)
            ax.set(xticks=np.arange(0,w+1,3),yticks=range(0,11,2))
            if i==0:
                ax.set_title(label,pad=8,fontsize=13)
            if j==0:
                ax.set_ylabel("Scene "+"ABC"[i]+"   /   y (m)",weight="bold")
            if i==2:
                ax.set_xlabel("x (m)")
    fig.colorbar(im,cax=fig.add_subplot(grid[3,1:3]),orientation="horizontal",
                 label="Attenuation (dB/m)   ·   Dual = band mean, FP = 5.2 GHz first path",extend="max")
    fig.legend(handles=[Line2D([],[],ls="--",color="white",path_effects=halo,label="True walls"),
                        Line2D([],[],ls="",marker="o",mfc="none",mec="#2ac446",ms=10,mew=2,label="Active APs"),
                        Line2D([],[],ls="",label="Native AP count     A / B / C = 3 / 3 / 4")],
               loc="outside lower center",ncols=3,frameon=False)
    maps = FIG/"wo03i_ceiling_reconstruction.png"
    fig.savefig(maps,dpi=300)
    plt.close(fig)
    for f in (curves,maps):
        with Image.open(f) as im:
            if max(abs(v-300) for v in im.info["dpi"])>.1:
                raise ValueError("DPI")
            print(f.name,im.size,im.info["dpi"])
            im.verify()
    return curves,maps


def publish():
    p = OUT/"metrics.json"
    report = json.loads(p.read_text())
    audit(report)
    summary(report)
    files = figures(report)
    report["artifacts"] = {f.relative_to(OUT).as_posix():arena.sha(f) for f in (OUT/"summary.md",*files)}
    report["report_script_sha256"] = arena.sha(Path(__file__))
    p.write_text(json.dumps(report,allow_nan=False))
    print(report["checks"])


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--report"]):
        raise SystemExit("usage: run_wo03i_physical_scaling.py [--report]")
    if not sys.argv[1:]:
        compute()
    publish()

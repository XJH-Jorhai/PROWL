"""Run all three WO-03 tracks. From the repo root: python -B scripts/run_wo03_experiments.py"""
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prowl_tomo.localization import correct, novel_outbound, revisit, revisit_map
from prowl_tomo.metrics import map_scores, position_rmse
from prowl_tomo.planner import FlightGraph, Planner
from prowl_tomo.rf_field import RadioField

CONFIG = ROOT / "configs/experiments_wo03.yaml"
OUT = ROOT / "outputs/experiments/wo03_active_tomo"
FIG = OUT / "figures"
FULL = "active_tomo_cfr"


def array(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def dump(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, default=array, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def rng(seed, stream):
    return np.random.default_rng([seed, stream])


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)))


def moments(rows):
    return {k: stats([r[k] for r in rows]) for k in rows[0]}


def observe(data, cell, noise):
    y, x = cell
    return data["rssi_dbm"][:, y, x] + noise


def train_flight(data, graph, cfg, seed, policy, device, start, evaluation, reference):
    aps = data["ap_xyz_m"][:, :2]
    model = RadioField(graph.free.shape, aps, cfg, seed, device)
    unweighted_replay = RadioField(graph.free.shape, aps, cfg, seed, device) if policy == FULL else None
    pixels = RadioField(graph.free.shape, aps, cfg, seed, device, isotropic=True) if policy == FULL else None
    planner = Planner(policy, graph, rng(seed, 1))
    # Common random numbers indexed by measurement time and AP, also on revisits.
    noise = rng(seed, 2).normal(0, cfg["noise_sd_db"],
                                (cfg["edge_budget"]//cfg["sample_every_edges"]+1, len(aps)))
    path, cells, observations, spreads, checkpoints = [start], [], [], [], []
    for edge in range(cfg["edge_budget"]+1):
        if edge % cfg["sample_every_edges"] == 0:
            cell = path[-1]
            observations.append(observe(data, cell, noise[len(cells)]))
            if policy == FULL:
                spreads.append(data["cfr_freq_std_db"][:, cell[0], cell[1]])
            cells.append(cell)
            xy, rss = graph.xy(cells), np.asarray(observations)
        if edge % cfg["replan_edges"] == 0:
            steps = cfg["checkpoint_steps"] if edge in cfg["checkpoints_edges"] else cfg["field_steps"]
            model.fit(xy, rss, np.asarray(spreads) if policy == FULL else None, steps, visited_cells=path)
            if unweighted_replay is not None:
                unweighted_replay.fit(xy, rss, None, steps, visited_cells=path)
                pixels.fit(xy, rss, np.asarray(spreads), steps, visited_cells=path)
        if edge in cfg["checkpoints_edges"]:
            score = evaluate(model, evaluation, reference, data, cfg)
            visited = np.unique(path, axis=0)
            maximum = float(np.abs(model.sigma()[tuple(visited.T)]).max())
            if maximum != 0 or model.visited.sum().item() != len(visited):
                raise ValueError("Visited-only attenuation constraint failed")
            checkpoints.append(dict(edge=edge, distance_m=edge*graph.step, scores=score,
                                    visited_cells=len(visited), max_visited_density=maximum))
        if edge < cfg["edge_budget"]:
            path.append(planner.step(path, xy, rss, model, cfg["replan_edges"],
                                     np.asarray(spreads) if policy == FULL else None))
    invalid = graph.collisions(path)
    if invalid or set(cells).intersection(map(tuple, evaluation[:, ::-1]/graph.step - 0.5)):
        raise ValueError("Collision or overlap between observed and evaluation cells")
    distance = float(np.linalg.norm(np.diff(graph.xy(path), axis=0), axis=1).sum())
    if distance != cfg["edge_budget"]*graph.step or len(cells) != len(noise):
        raise ValueError("Sampling or travel budget mismatch")
    record = dict(seed=seed, policy=policy, path_yx=np.array(path), sample_yx=np.array(cells),
                  observed_rssi_dbm=rss, collisions=invalid, distance_m=distance,
                  samples=len(cells), unique_samples=len(set(cells)), curve=checkpoints)
    if unweighted_replay is not None:
        record["same_path_unweighted_final"] = evaluate(unweighted_replay, evaluation, reference, data, cfg)
        record["isotropic_pixel_tv"] = evaluate(pixels, evaluation, reference, data, cfg)
        record["final_fields_db_per_m"] = dict(axis_aligned=model.sigma(), isotropic_pixel_tv=pixels.sigma())
    return model, record, np.asarray(spreads)


def evaluate(model, xy, reference, data, cfg, visited=None):
    return map_scores(model.predict(xy).mean(0), reference, model.sigma(),
                      data["internal_obstacle_mask"], data["material_id_grid"], cfg,
                      model.visited.cpu().numpy() if visited is None else visited)


def initial_aps(mode, truth, extent, cfg, seed):
    n = len(truth)
    if mode == "blind":
        return np.column_stack([(np.arange(n)+0.5)*extent[0]/n, np.full(n, extent[1]/2)])
    # Draw uniform directions conditional on staying in the bounding rectangle.
    gen = rng(seed, 3)
    initial = []
    for point in truth:
        while True:
            angle = gen.uniform(-np.pi, np.pi)
            q = point + cfg["coarse_radius_m"]*np.array([np.cos(angle), np.sin(angle)])
            if np.all((q >= cfg["step_m"]/2) & (q <= extent-cfg["step_m"]/2)):
                initial.append(q)
                break
    return np.array(initial)


def invert(data, graph, cfg, seed, rec, spreads, evaluation, reference, device, mode):
    truth = data["ap_xyz_m"][:, :2]
    extent = np.array(graph.free.shape[::-1])*graph.step
    stress = mode == "blind_unknown_p0"
    initial = initial_aps("blind" if stress else mode, truth, extent, cfg, seed)
    start_power = None
    if stress:
        cfg = dict(cfg, p0_prior_sd_db=cfg["unknown_p0_sd_db"])
        span = cfg["unknown_p0_offset_db"]
        start_power = cfg["p0_prior_dbm"] + rng(seed, 8).uniform(-span,span,len(truth))
    model = RadioField(graph.free.shape, initial, cfg, seed, device, unknown=True, initial_p0=start_power)
    initial_power = model.power.detach().mean(0).cpu().tolist()
    xy = graph.xy(rec["sample_yx"])
    warm = model.warmup(xy, rec["observed_rssi_dbm"])
    flown = np.zeros(graph.free.shape, bool)
    flown[tuple(np.asarray(rec["path_yx"]).T)] = True
    warm_scores = evaluate(model, evaluation, reference, data, cfg, flown)
    warm_index = len(model.history)-1
    model.fit(xy, rec["observed_rssi_dbm"], spreads, cfg["unknown_steps"], visited_cells=rec["path_yx"])
    final = model.ap.detach().mean(0).cpu().numpy()
    scores = evaluate(model, evaluation, reference, data, cfg)
    known = rec["curve"][-1]["scores"]
    per_ap = np.linalg.norm(final-truth, axis=1)
    return dict(seed=seed, mode=mode, initial_xy=initial, final_xy=final, history_xy=model.history,
                warm_xy=warm, warm_history_index=warm_index, warm_ap_rmse_m=position_rmse(warm, truth),
                warm_ap_mean_error_m=float(np.linalg.norm(warm-truth, axis=1).mean()),
                warm_radio_rmse_db=warm_scores["radio_rmse_db"], warm_wall_auc=warm_scores["wall_auc"],
                per_ap_error_m=per_ap, ap_mean_error_m=float(per_ap.mean()),
                initial_ap_rmse_m=position_rmse(initial, truth), ap_rmse_m=position_rmse(final, truth),
                radio_rmse_db=scores["radio_rmse_db"], wall_auc=scores["wall_auc"],
                unvisited_wall_auc=scores["unvisited_wall_auc"], initial_p0_dbm=initial_power,
                final_p0_dbm=model.power.detach().mean(0).cpu().tolist(), p0_prior_sd_db=cfg["p0_prior_sd_db"],
                auc_loss=known["wall_auc"]-scores["wall_auc"],
                rmse_increase_db=scores["radio_rmse_db"]-known["radio_rmse_db"]), model.sigma()


def localize(data, graph, cfg, seed, model, rec, path_type):
    outbound = (rec["path_yx"] if path_type=="same_path" else
                novel_outbound(graph,rec["path_yx"],rec["sample_yx"],cfg,rng(seed,7)))
    xy = graph.xy(outbound)
    truth, odom = revisit(xy, cfg, rng(seed, 4))
    cells = np.rint(truth[:, ::-1]/graph.step - 0.5).astype(int)
    if graph.collisions(list(map(tuple, cells))):
        raise ValueError("Revisit path collision")
    gen = rng(seed, 5)
    measured = [observe(data, cell, gen.normal(0, cfg["noise_sd_db"], len(data["ap_xyz_m"]))) for cell in cells]
    sampled, flown = set(map(tuple,rec["sample_yx"])), set(map(tuple,rec["path_yx"]))
    raw = position_rmse(odom, truth)
    runs = []
    for map_type in ("pure_tomo","tomo_plus_residual"):
        rf = revisit_map(model, graph.free.shape, graph.xy(rec["sample_yx"]),rec["observed_rssi_dbm"],
                         cfg,use_residual=map_type=="tomo_plus_residual")
        estimated = correct(odom, measured, rf, cfg, rng(seed, 6))
        fused = position_rmse(estimated, truth)
        runs.append(dict(seed=seed, path_type=path_type, map_type=map_type, truth_xy=truth, odom_xy=odom,
                         observed_rssi_dbm=measured, rf_xy=estimated, odom_ate_m=raw, rf_ate_m=fused,
                         improvement_pct=100*(1-fused/raw), collisions=0,
                         non_sample_fraction=float(np.mean([tuple(p) not in sampled for p in cells])),
                         unflown_fraction=float(np.mean([tuple(p) not in flown for p in cells])),
                         odom_final_m=float(np.linalg.norm(odom[-1]-truth[-1])),
                         rf_final_m=float(np.linalg.norm(estimated[-1]-truth[-1]))))
    return runs


def run_scene(name, data, cfg, device):
    graph = FlightGraph(data["free_space_mask"], cfg["step_m"])
    holdout = np.array([p for p in graph.nodes if sum(p)%2 == 1])
    evaluation = graph.xy(holdout)
    reference = data["rssi_dbm"][:, holdout[:, 0], holdout[:, 1]].T
    t1, t2, t3 = [], [], []
    panels = {}
    for seed in cfg["seeds"]:
        starts = [p for p in graph.nodes if sum(p)%2 == 0]
        start = starts[rng(seed, 0).integers(len(starts))]
        for policy in cfg["policies"]:
            model, rec, spreads = train_flight(data, graph, cfg, seed, policy, device, start, evaluation, reference)
            t1.append(rec)
            if seed == cfg["seeds"][0] and policy in ("lawnmower", FULL):
                panels[policy] = (model.sigma(), graph.xy(rec["path_yx"]))
            print(name, seed, policy, "AUC", round(rec["curve"][-1]["scores"]["wall_auc"], 3), flush=True)
            if policy != FULL:
                continue
            if name.startswith(("scene_a", "scene_b")):
                score = rec["curve"][-1]["scores"]
                t2.append(dict(seed=seed, mode="known", initial_ap_rmse_m=0, ap_rmse_m=0, ap_mean_error_m=0,
                               wall_auc=score["wall_auc"], unvisited_wall_auc=score["unvisited_wall_auc"], radio_rmse_db=score["radio_rmse_db"],
                               auc_loss=0, rmse_increase_db=0))
                for mode in ("coarse", "blind", "blind_unknown_p0"):
                    inv, sigma = invert(data, graph, cfg, seed, rec, spreads, evaluation, reference, device, mode)
                    t2.append(inv)
                    if seed == cfg["seeds"][0]:
                        panels[mode] = sigma
            if name.startswith(("scene_a", "scene_c")):
                for path_type in ("same_path","novel_path"):
                    t3.extend(localize(data, graph, cfg, seed, model, rec,path_type))
    groups = {}
    for policy in cfg["policies"]:
        runs = [r["curve"] for r in t1 if r["policy"] == policy]
        groups[policy] = [dict(distance_m=items[0]["distance_m"], scores=moments([v["scores"] for v in items]))
                          for items in zip(*runs)]
    g2 = {}
    for mode in ("known", "coarse", "blind", "blind_unknown_p0"):
        selection = [r for r in t2 if r["mode"] == mode]
        keys = ("initial_ap_rmse_m","ap_rmse_m","ap_mean_error_m","wall_auc","unvisited_wall_auc","radio_rmse_db","auc_loss","rmse_increase_db")
        if selection:
            if mode != "known":
                keys += ("warm_ap_rmse_m","warm_ap_mean_error_m","warm_radio_rmse_db","warm_wall_auc")
            g2[mode] = moments([{k:r[k] for k in keys} for r in selection])
    keys = ("odom_ate_m","rf_ate_m","improvement_pct","odom_final_m","rf_final_m")
    matrix = {path:{kind:moments([{k:r[k] for k in keys} for r in t3
                                 if r["path_type"]==path and r["map_type"]==kind])
                    for kind in ("pure_tomo","tomo_plus_residual")} for path in ("same_path","novel_path")} if t3 else {}
    g3 = matrix["same_path"]["tomo_plus_residual"] if t3 else {}
    return dict(holdout_yx=holdout, track1=t1, track1_aggregates=groups, track2=t2, track2_aggregates=g2,
                isotropic_pixel_tv=moments([r["isotropic_pixel_tv"] for r in t1 if r["policy"]==FULL]),
                track3=t3, track3_matrix=matrix, track3_aggregates=g3), panels


def figures(results, panels, scenes, cfg):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    names = list(results)
    letters = dict(zip(names, "ABC"))
    colors = ["#677480", "#e08636", "#9864ab", "#187382", "#af233b"]

    def save(fig, name):
        fig.savefig(FIG / name, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.1), layout="constrained")
    for col, name in enumerate(names):
        for row, (key, ylabel) in enumerate([("radio_rmse_db","Held-out RSSI RMSE (dB)"),
                                             ("wall_auc","Internal wall ROC AUC")]):
            ax = axes[row, col]
            for policy, color in zip(cfg["policies"], colors):
                curve = results[name]["track1_aggregates"][policy]
                dist = [v["distance_m"] for v in curve]
                mean, sd = np.array([[v["scores"][key][k] for v in curve] for k in ("mean","sd")])
                ax.plot(dist, mean, "-o", color=color, label=policy, ms=3)
                ax.fill_between(dist, mean-sd, mean+sd, color=color, alpha=.11)
            ax.grid(alpha=.18)
            ax.set(xlabel="Distance flown (m)", ylabel=ylabel, title=f"Scene {letters[name]}")
    axes[-1,1].legend(loc="upper center", bbox_to_anchor=(.5,-.29), ncol=5, fontsize=8)
    save(fig, "track1_convergence_curves.png")

    fig, axes = plt.subplots(3,3, figsize=(11.5, 8.2), layout="constrained")
    for row, name in enumerate(names):
        data = scenes[name]
        extent = (0, len(data["grid_x_m"])*cfg["step_m"], 0, len(data["grid_y_m"])*cfg["step_m"])
        mat = np.where(data["internal_obstacle_mask"], data["material_id_grid"], 0)
        from matplotlib.colors import ListedColormap
        im = axes[row,0].imshow(mat, origin="lower", extent=extent, interpolation="nearest",
                                cmap=ListedColormap(["#f6f4ed","#2e4759","#c2925c"]), vmin=-.5,vmax=2.5)
        cb = fig.colorbar(im, ax=axes[row,0], ticks=[0,1,2], shrink=.7)
        cb.ax.set_yticklabels(["Other","Concrete","Wood"])
        axes[row,0].set_title(f"{letters[name]} · internal material")
        vmax = max(panels[name][p][0].max() for p in ("lawnmower",FULL))
        for col, policy in enumerate(("lawnmower",FULL), 1):
            sigma, xy = panels[name][policy]
            ax = axes[row,col]
            im = ax.imshow(sigma, origin="lower", extent=extent, cmap="magma", vmin=0,vmax=vmax,
                           interpolation="nearest")
            ax.plot(*xy.T, color="white", lw=.6, alpha=.75)
            ax.scatter(*xy[0], c="lime", marker="o", s=14)
            ax.scatter(*xy[-1], c="cyan", marker="x", s=20)
            fig.colorbar(im, ax=ax, label="dB/m", shrink=.7)
            ax.set_title(policy)
        for ax in axes[row]:
            ax.set(xlabel="x (m)", ylabel="y (m)")
    save(fig, "track1_reconstruction_grid.png")

    fig, axes = plt.subplots(2,2, figsize=(9.5,7), layout="constrained")
    for row, name in enumerate(names[:2]):
        truth = scenes[name]["ap_xyz_m"][:,:2]
        for col, mode in enumerate(("coarse","blind")):
            ax = axes[row,col]
            s = panels[name][mode]
            im = ax.imshow(s, extent=(0,s.shape[1]*cfg["step_m"],0,s.shape[0]*cfg["step_m"]),
                           origin="lower",cmap="Greys",interpolation="nearest")
            fig.colorbar(im, ax=ax, label="dB/m", shrink=.75)
            rec = next(r for r in results[name]["track2"] if r["mode"]==mode and r["seed"]==cfg["seeds"][0])
            hist = np.asarray(rec["history_xy"])
            for i, color in enumerate(colors[:len(truth)]):
                ax.plot(*hist[:,i].T, color=color, lw=1.5)
                ax.scatter(*hist[0,i], c=color, marker="s", s=30, label="Initial" if i==0 else None)
                ax.scatter(*hist[rec["warm_history_index"],i], facecolors="none", edgecolors=color,
                           marker="o", s=55, label="Stage 1" if i==0 else None)
                ax.scatter(*hist[-1,i], c=color, marker="x", s=60, label="Final" if i==0 else None)
                ax.scatter(*truth[i], c=color, marker="*", s=100, label="Truth" if i==0 else None)
            ax.set(title=f"Scene {letters[name]} · {mode}",xlabel="x (m)",ylabel="y (m)")
            ax.legend(fontsize=7)
    save(fig, "track2_unknown_ap_inversion.png")

    fig, axes = plt.subplots(2,3, figsize=(13,7), layout="constrained")
    for row, name in enumerate((names[0],names[2])):
        for col, path_type in enumerate(("same_path","novel_path")):
            records = [r for r in results[name]["track3"] if r["seed"]==cfg["seeds"][0] and r["path_type"]==path_type]
            ax = axes[row,col]
            ax.plot(*records[0]["truth_xy"].T, color="#252525", label="Truth", lw=2.2)
            ax.plot(*records[0]["odom_xy"].T, color="#c87d32", label="Odometry",ls="--")
            for rec, color in zip(records, ("#156885","#9b3a68")):
                ax.plot(*rec["rf_xy"].T, color=color, label=rec["map_type"].replace("_"," "), lw=1.2)
            ax.set(aspect="equal",title=f"{letters[name]} · {path_type.replace('_',' ')} (seed {cfg['seeds'][0]})",
                   xlabel="x (m)",ylabel="y (m)")
        ax = axes[row,2]
        for i, kind in enumerate(("pure_tomo","tomo_plus_residual")):
            values = [results[name]["track3_matrix"][p][kind]["rf_ate_m"] for p in ("same_path","novel_path")]
            ax.bar(np.arange(2)+(i-.5)*.34,[v["mean"] for v in values],.33,yerr=[v["sd"] for v in values],
                   color=("#156885","#9b3a68")[i],label=kind.replace("_"," "),capsize=3)
        ax.axhline(records[0]["odom_ate_m"] if len(cfg["seeds"])==1 else
                   results[name]["track3_aggregates"]["odom_ate_m"]["mean"],color="#c87d32",ls="--",label="Odometry")
        ax.set(title=f"{letters[name]} · three seeds (mean ± SD)",ylabel="ATE (m)",xticks=[0,1],
               xticklabels=["Same path","Novel path"])
        for ax in axes[row]:
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
    save(fig, "track3_revisit_localization.png")


def verdict(scenes):
    evidence = {}
    for policy in (FULL, "active_tomo_rssi"):
        comparisons, aucs, ratios = {}, [], []
        for name, scene in scenes.items():
            agg = scene["track1_aggregates"]
            final = agg[policy][-1]["scores"]
            aucs.append(final["wall_auc"]["mean"])
            comparisons[name] = {}
            for distance in (30, 60):
                scores = {p:next(v["scores"] for v in curve if v["distance_m"] == distance)
                          for p,curve in agg.items()}
                def gain(other, key):
                    sign = -1 if key == "radio_rmse_db" else 1
                    return sign*(scores[policy][key]["mean"]-scores[other][key]["mean"])
                baselines = any(min(gain(p,k) for p in ("random_walk","rssi_greedy")) >= margin
                                for k, margin in (("radio_rmse_db",0.10),("wall_auc",0.01)))
                sweep = any(gain("lawnmower",k)>=0 for k in ("radio_rmse_db","wall_auc"))
                comparisons[name][str(distance)] = dict(beats_both=baselines, matches_lawnmower=sweep)
            if "concrete_wood_ratio" in final:
                ratios = [r["curve"][-1]["scores"]["concrete_wood_ratio"] for r in scene["track1"]
                          if r["policy"] == policy]
        comparison_pass = all(all(v.values()) for s in comparisons.values() for v in s.values())
        ratio = float(np.mean(ratios))
        evidence[policy] = dict(comparisons=comparisons, aucs=aucs, concrete_wood_ratio=ratio,
                                ratio_seeds=ratios, passed=bool(min(aucs)>=.75 and comparison_pass
                                                              and ratio>=1.5 and min(ratios)>1.2))
    coarse = [r for s in scenes.values() for r in s["track2"] if r["mode"]=="coarse"]
    errors = np.concatenate([r["per_ap_error_m"] for r in coarse])
    revisit_rows = [r for s in scenes.values() for r in s["track3"]
                    if r["path_type"]=="same_path" and r["map_type"]=="tomo_plus_residual"]
    reduction = 100*(1-np.mean([r["rf_ate_m"] for r in revisit_rows])/np.mean([r["odom_ate_m"] for r in revisit_rows]))
    coarse_means = {n:s["track2_aggregates"]["coarse"]["ap_mean_error_m"]["mean"]
                    for n,s in scenes.items() if s["track2"]}
    return dict(G2=any(s["passed"] for s in evidence.values()), G2_evidence=evidence,
                G3=all(v<1.2 for v in coarse_means.values()), coarse_mean_m_by_scene=coarse_means,
                coarse_mean_m=float(errors.mean()),coarse_pooled_rmse_m=float(np.sqrt((errors**2).mean())),
                G4=bool(reduction>=30), pooled_ate_reduction_pct=float(reduction))


def report(scenes, gates, cfg, provenance):
    lines = ["# WO-03c · 被动 Wi-Fi 层析反假阳性审计","",
             f"实验基线提交 `{provenance['base_commit']}`，{provenance['device']}。本次输入源码和配置的 SHA256 见 metrics.json。所有结果均为 WO-02 合成场景实验。",
             "","## Track 1 · 60 m 终点","",
             "均值 ± 样本标准差，三个配对种子。密度阈值统一为 4 dB/m。墙体指标排除一格外壳；自由空间 IoU 在内部全部已判定像素计算。R07 使用双方已判定区域，本表使用完整内部评估域。容差 IoU 对称计算预测及真值到对方 0.25 m 内的匹配数，以两者均值作交集，未匹配像素计入并集。",
             "", "| 场景 | 策略 | RSSI RMSE (dB) | 墙 AUC | 障碍 F1 | 容差 IoU | 自由 IoU | 混凝土/木 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(v):
        return f"{v['mean']:.3f} ± {v['sd']:.3f}"
    for name, scene in scenes.items():
        for policy, curve in scene["track1_aggregates"].items():
            f = curve[-1]["scores"]
            vals = [fmt(f[k]) for k in ("radio_rmse_db","wall_auc","obstacle_f1","wall_iou_025","free_iou")]
            vals.append(fmt(f["concrete_wood_ratio"]) if "concrete_wood_ratio" in f else "—")
            lines.append("| " + " | ".join([name, policy, *vals]) + " |")
    lines += ["", "每条轨迹沿四邻域图飞行 240 条边，每两条边接收一次，共 121 次。每场景全体奇色可飞格点作为固定 RSSI 留出集，五策略只在偶色格点拟合。未访问无线值仅进入离线评估器。碰撞图仅供运动约束，衰减场拟合使用房间尺寸、观测位置和接收值。所有策略采用相同的每步/AP 噪声、初始化与在线优化预算。",
              "", "### 30 m 主动增益与同轨 CFR 消融", "",
              "| 场景 | CFR / RSSI 主动 / 随机 / 追强的 RMSE (dB) | 同序墙 AUC | 固定 CFR 轨迹重放，带权减无权的终点 RMSE / AUC |",
              "|---|---|---|---|"]
    for name, scene in scenes.items():
        agg = scene["track1_aggregates"]
        mid = [next(v["scores"] for v in agg[p] if v["distance_m"]==30)
               for p in (FULL,"active_tomo_rssi","random_walk","rssi_greedy")]
        runs = [r for r in scene["track1"] if r["policy"]==FULL]
        delta = [np.mean([r["curve"][-1]["scores"][k]-r["same_path_unweighted_final"][k] for r in runs])
                 for k in ("radio_rmse_db","wall_auc")]
        cols = [" / ".join(f"{s[k]['mean']:.3f}" for s in mid) for k in ("radio_rmse_db","wall_auc")]
        lines.append(f"| {name} | {cols[0]} | {cols[1]} | {delta[0]:+.3f} dB / {delta[1]:+.3f} |")
    lines += ["","所有策略以轨迹前缀施加已访格点硬零约束，并对穿过已飞格点的基函数施加二次惩罚。在各检查点拟合 150 步，集成成员分别使用 7、13、25 格的横纵墙基函数，均保留独立像素分量及 TV/L1 正则。全局 NBV 按可达图分层取最多 256 个能在预算内实际采样的候选。沿途三处采样视角及终点的射线积分按 0.15、0.20、0.20、0.45 加权，鼓励在已被单方向照射的像素产生横向交叉，再按最短飞行距离折算效用。CFR 提示仅来自已测位置；同轨重放关闭极端频率起伏的温和降权，保持相同初始化、观测和训练步数。",
              "","## Track 2 · 未知 AP 联合反演","",
              "输入沿用完整版已知 AP 策略采集的轨迹；反演从新场和新功率出发。粗先验在房间内随机偏移恰好 2.5 m，盲初始化只用外框及 AP 编号。AP 高度已知。ΔAUC 为已知减反演，ΔRMSE 为反演减已知。",
              "", "| 场景 | 初始化 | 初始 AP RMSE (m) | 最终 AP RMSE (m) | 墙 AUC | RSSI RMSE (dB) | ΔAUC | ΔRMSE (dB) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, scene in scenes.items():
        for mode, m in scene["track2_aggregates"].items():
            keys = ("initial_ap_rmse_m","ap_rmse_m","wall_auc","radio_rmse_db","auc_loss","rmse_increase_db")
            lines.append("| " + " | ".join([name,mode,*[fmt(m[k]) for k in keys]])+" |")
    lines += ["","| 场景 | 初始化 | Stage 1 → Stage 2 平均 AP 误差 (m) | Stage 1 AP RMSE (m) | Stage 1 RSSI RMSE (dB) |",
              "|---|---|---:|---:|---:|"]
    for name, scene in scenes.items():
        for mode, m in scene["track2_aggregates"].items():
            if mode != "known":
                lines.append(f"| {name} | {mode} | {fmt(m['warm_ap_mean_error_m'])} → {fmt(m['ap_mean_error_m'])} | {fmt(m['warm_ap_rmse_m'])} | {fmt(m['warm_radio_rmse_db'])} |")
    lines += ["","## Track 3 · 重访自定位","",
              "取每个种子完整版轨迹的首段 12 m 并原路返回。接收噪声使用独立随机流，起点已知。滤波器仅使用里程计增量及当前被动 RSSI，查询自建层析场加已访指纹的局部残差校正图。粒子同时估计平面位置和里程计偏差。滤波器不接收可飞真值、重访终点或真实偏差方向。",
              "", "| 场景 | 里程计 ATE (m) | RF ATE (m) | 降幅 (%) | 里程计终点 (m) | RF 终点 (m) |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, scene in scenes.items():
        m = scene["track3_aggregates"]
        if m:
            keys = ("odom_ate_m","rf_ate_m","improvement_pct","odom_final_m","rf_final_m")
            lines.append("| " + " | ".join([name,*[fmt(m[k]) for k in keys]])+" |")
    lines += ["","## WO-03b 性能门禁复核",""]
    lines.append("G2 对同一主动策略检查三个场景及两个预算点。较随机与追强的明显优势按同一指标至少降低 0.10 dB RMSE 或提高 0.01 AUC 计算。对往返扫描须至少一个指标的种子均值持平或更优。各场景 AUC 硬门槛为 0.75，A/B 另列 0.80 目标。")
    for policy, val in gates["G2_evidence"].items():
        counts = {d:[sum(s[d][k] for s in val["comparisons"].values()) for k in ("beats_both","matches_lawnmower")]
                  for d in ("30","60")}
        lines.append(f"- {policy} 的 A/B/C 墙 AUC 为 {', '.join(f'{v:.3f}' for v in val['aucs'])}。30 m 和 60 m 的场景数（胜随机及追强，匹配往返扫描）分别为 {counts['30']} 和 {counts['60']}，分母均为 3。C 材质比分种子为 {', '.join(f'{v:.2f}' for v in val['ratio_seeds'])}。")
    lines += [f"- G2 {'PASS' if gates['G2'] else 'FAIL'}。沿少量 AP 的投影约束会将局部遮挡分散到同射线的相邻栅格。20 MHz 频率起伏衡量链路的频率选择性，无法单独识别材料损耗；同轨重放表给出加权本身的正负收益。",
              f"- G3 {'PASS' if gates['G3'] else 'FAIL'}。粗先验全部 AP 的平均误差为 {gates['coarse_mean_m']:.3f} m，合并 RMSE 为 {gates['coarse_pooled_rmse_m']:.3f} m。AP 位置、截距与路径上的衰减可以互相补偿，盲初始化结果受局部解影响。当前设计未单独辨识各项误差来源。",
              f"- G4 {'PASS' if gates['G4'] else 'FAIL'}。两场景六条轨迹按平均 ATE 计算降幅为 {gates['pooled_ate_reduction_pct']:.1f}%。收益覆盖重复访问已采样区域及已知起点，外推至陌生区域仍待验证。",
              "", "四张图均使用 300 DPI；重建、反演和轨迹取预先指定的首种子，曲线阴影为三个种子的样本标准差。逐步轨迹、观测、留出位置、同轨消融、反演历史与逐种子指标保存在 metrics.json。"]
    lines += ["","## WO-03c 四项审计","",
              "表中均为三个配对种子的均值。全图指排除外壳后的内部区域，含障碍与空气。未访域排除整条实际飞行轨迹，包含飞过但没有接收采样的格点也予以排除。几何基线只给未飞格点打 1 分。未访 AUC 去掉了已飞格点的直接得分，模型仍使用运动约束和空间正则。", "",
              "| 场景 | 同轨模型 | RSSI RMSE (dB) | 全图 AUC | 未访 AUC | 纯几何全图 AUC | 容差 IoU |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name,s in scenes.items():
        axis = s["track1_aggregates"][FULL][-1]["scores"]
        for kind, d in (("横纵墙核",axis),("各向同性像素 TV",s["isotropic_pixel_tv"])):
            keys = ("radio_rmse_db","wall_auc","unvisited_wall_auc","no_rf_geom_auc","wall_iou_025")
            lines.append("| " + " | ".join([name,kind,*[fmt(d[k]) for k in keys]])+" |")
    lines += ["","每个模型使用同一条 CFR 主动轨迹、同一份噪声观测和已访约束。几何 AUC 与未访 AUC 的评估域不同，不能相减来估计无线信息的净贡献。", "",
              "| Scene C 材质（对内部空气） | 横纵墙核全图 / 未访 AUC | 像素 TV 全图 / 未访 AUC |",
              "|---|---:|---:|"]
    c = scenes["scene_c_multimaterial_corridor"]
    for mat in ("concrete","wood"):
        cols = [f"{d[mat+'_auc']['mean']:.3f} / {d['unvisited_'+mat+'_auc']['mean']:.3f}"
                for d in (c["track1_aggregates"][FULL][-1]["scores"],c["isotropic_pixel_tv"])]
        lines.append("| "+" | ".join([mat,*cols])+" |")
    lines += ["","| 场景 | 盲初始化功率先验 | 最终 AP RMSE (m) | 墙 AUC | 未访 AUC | RSSI RMSE (dB) |",
              "|---|---|---:|---:|---:|---:|"]
    for name,s in scenes.items():
        for mode in ("blind","blind_unknown_p0"):
            if mode in s["track2_aggregates"]:
                d=s["track2_aggregates"][mode]
                lines.append("| "+" | ".join([name,mode,*[fmt(d[k]) for k in
                             ("ap_rmse_m","wall_auc","unvisited_wall_auc","radio_rmse_db")]])+" |")
    lines += ["","弱功率先验的每个 AP 从标称一米截距加独立 U(−6,6) dB 开始，两阶段先验标准差均为 15 dB。AP 身份及高度已知。","",
              "| 场景 | 路径 | 地图 | 里程计 ATE (m) | RF ATE (m) | 降幅 (%) | RF 终点误差 (m) |",
              "|---|---|---|---:|---:|---:|---:|"]
    for name,s in scenes.items():
        for path, models in s["track3_matrix"].items():
            for kind,d in models.items():
                lines.append("| "+" | ".join([name,path,kind,*[fmt(d[k]) for k in
                             ("odom_ate_m","rf_ate_m","improvement_pct","rf_final_m")]])+" |")
    lines += ["","新路径限定在距离已飞轨迹最多 2 m 的四邻域可达区域。每条路径外行 12 m 后折返，使用独立重访接收噪声、已知起点及 2 m 终点漂移。地图条件共享轨迹、观测、里程计和滤波随机流。负降幅表示校正使误差增大。"]
    for name,s in scenes.items():
        if s["track3_matrix"]:
            a=s["track3_matrix"]["same_path"]["tomo_plus_residual"]["improvement_pct"]["mean"]
            b=s["track3_matrix"]["novel_path"]["pure_tomo"]["improvement_pct"]["mean"]
            lines.append(f"- {name} 同路加指纹的平均纠偏降幅为 {a:.1f}%，新路纯层析为 {b:.1f}%，变化 {b-a:+.1f} 个百分点。")
    (OUT / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT/"data/manifests/sim_scenes_v1.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.manual_seed(0)
    FIG.mkdir(parents=True, exist_ok=True)
    sources = [CONFIG, Path(__file__), ROOT/"tests/test_prowl_tomo.py", *sorted((ROOT/"src/prowl_tomo").glob("*.py"))]
    provenance = dict(base_commit=git("rev-parse","HEAD"),
                      source_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sources}, config=cfg, python=platform.python_version(),
                      torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                      device=torch.cuda.get_device_name() if device=="cuda" else "CPU", npz_sha256={})
    results, plots, scenes = {}, {}, {}
    started = time.monotonic()
    for name, entry in manifest["scenes"].items():
        path = ROOT/entry["npz"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"Input hash mismatch: {name}")
        provenance["npz_sha256"][name] = digest
        with np.load(path, allow_pickle=False) as z:
            scenes[name] = {k:z[k] for k in ("grid_x_m","grid_y_m","ap_xyz_m","rssi_dbm","cfr_freq_std_db",
                                              "free_space_mask","internal_obstacle_mask","material_id_grid")}
        results[name], plots[name] = run_scene(name, scenes[name], cfg, device)
    gates = verdict(results)
    active_unvisited = {n:s["track1_aggregates"][FULL][-1]["scores"]["unvisited_wall_auc"]["mean"]
                        for n,s in results.items()}
    revisits = [r for s in results.values() for r in s["track3"]]
    novel = [r for r in revisits if r["path_type"]=="novel_path"]
    audit_gates = dict(G1_trajectories=all(r["collisions"]==0 for r in revisits)
                       and all(r["non_sample_fraction"]>=cfg["novel_sample_fraction"] for r in novel),
                       G2=all(active_unvisited[n]>.65 for n in ("scene_a_partition","scene_b_pillar_block")),
                       G3=len(revisits)==24 and sum(r["mode"]=="blind_unknown_p0" for s in results.values()
                                                    for r in s["track2"])==6,
                       active_unvisited_wall_auc=active_unvisited)
    figures(results, plots, scenes, cfg)
    report(results, gates, cfg, provenance)
    previous = []
    if (OUT/"metrics.json").exists():
        old = json.loads((OUT/"metrics.json").read_text(encoding="utf-8"))
        previous = old.get("previous_evaluations", [])
        if old["provenance"].get("source_sha256") != provenance["source_sha256"]:
            previous.append(dict(provenance=old["provenance"], gates=old["gates"]))
    dump(OUT/"metrics.json", dict(provenance=provenance, elapsed_s=time.monotonic()-started,
                                  gates=audit_gates, wo03b_performance_gates=gates, scenes=results,
                                  previous_evaluations=previous,
                                  wo03b_observed_only_model_check=old.get("observed_only_model_check",
                                  old.get("wo03b_observed_only_model_check")) if previous else None))
    print(json.dumps(audit_gates, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

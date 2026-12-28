"""WO-05b offline replay. Pin BLAS/OMP threads to 1 and run the stages in order.

--sim uses WO-03e (NumPy 2.5.4, SciPy 1.16.3, torch 2.15.0).
--real and --report use WO-04b3 (NumPy 2.5.5, SciPy 1.18.1).
Both use Python 3.12.13. No acquisition, raw IQ access, or historical output writes.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import run_wo03e_long_horizon as sim
from prowl_tomo import real_lab_eval as ev
from prowl_tomo.localization import correct, novel_outbound, revisit
from prowl_tomo.metrics import position_rmse
from prowl_tomo.online import rng

ROOT = sim.ROOT
CFG = sim.CFG
OUT = ROOT/"outputs/experiments/wo05b_blind_closure"
FIG = OUT/"figures"
METRICS = OUT/"metrics.json"
OLD = sim.OUT/"metrics.json"
LAB = ROOT/"outputs/experiments/wo04b2_u200_real_lab/metrics.json"
MAN = ROOT/"data/manifests/u200_lab_35tiles_v1.json"
FROZEN = {OLD:"47e0dead5de9e04d61f8b576faa4a2f4ee35bca6e787a072247445379f49d180",
          LAB:"c07424581f9825d638608d23ca43bdbac9a08c2d06eb753b13634c3a6046dd75",
          MAN:"036991e274ce33d432c50773e3477aff170c4740180ac7c5c7b3832bb05a6884"}
SETS = ["frozen_wo03e_paths","union4_novel_paths"]
VARIANTS = ["pure","wall","dual_wall"]
METHODS = ["odom_only"]+[a+"_"+v for a in ("known","blind") for v in VARIANTS]
LABELS = ["Odom","Known pure","Known wall","Known dual","Blind pure","Blind wall","Blind dual"]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def verify():
    def check(path,digest):
        if sim.digest(path)!=digest:
            raise ValueError(f"SHA-256 mismatch {path}")
        hashes[path.relative_to(ROOT).as_posix()] = digest
    hashes = {}
    for path,h in FROZEN.items():
        check(path,h)
    old = read(OLD)
    if old["config"]!=CFG or CFG["particles"]!=1600 or read(LAB)["input_manifest_sha256"]!=FROZEN[MAN]:
        raise ValueError("Configuration mismatch")
    for file in ("sim_scenes_v1.json","sim_scenes_5ghz_v1.json"):
        path = MAN.parent/file
        check(path,old["manifests"][file])
        for entry in read(path)["scenes"].values():
            check(ROOT/entry["npz"],entry["sha256"])
    meta = read(MAN)
    check(ROOT/meta["geometry"],meta["geometry_sha256"])
    for name,h in meta["sources"].items():
        check(ROOT/meta["analysis_dir"]/name,h)
    return old,hashes


def novelty(cells,runs):
    def fraction(key):
        seen = {tuple(p) for run in runs for p in run[key]}
        return sum(tuple(p) not in seen for p in cells)/len(cells)
    return dict(non_sample_fraction=fraction("samples"),unflown_fraction=fraction("path"))


def score(truth,estimate,baseline):
    err = np.linalg.norm(estimate-truth,axis=1)
    ate = position_rmse(estimate,truth)
    return dict(ate_m=ate,endpoint_error_m=float(err[-1]),max_error_m=float(err.max()),
                reduction_pct=100*(1-ate/baseline),improved_vs_odom=ate<baseline,diverged_gt_2m=ate>2.)


def paired(data,graph,seed,runs,frozen=None):
    if frozen is not None:
        source = np.asarray(frozen["truth"])
        cells = [tuple(p) for p in (source[:,::-1]/graph.step).astype(int)]
        outbound = cells[:CFG["revisit_outbound_edges"]+1]
    else:
        outbound = novel_outbound(graph,sum([r["path"] for r in runs],[]),
                                  sum([r["samples"] for r in runs],[]),CFG,rng(seed,7))
        cells = outbound+outbound[-2::-1]
    truth,odom = revisit(graph.xy(outbound),CFG,rng(seed,4))
    np.testing.assert_array_equal(truth,graph.xy(cells))
    if graph.collisions(cells):
        raise ValueError("Revisit collision")
    if frozen is not None:
        np.testing.assert_array_equal(truth,source)
        np.testing.assert_array_equal(odom,frozen["trajectories"]["odom_only"])
    overlap = {k:novelty(cells,[r]) for k,r in zip(sim.KEYS,runs)}
    overlap["union4"] = novelty(cells,runs)
    if frozen is None and min(overlap["union4"].values())<.7:
        raise ValueError("Insufficient novelty")
    obs = []
    for d,stream in zip(data,[5,105]):
        rf = d["rssi_dbm"][:,*np.array(cells).T].T
        obs.append(rf+rng(seed,stream).normal(0,CFG["noise_sd_db"],rf.shape))
    estimates = {"odom_only":odom}
    for i,key in enumerate(METHODS[1:]):
        variant = i%3
        dual = int(variant==2)
        frame = runs[2*(i//3)+dual]["frames"][-1]
        density = frame["sigma"].mean(0) if dual else frame["sigma"]
        estimates[key] = correct(odom,np.concatenate(obs[:1+dual],axis=1),frame["prediction"],
                                 CFG,rng(seed,6),sigma=density if variant else None)
    baseline = position_rmse(odom,truth)
    scores = {k:score(truth,v,baseline) for k,v in estimates.items()}
    delta = {v:{q:scores["blind_"+v][q]-scores["known_"+v][q]
                for q in ("ate_m","endpoint_error_m","max_error_m","reduction_pct")} for v in VARIANTS}
    errors = {}
    if frozen is not None:
        errors = {k:abs(scores[k]["ate_m"]-frozen["ate_m"][old])
                  for k,old in zip(METHODS[:4],sim.METHODS)}
        if max(errors.values())>=1e-6:
            raise ValueError(errors)
    return dict(truth=truth,trajectories=estimates,metrics=scores,blind_minus_known=delta,
                novelty=overlap,collisions=0,reference_abs_error_m=errors)


def explore(signals,start,seed):
    allowed = {"free_space_mask","rssi_dbm","cfr_freq_std_db"}
    if any(set(d)!=allowed for d in signals):
        raise ValueError("Unexpected blind sensor metadata")
    return [sim.flight(signals,start,seed,k) for k in sim.KEYS[2:]]


def simulate(job):
    torch.set_num_threads(1)
    name,t = job
    seed = t["seed"]
    data = sim.base.load(name)
    graph = sim.FlightGraph(data[0]["free_space_mask"],CFG["step_m"])
    starts = [q for q in graph.nodes if sum(q)%2==0]
    start = starts[rng(seed,0).integers(len(starts))]
    signals = [{k:d[k] for k in ("free_space_mask","rssi_dbm","cfr_freq_std_db")} for d in data]
    blind = explore(signals,start,seed)
    known = [sim.flight(signals,start,seed,k,data[0]["ap_xyz_m"][:,:2]) for k in sim.KEYS[:2]]
    runs = known+blind
    maps = {}
    for k,run in zip(sim.KEYS,runs):
        old = t["runs"][k]
        for key,n in [("path",481),("samples",241)]:
            np.testing.assert_array_equal(run[key],old[key])
            if len(run[key])!=n:
                raise ValueError(key)
        f = run["frames"][-1]
        if f["edge"]!=480 or graph.collisions(run["path"]):
            raise ValueError("Exploration")
        checks = {}
        for key in ("ap_hat","sigma","p0"):
            ref = old["frames"][-1][key]
            np.testing.assert_allclose(f[key],ref,atol=1e-5,rtol=0,equal_nan=False)
            checks[key] = float(abs(f[key]-np.asarray(ref)).max())
        maps[k] = dict(**f,max_abs=checks,path=run["path"],samples=run["samples"])
    paths = {SETS[0]:paired(data,graph,seed,runs,t["novel_path"]["120"]),
             SETS[1]:paired(data,graph,seed,runs)}
    print(name,seed,"verified",flush=True)
    return dict(scene=name,seed=seed,maps=maps,paths=paths)


def aggregate(rows):
    out = {}
    for k in METHODS:
        vals = [row["metrics"][k] for row in rows]
        ate = np.array([v["ate_m"] for v in vals])
        end = np.array([v["endpoint_error_m"] for v in vals])
        out[k] = dict(n=len(vals),improved_count=sum(v["improved_vs_odom"] for v in vals),
                      diverged_count=sum(v["diverged_gt_2m"] for v in vals),
                      median_ate_m=float(np.median(ate)),mean_ate_m=float(ate.mean()),
                      worst_ate_m=float(ate.max()),mean_endpoint_error_m=float(end.mean()),
                      median_endpoint_error_m=float(np.median(end)))
    return out


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def save(report):
    OUT.mkdir(exist_ok=True,parents=True)
    METRICS.write_text(json.dumps(report,default=sim.base.encode,allow_nan=False),encoding="utf8")


def part_a():
    old,hashes = verify()
    jobs = [(name,t) for name in sim.NAMES for t in old["scenes"][name]["trials"]]
    with ProcessPoolExecutor(max_workers=5) as pool:
        trials = list(pool.map(simulate,jobs))
    groups = {}
    for key in SETS:
        groups[key] = {name:aggregate([t["paths"][key] for t in trials if name in ("all",t["scene"])])
                       for name in [*sim.NAMES,"all"]}
    return dict(trials=trials,summary=groups,input_sha256=hashes,particles=CFG["particles"],
                streams=dict(novel=7,odometry=4,rf=[5,105],particles=6))



INPUTS = {"given_ap2":None,"blind_prowl_n20":("PROWL",2.),"blind_prowl_n15":("PROWL",1.5),
          "blind_l2_n20":("L2",2.),"blind_l2_n15":("L2",1.5)}
IMAGES = ["Classic_RTI","Pixel_TV"]
PREDICTORS = ["IDW","Distance",*IMAGES]


def locate(xy,y,spec,given=None):
    if spec is None:
        if given is None:
            raise ValueError("Missing AP")
        return np.asarray(given)
    if given is not None:
        raise ValueError("Reference in blind search")
    method,exponent = spec
    return ev.blind_ap(xy,y,exponent,method)["xy_m"]


def fit_maps(x,lengths,ellipse,power,visited,cov):
    """WO-04b3 equations and stopping tolerances, with extra iterations for slow folds."""
    from scipy.optimize import minimize
    beta = np.linalg.lstsq(x,power,rcond=None)[0]
    bounds = [(None,None)]*len(beta)+[(0.,0. if v else None) for v in visited]
    opt = minimize(ev.pixel_objective,np.r_[beta,np.zeros(len(visited))],
                   args=(x,lengths,power),method="L-BFGS-B",jac=True,bounds=bounds,
                   options=dict(maxiter=10000,ftol=1e-10,gtol=1e-6))
    if not opt.success:
        raise RuntimeError(opt.message)
    proj = np.eye(len(x))-x @ np.linalg.pinv(x)
    w = ellipse.copy()
    w[:,visited] = 0
    native = ev.solve_rti(proj@w,-proj@power,cov,ev.ALPHA,visited)
    loss = w@native
    ref = np.linalg.lstsq(x,power+loss,rcond=None)[0]
    line = lengths@native
    scale = (line@loss)/max(line@line,1e-12)
    return dict(distance=beta,pixel=opt.x[:len(beta)],rti=ref,Pixel_TV=opt.x[len(beta):],
                Classic_RTI=native*scale,native=native,rti_scale=scale,iterations=opt.nit)


def refit(xy,y,h,spec,given=None):
    """Fit without access to held power or the all-tile AP. Predict at h only after fitting."""
    use = np.arange(len(y))!=h
    train,values = xy[use],y[use]
    ap = locate(train,values,spec,given)
    # Preserve WO-04b3 matrix layout. Only positions enter this design, never powers.
    x,lengths,ellipse,cov = ev.links(xy,[ap])
    visited = np.zeros(ev.SHAPE,bool)
    visited[tuple((train[:,::-1]/ev.STEP).astype(int).T)] = True
    fit = fit_maps(x[use],lengths[use],ellipse[use],values,visited.ravel(),cov)
    if any(fit[m][visited.ravel()].any() for m in IMAGES):
        raise ValueError("Nonzero attenuation at a training tile")
    pred = dict(IDW=np.average(values,weights=1/np.sum((train-xy[h])**2,axis=1)),
                Distance=x[h]@fit["distance"],Classic_RTI=x[h]@fit["rti"]-ellipse[h]@fit["native"],
                Pixel_TV=x[h]@fit["pixel"]-lengths[h]@fit["Pixel_TV"])
    return dict(index=h,train_indices=np.flatnonzero(use),ap_hat_m=ap,prediction_db=pred,iterations=fit["iterations"])


def reconstruct(xy,y,spec,given=None):
    folds = [refit(xy,y,h,spec,given) for h in range(len(y))]
    ap = locate(xy,y,spec,given)
    x,l,w,cov = ev.links(xy,[ap])
    visited = np.zeros(ev.SHAPE,bool)
    visited[tuple((xy[:,::-1]/ev.STEP).astype(int).T)] = True
    full = fit_maps(x,l,w,y,visited.ravel(),cov)
    full.update(visited=visited.ravel(),covered=(l>0).any(0),n_links=len(y))
    for fold in folds:
        fold["truth_db"] = y[fold["index"]]
        fold["shift_m"] = np.linalg.norm(fold["ap_hat_m"]-ap)
    shifts = [f["shift_m"] for f in folds]
    return dict(ap_hat_m=ap,full=full,folds=folds,mean_shift_m=np.mean(shifts),max_shift_m=max(shifts))


def real_scores(row,reference,tiles,center,other):
    full = row["full"]
    covered,visited = full["covered"],full["visited"]
    common = covered & reference["covered"] & ~visited
    neg = ~(center|other)
    row.update(covered_n=int(covered.sum()),central_covered=int((center&covered).sum()),
               common_n=int(common.sum()),common_positive=int((common&center).sum()),
               common_negative=int((common&neg).sum()),common_mask=common,scores={},loo_mae_db={})
    for m in IMAGES:
        field = full[m]
        if field[visited].any():
            raise ValueError("Measured attenuation")
        def score_on(v,mask):
            return ev.score_map(v,mask,center,neg)
        row["scores"][m] = dict(covered=score_on(field,covered),unvisited=score_on(field,covered&~visited),
                                common=score_on(field,common),given_common=score_on(reference[m],common),
                                measured_max_abs=float(abs(field[visited]).max()))
    east = tiles[:,0]>=20
    for m in PREDICTORS:
        err = np.array([abs(f["prediction_db"][m]-f["truth_db"]) for f in row["folds"]])
        row["loo_mae_db"][m] = dict(all=err.mean(),east=err[east].mean(),west=err[~east].mean(),
                                    n=len(err),n_east=int(east.sum()))


def part_b():
    import run_wo04b2_real_lab as lab_run
    lab,tiles,xy,channels,_,_ = lab_run.load(False)
    old = read(LAB)
    if ev.CH1_BAND!=ev.Band(9000,2000) or list(lab.aps["AP-2"])!=[6,5]:
        raise ValueError("Changed protocol")
    y = np.asarray([ev.reduce_frames(f,ev.CH1_BAND) for f in channels[1]],float)
    if len(y)!=35 or not np.isfinite(y).all():
        raise ValueError("Ch 1 coverage")
    np.testing.assert_array_equal(y,old["power_db"]["1"]["clean"])
    np.testing.assert_array_equal(tiles,old["tiles"])
    given = np.array(lab.center(lab.aps["AP-2"]))
    rows = {}
    for k,spec in INPUTS.items():
        rows[k] = reconstruct(xy,y,spec,given if spec is None else None)
        print(k,rows[k]["ap_hat_m"],flush=True)
    cells = [(col+1,r+1) for r,col in np.ndindex(ev.SHAPE)]
    masks = {a.name:np.asarray([a.contains(t) for t in cells]) for a in lab.obstacles}
    center = masks["cabinet_center_vertical"]
    other = masks["cabinet_south"]|masks["cabinet_north"]
    for k,row in rows.items():
        row["error_m"] = float(np.linalg.norm(row["ap_hat_m"]-given))
        real_scores(row,rows["given_ap2"]["full"],tiles,center,other)
        if INPUTS[k]:
            ref = next(q for q in old["blind_ap"]["1"] if q["view"]=="clean" and
                       (q["method"],q["exponent"])==INPUTS[k])
            np.testing.assert_array_equal(row["ap_hat_m"],ref["xy_m"])
    base,ref = rows["given_ap2"],old["tomography"]
    for m in IMAGES:
        np.testing.assert_array_equal(base["full"][m],ref["full"][m])
        for domain in ("covered","unvisited"):
            if base["scores"][m][domain]!=ref["scores"][m][domain]:
                raise ValueError("Frozen score mismatch")
    for key in ("central_covered","covered_n"):
        if base[key]!=ref[key]:
            raise ValueError(key)
    for m in PREDICTORS:
        np.testing.assert_array_equal([f["prediction_db"][m] for f in base["folds"]],
                                      [f[m] for f in ref["predictions"]])
        if base["loo_mae_db"][m]!=ref["loo_mae_db"]["1"][m]:
            raise ValueError("Frozen LOO mismatch")
    return dict(tiles=tiles,xy_m=xy,power_db=y,band=vars(ev.CH1_BAND),inputs=rows,
                central=center,other=other,reference_exact=True,blind_refits=140)


def figures(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle,Patch
    from matplotlib import patheffects as pe
    from PIL import Image

    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.titlesize":13,"axes.titleweight":"bold",
                         "text.color":"#142f46","axes.labelcolor":"#142f46",
                         "axes.spines.top":False,"axes.spines.right":False})
    trials = r["part_a"]["trials"]
    names = [t["scene"][6].upper()+str(t["seed"]) for t in trials]
    fig,axes = plt.subplots(2,2,figsize=(18,10),width_ratios=[2.5,1],layout="constrained")
    fig.suptitle("Revisit error after 120 m of exploration    /    Known and estimated access points",
                 x=.01,ha="left",fontsize=19,weight="bold")
    colors = ["#435464","#1460ab","#d67712","#008273"]
    for i,key in enumerate(SETS):
        rows = [t["paths"][key] for t in trials]
        ax = axes[i,0]
        x = np.r_[np.arange(9),9.3,10.4]
        ax.axvspan(8.72,10.95,color="#eef4f9")
        ax.axhspan(2,10,color="#fff0ee",alpha=.75)
        ax.axhline(2,color="#a83445",ls="--",lw=1.2)
        def series(k):
            a = np.array([f["metrics"][k]["ate_m"] for f in rows])
            return np.r_[a,np.median(a),np.mean(a)]
        ax.scatter(x-.39,series("odom_only"),color=colors[0],marker="_",s=108,lw=2.4,zorder=5)
        for j,v in enumerate(VARIANTS):
            a,b = series("known_"+v),series("blind_"+v)
            pos = x-.16+.24*j
            ax.plot([pos-.052,pos+.052],[a,b],color=colors[j+1],alpha=.65,lw=1.35)
            for dx,y,m,fc in [(-.052,a,"o","white"),(.052,b,"s",colors[j+1])]:
                ax.scatter(pos+dx,y,s=40,marker=m,edgecolor=colors[j+1],facecolor=fc,lw=1.6,zorder=4)
                bad = (y>2)&(x<9)
                ax.scatter(pos[bad]+dx,y[bad],s=93,marker="o",edgecolor="#b2213b",facecolor="none",lw=1.2,zorder=5)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set(xticks=x,xticklabels=names+["Median","Mean"],xlim=(-.62,10.93),ylim=(.15,9.3),
               ylabel="ATE (m, log scale)")
        ax.set_yticks([.2,.3,.5,1,2,3,5,8],labels=["0.2","0.3","0.5","1","2","3","5","8"])
        ax.grid(axis="y",alpha=.23)
        ax.set_title(["a    Frozen WO-03e routes","c    Routes novel to all four exploration tracks"][i],loc="left",pad=9)
        ax = axes[i,1]
        v = ["wall","dual_wall"][i]
        chosen = int(np.argmax(series(["known_wall","blind_dual_wall"][i])[:9]))
        row = rows[chosen]
        for idx,k in enumerate(["truth","odom_only","known_"+v,"blind_"+v]):
            points = np.asarray(row["truth"] if idx==0 else row["trajectories"][k])
            ax.plot(*points.T,color=["#252a33","#798a9b","#1460ab","#cc5518"][idx],
                    ls=["-","--","-","-"][idx],lw=[3.2,1.8,1.7,1.7][idx],
                    label=["Truth","Odom","Known","Blind"][idx])
            ax.scatter(*points[-1],s=38,color=["#252a33","#798a9b","#1460ab","#cc5518"][idx],zorder=4)
        ax.set_aspect("equal",adjustable="datalim")
        ax.grid(alpha=.2)
        ax.set(xlabel="x (m)",ylabel="y (m)")
        ax.set_title(["b    Largest known-wall ATE","d    Largest blind-dual ATE"][i]+"  /  "+names[chosen],loc="left",pad=9)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncols=4,frameon=False,fontsize=9)
    handles = [Line2D([],[],color=c,lw=2.5,label=l) for c,l in zip(colors,["Odom","Pure","Wall","Dual wall"])]
    handles += [Line2D([],[],marker=m,ls="",ms=8,mec=c,mfc=f,label=l) for m,c,f,l in [
        ("o","#344d65","white","Known AP"),("s","#344d65","#344d65","Blind AP"),
        ("o","#b2213b","none","Trial ATE > 2 m")]]
    axes[1,0].legend(handles=handles,ncols=7,loc="upper center",bbox_to_anchor=(.5,-.14),
                     frameon=False,columnspacing=1.15,fontsize=10)
    f1 = FIG/"fig_wo05b_sim_blind_revisit.png"
    fig.savefig(f1,dpi=300)
    plt.close(fig)

    b = r["part_b"]
    fig = plt.figure(figsize=(17,11),layout="constrained")
    gs = fig.add_gridspec(3,4,width_ratios=[1,1,1,.035])
    fig.suptitle("U200 channel 1    /    Single-source imaging from 35 measured tiles",
                 x=.01,ha="left",fontsize=19,weight="bold")
    tiles = np.array(b["tiles"])
    rows = list(b["inputs"].values())[:3]
    for i in range(3):
        for j,u in enumerate(rows):
            ax = fig.add_subplot(gs[i,j])
            a = np.asarray(u["ap_hat_m"])/ev.STEP+.5
            mask = np.asarray(u["full"]["covered"]).reshape(ev.SHAPE)
            ax.set_facecolor("#d9e1e9")
            if i==0:
                ax.imshow(np.ma.masked_where(~mask,mask),origin="lower",extent=(.5,25.5,.5,12.5),
                          interpolation="nearest",cmap=matplotlib.colors.ListedColormap(["#fffef8"]))
                for tile in tiles:
                    ax.plot(*zip(a,tile),lw=.8,alpha=.47,color="#25486a")
                title = ["Given AP-2","Blind PROWL   /   n = 2.0","Blind PROWL   /   n = 1.5"][j]
                ax.set_title(title+f"\n{u['covered_n']} covered   ·   AP error {u['error_m']:.3f} m",pad=8)
            else:
                m = IMAGES[i-1]
                field = np.array(u["full"][m]).reshape(ev.SHAPE)
                im = ax.imshow(np.ma.masked_where(~mask,field),origin="lower",extent=(.5,25.5,.5,12.5),
                               interpolation="nearest",cmap="magma",vmin=0,vmax=[0,3,15][i])
                sc = u["scores"][m]
                ax.set_title(f"Unvisited AUC {sc['unvisited']['auc']:.3f}    ·    Common {sc['common']['auc']:.3f}\n"
                             f"Given on same mask {sc['given_common']['auc']:.3f}    /    {u['common_n']} tiles",
                             fontsize=11,pad=7)
            ax.add_patch(Rectangle((17.5,2.5),2,8,fill=False,ls="--",lw=2,ec="white",
                                   path_effects=[pe.withStroke(linewidth=3.5,foreground="#23384a")],zorder=5))
            ax.scatter(*tiles.T,s=14,facecolor="#70d4ed",edgecolor="#183c52",linewidth=.6,zorder=4)
            ax.scatter(6,5,s=162,facecolor="none",edgecolor="#39e173",lw=2.3,
                       path_effects=[pe.withStroke(linewidth=4,foreground="#122934")],zorder=6)
            if j:
                ax.scatter(*a,marker="*",color="#ffcb39",edgecolor="#142635",s=225,zorder=7)
            ax.set(xlim=(.5,25.5),ylim=(.5,12.5),xticks=[1,5,10,15,20,25],yticks=[1,4,8,12])
            if j==0:
                ax.set_ylabel(["Ray coverage","Classic RTI","Pixel-TV"][i]+"   /   row",weight="bold")
            if i==2:
                ax.set_xlabel("Tile column")
        if i:
            fig.colorbar(im,cax=fig.add_subplot(gs[i,3]),label="Attenuation (dB/m)",extend="max")
    handles = [Patch(facecolor="#d9e1e9",label="Outside ray coverage"),
               Line2D([],[],color="#25486a",lw=1,label="AP to receiver"),
               Line2D([],[],marker="o",mfc="#70d4ed",mec="#183c52",ls="",label="Measured tile"),
               Patch(facecolor="none",edgecolor="#23384a",ls="--",label="Main cabinet"),
               Line2D([],[],marker="o",ms=11,mew=2,mec="#16be5b",mfc="none",ls="",label="Reference AP-2"),
               Line2D([],[],marker="*",ms=15,mec="#142635",mfc="#ffcb39",ls="",label="Estimated AP")]
    fig.legend(handles=handles,loc="outside lower center",ncols=6,frameon=False)
    f2 = FIG/"fig_wo05b_real_blind_tomography.png"
    fig.savefig(f2,dpi=300)
    plt.close(fig)
    for f in [f1,f2]:
        with Image.open(f) as im:
            if max(abs(d-300) for d in im.info["dpi"])>.1:
                raise ValueError("Resolution")
            print(f.name,im.size,im.info["dpi"])
            im.verify()
    return [f1,f2]


def summary(r):
    a,b = r["part_a"],r["part_b"]
    trials = a["trials"]
    lines = ["# WO-05b · 盲估 AP 与闭环评测","",
             "## A　120 m 建图后的陌生路径重访（仿真）","",
             "已知起点。每个场景用种子 17、43、89，四策略分别探索 480 步、采样 241 次。仅在传感器端用可飞掩码做局部避障。"
             "盲估器接收当前格无线观测与局部反馈，模型无真实 AP、墙体或材质输入。已知和盲估策略各自选路，"
             "比较的是端到端地图对重访的影响，无法把差异完全归因于 AP 坐标误差。","",
             "同一条重访的七组共享真值和里程计。两频噪声流为 5/105，里程计为 4，各次滤波以流 6 初始化 1,600 个粒子。"
             "Pure 为单频纯层析，Wall 加入单频墙约束，Dual 为双频加墙约束。ATE 为 97 个位置的二维欧氏误差均方根。"
             "改善按 ATE 严格小于里程计计，发散按 ATE 严格大于 2 m 计。全部位置误差单位为 m。","",
             "主集直接取冻结路径，真值和里程计逐点一致。四轨联合集用流 7 取首条合格路径，针对四轨并集分别检查非采样和未飞比例。"
             "新颖度按闭合路径逐位置计，含重复经过。A17 与 C43 两套路径分别重合，不能视为 18 个独立样本。",""]
    def table(headers,rows):
        lines.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
        lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
        lines.append("")
    def tid(t):
        return t["scene"][6].upper()+str(t["seed"])
    for key in SETS:
        lines += ["### "+key,""]
        rows = []
        for name,g in a["summary"][key].items():
            for m,l in zip(METHODS,LABELS):
                u = g[m]
                rows.append(["全集" if name=="all" else name[6].upper(),l,
                             f"{u['improved_count']}/{u['n']}",f"{u['diverged_count']}/{u['n']}",
                             *[f"{u[q]:.4f}" for q in ("median_ate_m","mean_ate_m","worst_ate_m",
                                                      "mean_endpoint_error_m","median_endpoint_error_m")]])
        table(["场景","方法","改善","发散","ATE 中位","ATE 均值","最差 ATE","终点均值","终点中位"],rows)
        rows,nov,diffs = [],[],[]
        for t in trials:
            path = t["paths"][key]
            tag = tid(t)
            n = path["novelty"]
            nov.append([tag,*[f"{n[k]['non_sample_fraction']:.1%} / {n[k]['unflown_fraction']:.1%}"
                              for k in [*sim.KEYS,"union4"]]])
            for m,l in zip(METHODS,LABELS):
                v = path["metrics"][m]
                rows.append([tag,l,*[f"{v[q]:.4f}" for q in ("ate_m","endpoint_error_m","max_error_m")],
                             f"{v['reduction_pct']:.1f}%",int(v["improved_vs_odom"]),int(v["diverged_gt_2m"])])
            for m,d in path["blind_minus_known"].items():
                diffs.append([tag,m,*[f"{d[q]:+.4f}" for q in ("ate_m","endpoint_error_m","max_error_m","reduction_pct")]])
        lines += ["#### 新颖度（非原采样 / 未飞）",""]
        table(["轨迹","已知单频","已知双频","盲估单频","盲估双频","四轨并集"],nov)
        lines += ["#### 逐条误差与成败（1 表示是）",""]
        table(["轨迹","方法","ATE","终点","最大误差","ATE 降幅","改善","发散"],rows)
        lines += ["#### 配对差（盲估减已知，负误差差值表示盲估较好）",""]
        table(["轨迹","模型","ΔATE","Δ终点","Δ最大误差","Δ降幅（百分点）"],diffs)
    lines += ["### 配对结果与限制",""]
    for key in SETS:
        for v in VARIANTS:
            delta = np.array([t["paths"][key]["blind_minus_known"][v]["ate_m"] for t in trials])
            lines.append(f"- {key} / {v} 的 ΔATE 均值 {delta.mean():+.4f}，中位 {np.median(delta):+.4f}，"
                         f"盲估较低 {sum(delta<0)}/9。")
    lines += ["", "各冻结路径对任一单独盲轨的采样重叠均未超过 30%，但 A43 对四轨并集的采样重叠超过 30%。"
              "联合集非采样与未飞比例最低分别为 85.6% 和 71.1%。主集 A89 的盲估单频加墙仍差于里程计。"
              "联合集 B43 的盲估双频加墙发散。少数发散显著影响均值，不能由均值推断盲估普遍优于给定坐标。"
              "图中分别展示主集已知 Wall 和联合集盲估 Dual 的最大 ATE 个例，所有个例均进入统计。","",
              "![配对重访](figures/fig_wo05b_sim_blind_revisit.png)","",
              "## B　U200 Ch 1 单源铁柜层析（冻结实测）","",
              "沿用 9,000 ± 2,000 Hz 主 CFO 门控，35 格全部有效。按 AP-2（6,5）归属假设，参考坐标 (3.025, 2.475) m。"
              "盲估使用全室搜索，未用 AP 坐标先验。假设高差 0.70 m，层析另拟合平面距离指数，最短距离 0.55 m。"
              "n=2.0 为主设定，n=1.5 仅作敏感性分析。格位为人工记录，不能由单一 CFO 簇确认发射源身份。",""]
    rows,images,errors,folds = [],[],[],[]
    for k,u in b["inputs"].items():
        rows.append([k,*[f"{x:.4f}" for x in u["ap_hat_m"]],f"{u['error_m']:.4f}",u["covered_n"],
                     u["central_covered"],u["common_n"],u["common_positive"],u["common_negative"],
                     f"{u['mean_shift_m']:.4f}",f"{u['max_shift_m']:.4f}"])
        for m,s in u["scores"].items():
            p = s["covered"]
            images.append([k,m,*[f"{s[j]['auc']:.5f}" for j in ("covered","unvisited","given_common","common")],
                           p["peak_column"],p["peak_signed_offset_from_center"],p["peak_offset_columns"],
                           s["measured_max_abs"]])
        for m,z in u["loo_mae_db"].items():
            errors.append([k,m,*[f"{z[j]:.4f}" for j in ("all","east","west")]])
        for f in u["folds"]:
            folds.append([k,str(b["tiles"][f["index"]]),*[f"{x:.4f}" for x in f["ap_hat_m"]],
                          f"{f['shift_m']:.4f}",f"{f['truth_db']:.4f}",
                          *[f"{f['prediction_db'][m]:.4f}" for m in PREDICTORS],f["iterations"]])
    table(["输入","x (m)","y (m)","误差 (m)","覆盖","主柜","共同格","共同正","共同负","平均偏移 (m)","最大偏移 (m)"],rows)
    lines += ["共同域取给定与当前射线覆盖的交集，剔除已测格。正类为主柜，负类排除其余两柜。"
              "每行分别在同一个共同域重算给定与当前 AUC。峰列取自有覆盖域，中心偏差相对 18.5 列，柜偏差取到 18 或 19 列的最近距离。",""]
    table(["输入","方法","覆盖 AUC","未访 AUC","共同给定","共同当前","峰列","中心偏差","柜偏差","实测格最大绝对值"],images)
    lines += ["### 留一功率误差（MAE，dB）","",
              "东侧列号 ≥20，共 14 格，西侧 21 格。每折先排除目标格，四个盲估方案分别用 34 格重新搜索 AP，"
              "再以 34 格拟合距离与两种层析模型，IDW 使用距离平方倒数。全量盲估只用于成像和折后偏移。",""]
    table(["输入","模型","全部","东侧柜后","西侧"],errors)
    slow = [f["iterations"] for u in b["inputs"].values() for f in u["folds"] if f["iterations"]>2000]
    lines += [f"原 2,000 步上限不足，统一将 L-BFGS-B 上限提高到 10,000，保持目标函数和停止容差。"
              f"{len(slow)} 折超过 2,000 步，最多 {max(slow,default=0)} 步。给定组场值和逐折功率预测均与 WO-04b3 一致。","",
              "PROWL n=1.5 的坐标误差较小，两种成像方法的共同域 AUC 却均低于 n=2.0。"
              "n=2.0 的 RTI 峰仍在第 18 列，Pixel-TV 峰移至第 8 列。全域留一 MAE 最小的是 IDW。"
              "主设定最不稳定一折的 AP 偏移约 1.9 m。有效衰减不能直接换算为材料属性。","",
              "![实测层析](figures/fig_wo05b_real_blind_tomography.png)","",
              "### 逐折坐标及功率（坐标与偏移为 m，功率为相对 dB）",""]
    table(["输入","留出格","x","y","偏移","实测",*PREDICTORS,"迭代"],folds)
    lines += ["## 复核与复现","",
              f"仿真计算提交 {r['sim_commit']}，实测计算提交 {r['real_commit']}。模拟与实测分别使用 {r['sim_versions']} 和 {r['real_versions']}。"
              "将 OMP、MKL、OpenBLAS 线程数设为 1，依次在对应环境执行 run_wo05b_blind_closure.py 的 --sim、--real、--report。"
              "脚本校验输入及冻结数值。无原始 IQ 访问或新采样。",""]
    table(["输入文件","SHA-256"],a["input_sha256"].items())
    (OUT/"summary.md").write_text("\n".join(lines),encoding="utf8")


def audit(report):
    old,hashes = verify()
    a,b = report["part_a"],report["part_b"]
    expected = [(name,t) for name in sim.NAMES for t in old["scenes"][name]["trials"]]
    if len(expected)!=9 or hashes!=a["input_sha256"] or a["particles"]!=1600:
        raise ValueError("Protocol")
    repeated = []
    map_diff,ate_diff = 0.,0.
    for (name,ref),t in zip(expected,a["trials"],strict=True):
        if (name,ref["seed"])!=(t["scene"],t["seed"]):
            raise ValueError("Unpaired trial")
        for k in sim.KEYS:
            m = t["maps"][k]
            target = ref["runs"][k]
            for q in ("path","samples"):
                np.testing.assert_array_equal(m[q],target[q])
            for q in ("sigma","ap_hat","p0"):
                map_diff = max(map_diff,float(np.max(abs(np.subtract(m[q],target["frames"][-1][q])))))
            field = np.asarray(m["prediction"])
            if m["edge"]!=480 or field.shape!=(*np.shape(m["sigma"])[-2:],len(m["p0"])) or map_diff>1e-5:
                raise ValueError("Map mismatch")
        first,second = [t["paths"][key] for key in SETS]
        frozen = ref["novel_path"]["120"]
        np.testing.assert_array_equal(first["truth"],frozen["truth"])
        np.testing.assert_array_equal(first["trajectories"]["odom_only"],frozen["trajectories"]["odom_only"])
        if first["truth"]==second["truth"]:
            repeated.append([name,t["seed"]])
        for k,key in zip(METHODS[:4],sim.METHODS):
            ate_diff = max(ate_diff,abs(first["metrics"][k]["ate_m"]-frozen["ate_m"][key]))
        if ate_diff>=1e-6 or min(second["novelty"]["union4"].values())<.7:
            raise ValueError("Control mismatch")
        for path in [first,second]:
            truth = np.array(path["truth"])
            if path["collisions"] or truth.shape!=(97,2) or list(path["trajectories"])!=METHODS:
                raise ValueError("Trajectory mismatch")
            for k in METHODS:
                est = np.array(path["trajectories"][k])
                if est.shape!=truth.shape:
                    raise ValueError("Shape mismatch")
                for q,v in score(truth,est,path["metrics"]["odom_only"]["ate_m"]).items():
                    np.testing.assert_allclose(v,path["metrics"][k][q],rtol=0,atol=1e-12)
            for k,v in path["blind_minus_known"].items():
                for q,d in v.items():
                    if path["metrics"]["blind_"+k][q]-path["metrics"]["known_"+k][q]!=d:
                        raise ValueError("Delta mismatch")
    if list(b["inputs"])!=list(INPUTS) or not b["reference_exact"]:
        raise ValueError("Real controls")
    for k,u in b["inputs"].items():
        full = u["full"]
        if len(u["folds"])!=35 or full["n_links"]!=35:
            raise ValueError("Incomplete LOO")
        for m in IMAGES:
            if np.any(np.array(full[m])[full["visited"]]):
                raise ValueError("Nonzero measured tile")
        for h,f in enumerate(u["folds"]):
            if (f["index"]!=h or f["train_indices"]!=np.delete(np.arange(35),h).tolist()
                    or set(f["prediction_db"])!=set(PREDICTORS) or f["truth_db"]!=b["power_db"][h]):
                raise ValueError("Invalid fold")
    return dict(explorations=36,trajectories=126,shared_routes=repeated,blind_refits=140,
                power_predictions=700,real_fields=10,max_map_abs_error=map_diff,max_ate_abs_error_m=ate_diff)


def publish(report):
    report["checks"] = audit(report)
    print(report["checks"])
    summary(report)
    files = figures(report)
    report["artifacts"] = {p.relative_to(OUT).as_posix():sim.digest(p) for p in [OUT/"summary.md",*files]}
    report["report_script_sha256"] = sim.digest(Path(__file__))


def versions():
    import scipy
    return dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,torch=str(torch.__version__))


def main():
    args = sys.argv[1:]
    if args not in (["--sim"],["--real"],["--report"]):
        raise SystemExit("Run --sim, then --real, then --report in the respective frozen environments.")
    _,hashes = verify()
    if args!=["--report"] and git("status","--porcelain"):
        raise RuntimeError("Commit inputs first")
    if args==["--sim"]:
        save(dict(sim_commit=git("rev-parse","HEAD"),sim_versions=versions(),part_a=part_a()))
        return
    report = read(METRICS)
    if hashes!=report["part_a"]["input_sha256"]:
        raise ValueError("Changed inputs")
    if args==["--real"]:
        report.update(real_commit=git("rev-parse","HEAD"),real_versions=versions(),part_b=part_b())
        report.pop("artifacts",None)
    else:
        publish(report)
    save(report)


if __name__=="__main__":
    main()

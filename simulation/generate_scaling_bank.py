"""WO-03i. Stream nested CFR slices, retain observables and aggregate post-hoc checks."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from generate_scene_bank import (OUT,ROOT,MANIFEST,config_digest,environment,git,make_scene,
                                 raster,sha,specifications,write_json)
sys.path.insert(0,str(ROOT/"src"))
from prowl_tomo.wideband import extract,SPACING_HZ

TARGET = MANIFEST.with_name("sim_scenes_scaling_v1.json")
CFG = json.loads((ROOT/"configs/experiments_wo03i.yaml").read_text())
BWS = CFG["bandwidth_mhz"]


def reference_only(paths):
    """Only called AFTER processing all CFRs. Never export a path label or oracle grid."""
    kind = paths.interactions.numpy()
    straight = paths.valid.numpy() & ((kind==0)|(kind==4)).all(0)
    re,im = [x.numpy()[:,0,:,0,:].astype(float) for x in paths.a]
    return ((re**2+im**2)*straight).sum(-1)


def diagnose(ref,grid,valid):
    mask = (ref>0) & valid[None]
    db = 15+10*np.log10(ref[mask])
    stats = dict(available=int(mask.sum()),missing=int(valid.sum()*6-mask.sum()),errors={})
    for key in ["total_20","fp_20","fp_160","fp_320"]:
        err = grid[key][mask]-db
        stats["errors"][key] = dict(mae_db=float(abs(err).mean()),sd_db=float(err.std()),
                                    bias_db=float(err.mean()),over_6db=float((err>6).mean()),
                                    p95_abs_db=float(np.percentile(abs(err),95)))
    return stats


def generate(rt,spec,p,data,n):
    valid = ~data["obstacle_mask"]
    shape = (6,*valid.shape)
    grid = dict(valid_rx=valid,ap_xyz_m=data["ap_xyz_m"])
    for key in ["total_24"]+[f"{k}_{bw}" for bw in BWS for k in ("total","fp","spread")]:
        grid[key] = np.full(shape,0 if key.startswith("spread") else -225,dtype=np.float32)
    ref = np.zeros(shape)
    retries = {"2400":0,"5200":0}
    y,x = np.where(valid)
    solver = rt.PathSolver()

    # Keep source batching identical to WO-02 for original APs.
    for a,b,carrier in [(0,n,2400),(n,6,2400),(0,n,5200),(n,6,5200)]:
        with tempfile.TemporaryDirectory() as tmp:
            high = dict(p,frequency_hz=5200000000,bandwidth_hz=320000000,subcarriers=1024)
            scene = make_scene(rt,Path(tmp),spec,high if carrier==5200 else p,data["ap_xyz_m"][a:b])
            size = 512 if carrier==5200 else 32
            freq = np.arange(-size,size)*SPACING_HZ
            batch = p["batch_rx"]
            for start in range(0,len(y),batch):
                rows,cols = y[start:start+batch],x[start:start+batch]
                names = []
                for i,(r,c) in enumerate(zip(rows,cols)):
                    names.append(f"rx{i}")
                    scene.add(rt.Receiver(names[-1],position=[float(data["grid_x_m"][c]),
                                           float(data["grid_y_m"][r]),p["rx_z_m"]]))
                paths = solver(scene,**p["solver"])
                h = paths.cfr(frequencies=freq,normalize=False,normalize_delays=False,
                              out_type="numpy")[:,0,:,0,0,:]
                missing = ~np.any(h!=0,axis=-1)
                backup = None
                if missing.any():
                    retries[str(carrier)] += int(missing.sum())
                    print("Retry",carrier,a,start,missing.sum(),flush=True)
                    backup = solver(scene,**dict(p["solver"],max_depth=5,samples_per_src=131072))
                    extra = backup.cfr(frequencies=freq,normalize=False,normalize_delays=False,
                                       out_type="numpy")[:,0,:,0,0,:]
                    h = np.where(missing[...,None],extra,h)
                if carrier==2400:
                    if not np.any(h!=0,axis=-1).all():
                        raise ValueError("No 2.4 GHz path after retry")
                    grid["total_24"][a:b,rows,cols] = (15+10*np.log10((abs(h.astype(complex))**2).mean(-1))).T
                    scene.remove(names)
                    continue
                for bw in BWS:
                    half = int(bw*1e6/SPACING_HZ)//2
                    results = extract(h[...,512-half:512+half])
                    for key,v in zip(("fp","total","spread"),results):
                        grid[f"{key}_{bw}"][a:b,rows,cols] = v.T
                values = reference_only(paths)
                if backup is not None:
                    values = np.where(missing,reference_only(backup),values)
                ref[a:b,rows,cols] = values.T
                scene.remove(names)
                del paths
            del scene
    return grid,dict(diagnose(ref,grid,valid),retry_depth5_samples131072=retries)


def run(verify=False):
    cfg = specifications()
    p = cfg["physics"]
    sources = [json.loads(f.read_text()) for f in (MANIFEST,MANIFEST.with_name("sim_scenes_5ghz_v1.json"))]
    if verify:
        record = json.loads(TARGET.read_text())
    else:
        if git("status","--porcelain"):
            raise RuntimeError("Commit inputs first")
        import mitsuba as mi
        mi.set_variant("cuda_ad_mono_polarized")
        import sionna.rt as rt
        record = dict(generation_commit=git("rev-parse","HEAD"),environment=environment(mi),
                      config_sha256=config_digest(),physics=p,high_hz=5200000000,spacing_hz=SPACING_HZ,
                      bandwidth_mhz=BWS,scenes={},padding="Excluded solids only: -225 dBm and 0 ns")
    if (record["config_sha256"]!=config_digest() or record["physics"]!=p or record["bandwidth_mhz"]!=BWS
            or record["spacing_hz"]!=SPACING_HZ or record["high_hz"]!=5200000000):
        raise ValueError("Physics changed")
    for name,original in cfg["scenes"].items():
        path = OUT/name/"scene_data_scaling.npz"
        n = len(original["ap_xy_m"])
        spec = dict(original,ap_xy_m=original["ap_xy_m"]+CFG["extra_xy_m"][name])
        data = raster(spec,p,cfg["material_ids"])
        xy = data["ap_xyz_m"][:,:2]
        if len(np.unique(xy,axis=0))!=6 or np.linalg.matrix_rank(xy-xy[0])!=2:
            raise ValueError("Invalid APs")
        if not data["free_space_mask"][tuple((xy[:,::-1]/p["step_m"]).astype(int).T)].all():
            raise ValueError("AP clearance")
        if verify:
            with np.load(path) as z:
                grid = dict(z)
            stats = record["scenes"][name]["diagnostic"]
        else:
            print("Tracing",name,flush=True)
            grid,stats = generate(rt,spec,p,data,n)
        valid = ~data["obstacle_mask"]
        np.testing.assert_array_equal(grid["valid_rx"],valid)
        np.testing.assert_array_equal(grid["ap_xyz_m"],data["ap_xyz_m"])
        expected = {"total_24","valid_rx","ap_xyz_m"}|{f"{k}_{b}" for k in ("total","fp","spread") for b in BWS}
        if set(grid)!=expected or any(not np.isfinite(v).all() for v in grid.values()):
            raise ValueError("Invalid keys or nonfinite")
        for k in expected-{"ap_xyz_m","valid_rx"}:
            if grid[k].shape!=(6,*valid.shape) or (grid[k][:,valid] < (0 if k.startswith("spread") else -220)).any():
                raise ValueError(k)
        sources_sha,delta = [],[]
        for source,key in zip(sources,["total_24","total_20"]):
            entry = source["scenes"][name]
            old = ROOT/entry["npz"]
            if sha(old)!=entry["sha256"]:
                raise ValueError("Historical cache changed")
            sources_sha.append(entry["sha256"])
            with np.load(old) as z:
                np.testing.assert_array_equal(z["ap_xyz_m"],data["ap_xyz_m"][:n])
                diff = grid[key][:n,valid]-z["rssi_dbm"][:,valid]
                delta.append(float(np.sqrt(np.mean(diff**2))))
        if not verify:
            np.savez_compressed(path,**grid)
        item = dict(npz=path.relative_to(ROOT).as_posix(),sha256=sha(path),source_sha256=sources_sha,
                    ap_xyz_m=data["ap_xyz_m"].tolist(),original_count=n,valid_rx=int(valid.sum()),
                    nonfinite=0,original_total_rmse_db=delta,diagnostic=stats)
        if verify and record["scenes"][name]!=item:
            raise ValueError("Manifest mismatch")
        record["scenes"][name] = item
        print(name,item["sha256"],delta,stats,flush=True)
    if not verify:
        write_json(TARGET,record)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--verify"]):
        raise SystemExit("Use --verify to audit")
    run(bool(sys.argv[1:]))

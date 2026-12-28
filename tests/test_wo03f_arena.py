import inspect
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from prowl_tomo.inr_field import FourierField, Links, withheld, fit_inr
from prowl_tomo.pnp_prior import layout, synthetic, SmallUNet, refine
from prowl_tomo.rf_field import RadioField


def fixture():
    xy = torch.tensor([[.125,.125],[.375,.125],[.625,.125],[.875,.125],[1.125,.125]])
    ap = torch.tensor([[1.5,1.5],[.3,1.6]])
    mask = torch.zeros((9,10),dtype=torch.bool)
    mask[0,:5] = True
    return Links(xy,ap,torch.full((5,4),-42.),mask,torch.tensor([-25.,-25.,-32.,-32.]),.25,16,.7,2.,15.)


def test_inr_ray_gradients():
    l = fixture()
    m = FourierField(l.visited.shape)
    f = m(l.visited)
    l.predict(f,l.initial).sum().backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in m.parameters())
    assert f[:,l.visited].count_nonzero()==0


def test_mask_groups_both_bands_and_duplicate_links():
    xy = np.tile(np.arange(200).reshape(100,2),(2,1))
    m = withheld(xy,3,42)
    assert m.mean()==.2
    np.testing.assert_array_equal(m[:100],m[100:])
    np.testing.assert_array_equal(m[:,:3],m[:,3:])


def test_synthetic_geometry_is_independent(monkeypatch):
    assert list(inspect.signature(layout).parameters)==["seed"]
    with monkeypatch.context() as patch:
        def forbidden(*args,**kwargs):
            raise AssertionError("external input")
        patch.setattr(np,"load",forbidden)
        patch.setattr(Path,"read_text",forbidden)
        patch.setattr(Path,"read_bytes",forbidden)
        patch.setattr("builtins.open",forbidden)
        plans = [layout(306041+i) for i in range(360)]
        x,y,_ = synthetic(306042)
    assert len({meta["sha256"] for _,meta in plans})==360
    assert sum(meta["oblique"]>0 for _,meta in plans)>=180
    assert all(3<=len(meta["ap_yx"])<=4 for _,meta in plans)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert x.shape[0]==4 and y.shape[0]==2
    for field,_ in plans:
        assert np.all((field==0)|((field>=3)&(field<=15)))
    for path in (ROOT/"outputs/sim_scenes").glob("scene_*/scene_data.npz"):
        with np.load(path) as d:
            truth = d["internal_obstacle_mask"]
        assert all(not np.array_equal(f[0]>0,truth) for f,_ in plans)


def test_three_projections_and_frozen_network():
    import json
    cfg = json.loads((ROOT/"configs/experiments_wo03e.yaml").read_text())
    l = fixture()
    baseline = RadioField(l.visited.shape,l.ap.numpy(),cfg,17,"cpu",bands=2)
    baseline.fit(l.xy,l.observed,None,3,visited_cells=np.argwhere(l.visited.numpy()))
    field = baseline.field().detach().mean(0)
    net = SmallUNet()
    state = [p.detach().clone() for p in net.parameters()]
    pnp,_,info = refine(l,field,l.initial,net,dict(rounds=2,steps=2,blend=.3,anchor=.1,lr=.1,max_observed_increase_db=.5))
    inr,_,_ = fit_inr(l,dict(width=96,frequencies=8,steps=4,check_every=2,patience=2,lr=.001,l1=.1),17)
    for f in (field,inr,pnp):
        assert torch.isfinite(f).all() and f.min()>=0 and not f[:,l.visited].any()
    assert len(info["rounds"])==2
    assert all(torch.equal(v,p) and not p.requires_grad for v,p in zip(state,net.parameters()))


def test_masked_targets_cannot_affect_one_gradient_update():
    from dataclasses import replace
    l = fixture()
    cfg = dict(width=96,frequencies=8,steps=1,check_every=1,patience=1,lr=.003,l1=.1)
    mask = withheld(l.xy.numpy(),len(l.ap),17)
    changed = l.observed.clone()
    changed[mask] += 80
    original = fit_inr(l,cfg,17)
    modified = fit_inr(replace(l,observed=changed),cfg,17)
    torch.testing.assert_close(original[0],modified[0],rtol=0,atol=0)
    torch.testing.assert_close(original[1],modified[1],rtol=0,atol=0)
    assert original[2]["validation_rmse_db"] != modified[2]["validation_rmse_db"]


def test_false_alarms_exclude_shell_and_visited():
    sys.path.insert(0,str(ROOT/"scripts"))
    from run_wo03f_arena import evaluate
    l = fixture()
    l.visited[1,1] = True
    field = torch.zeros(2,9,10)
    field[:,2,2:4] = 5
    field[:,8,8] = 8
    wall = np.zeros((9,10),bool)
    wall[2,2] = True
    d = dict(internal_obstacle_mask=wall,free_space_mask=~wall,material_id_grid=wall.astype(int),
             rssi_dbm=np.zeros((2,9,10)))
    m = evaluate(l,(field,l.initial,{}),[d,d],dict(occupancy_threshold_db_per_m=4))["metrics"]
    assert m["air_false_alarm_rate"]==1/54 and m["wall_precision"]==.5 and m["wall_recall"]==1


def test_calibrated_consensus_is_finite_and_projected():
    l = fixture()
    field = l.project(torch.full((2,9,10),2.))
    prior = SmallUNet()
    sigma,power,history = refine(l,field,l.initial,prior,
        dict(rounds=3,steps=3,blend=.38,anchor=.18,lr=.13,max_observed_increase_db=.55),
        soft_threshold=2.)
    assert not sigma[:,l.visited].any()
    assert torch.isfinite(sigma).all() and torch.isfinite(power).all() and sigma.min()>=0
    assert all(r["proximal_db"]<=history["observed_limit_db"] for r in history["rounds"])
    assert not any(p.requires_grad for p in prior.parameters())

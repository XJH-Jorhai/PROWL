from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from prowl_tomo.rf_field import RadioField,los_gate,los_penalty
from prowl_tomo.inr_field import Links,fit_inr,withheld
from prowl_tomo.pnp_prior import refine,SmallUNet

LOS = dict(tau_los=4.,s_los=1.,beta_asym=2.,lambda_los=3.)


def fixture():
    xy = torch.tensor([[.125,.125],[.375,.125],[.625,.125],[.875,.125],[1.125,.125]])
    ap = torch.tensor([[1.5,1.5],[.3,1.6]])
    visited = torch.zeros((9,10),dtype=torch.bool)
    visited[0,:5] = True
    return Links(xy,ap,torch.full((5,4),-42.),visited,torch.tensor([-25.,-25.,-32.,-32.]),.25,16,.7,2.,15.)


def test_los_gate_and_gradients():
    x = torch.tensor([-5.,4.,20.],dtype=torch.double,requires_grad=True)
    g = los_gate(x,LOS)
    assert g[0]>.999 and g[1]==.5 and g[2]<1e-6
    assert (torch.autograd.grad(g.sum(),x)[0]<0).all()
    a = torch.tensor([2.,7.,12.],dtype=torch.double,requires_grad=True)
    assert torch.autograd.gradcheck(lambda f,z:los_penalty(f,0.,z,LOS),(x,a))


def test_asymmetry_direction_and_explicit_carving():
    a = torch.tensor([2.,6.])
    loss = los_penalty(torch.full_like(a,4.),0.,a,dict(LOS,lambda_los=0))
    torch.testing.assert_close(loss,torch.tensor([0.,2.]))
    x = torch.tensor([0.,18.])
    penalty = los_penalty(x,0.,a,dict(LOS,beta_asym=1))
    torch.testing.assert_close(penalty,3*los_gate(x,LOS)*a)
    assert penalty[0]>5 and penalty[1]<.001


def test_inr_mask_also_blocks_los_gradients():
    links = fixture()
    cfg = dict(width=96,frequencies=8,steps=1,check_every=1,patience=1,lr=.003,l1=.1)
    mask = withheld(links.xy.numpy(),len(links.ap),17)
    obs = links.observed.clone()
    obs[mask] += 80
    a = fit_inr(links,cfg,17,los=LOS)
    b = fit_inr(replace(links,observed=obs),cfg,17,los=LOS)
    assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1])
    assert a[2]["validation_rmse_db"]!=b[2]["validation_rmse_db"]


def test_disabled_and_projected_paths():
    l = fixture()
    cfg = json.loads((ROOT/"configs/experiments_wo03e.yaml").read_text())
    f = json.loads((ROOT/"configs/experiments_wo03f.yaml").read_text())
    net = SmallUNet()
    def fit(**kw):
        m = RadioField(l.visited.shape,l.ap.numpy(),cfg,17,"cpu",bands=2)
        m.fit(l.xy,l.observed,None,5,visited_cells=np.argwhere(l.visited.numpy()),**kw)
        x = m.field().detach().mean(0)
        y,_,_ = fit_inr(l,dict(f["inr"],steps=10),17,**kw)
        z,_,_ = refine(l,x,l.initial,net,dict(f["pnp"],steps=2),soft_threshold=2.,**kw)
        return x,y,z
    for default,disabled,enabled in zip(fit(),fit(los=None),fit(los=LOS)):
        assert torch.equal(default,disabled)
        assert torch.isfinite(enabled).all() and enabled.min()>=0 and not enabled[:,l.visited].any()


def test_ray_cleaning_at_fixed_power():
    l = fixture()
    links = replace(l,observed=l.free_path(l.initial))
    field = torch.ones((2,*l.visited.shape),requires_grad=True)
    projected = links.project(field)
    gradient, = torch.autograd.grad(links.carving(projected,l.initial,LOS).sum(),field)
    assert not gradient[:,l.visited].any() and (gradient>=0).all() and gradient.max()>0

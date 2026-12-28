"""Dual-band coordinate network and observation-only ray fitting primitives."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .rf_field import ray_loss, los_penalty


@dataclass(frozen=True)
class Links:
    xy: torch.Tensor
    ap: torch.Tensor
    observed: torch.Tensor
    visited: torch.Tensor
    initial: torch.Tensor
    step: float
    samples: int
    dz: float
    exponent: float
    prior_sd: float

    def free_path(self, power, xy=None):
        points = self.xy if xy is None else xy
        d2 = (points[:, None]-self.ap).square().sum(-1)+self.dz**2
        path = 5*self.exponent*d2.log10().repeat(1, 2)
        return power-path

    def predict(self, sigma, power, xy=None):
        points = self.xy if xy is None else xy
        return self.free_path(power,points)-ray_loss(sigma[None], points, self.ap[None], self.step, self.samples)[0]

    def carving(self, sigma, power, cfg):
        attenuation = ray_loss(sigma[None], self.xy, self.ap[None], self.step, self.samples)[0]
        return los_penalty(self.free_path(power), self.observed, attenuation, cfg)

    def project(self, sigma):
        return sigma.clamp_min(0).masked_fill(self.visited, 0)

    def prior(self, power):
        return .5*((power-self.initial)/self.prior_sd).square().mean()


class FourierField(nn.Module):
    def __init__(self, shape, width=112, frequencies=32):
        super().__init__()
        h,w = shape
        xy = (torch.from_numpy(np.indices(shape)[::-1].copy()).float().movedim(0,-1)+.5)
        xy = xy/torch.tensor([w,h])-.5
        basis = torch.randn(2, frequencies)*4
        # Include axis frequencies alongside oblique random features.
        axis = torch.eye(2).repeat_interleave(6,dim=1)*torch.arange(1,7).repeat(2)
        phase = 2*torch.pi*xy @ torch.cat([basis,axis],dim=1)
        features = torch.cat([xy,phase.sin(),phase.cos()],dim=-1)
        self.register_buffer("features",features)
        self.net = nn.Sequential(nn.Linear(features.shape[-1],width),nn.SiLU(),
                                 nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2),nn.Softplus())

    def forward(self, visited):
        return self.net(self.features).movedim(-1,0).masked_fill(visited,0)


def withheld(xy, n_ap, seed):
    """Mask both bands and every repeat of a receiver/AP pair as a group."""
    _,ids = np.unique(xy,axis=0,return_inverse=True)
    groups = ids[:,None]*n_ap+np.arange(n_ap)
    order = np.random.default_rng(seed).permutation(groups.max()+1)
    counts = np.bincount(groups.ravel())[order].cumsum()
    stop = np.argmin(abs(counts-.2*groups.size))+1
    return np.tile(np.isin(groups,order[:stop]),(1,2))


def fit_inr(links, cfg, seed, *, los=None):
    torch.manual_seed(seed)
    device = links.xy.device
    model = FourierField(links.visited.shape,cfg["width"],cfg["frequencies"]).to(device)
    p = nn.Parameter(links.initial.clone())
    opt = torch.optim.Adam([dict(params=model.parameters(),lr=cfg["lr"]),dict(params=[p],lr=.055)])
    mask = torch.as_tensor(withheld(links.xy.cpu().numpy(),len(links.ap),seed),device=device)
    visible = (~mask).float()
    best, stale, trace = float("inf"), 0, []
    for i in range(1,cfg["steps"]+1):
        opt.zero_grad(set_to_none=True)
        field = model(links.visited)
        pred = links.predict(field,p)
        err = F.huber_loss(pred,links.observed,reduction="none",delta=4.)
        if los is not None:
            err = err + links.carving(field,p,los)
        loss = (visible*err).sum()/visible.sum()+cfg["l1"]*field.mean()+links.prior(p)
        loss.backward()
        opt.step()
        if i%cfg["check_every"]==0:
            with torch.no_grad():
                field = model(links.visited)
                r = links.predict(field,p)-links.observed
                value = r[mask].square().mean().sqrt().item()
                trace.append([i,value])
                if value < best:
                    best, stale, chosen = value, 0, (field.clone(),p.detach().clone(),i)
                else:
                    stale += 1
                if stale>=cfg["patience"]:
                    break
    sigma,power,step = chosen
    return sigma,power,dict(best_step=step,validation_rmse_db=best,validation_trace=trace,
                            masked_links=int(mask.sum()),total_links=mask.numel())

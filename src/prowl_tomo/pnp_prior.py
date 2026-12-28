"""Synthetic-only structural prior. No file/config/scene input to the generator."""
import hashlib
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from torch import nn
from torch.nn import functional as F

from .rf_field import ray_loss


def layout(seed):
    g = np.random.default_rng(seed)
    h,w = map(int,g.integers(33,64,2))
    step = float(g.uniform(.16,.36))
    y,x = np.indices((h,w))
    field = np.zeros((2,h,w),np.float32)
    nwall, pillars = int(g.integers(4,11)), int(g.integers(0,6))
    oblique = 0
    for i in range(nwall):
        if (i==0 and seed%2==0) or g.random()<.22:
            angle = g.uniform(.32,1.24)*g.choice([-1,1])
            oblique += 1
        else:
            angle = g.choice([0,np.pi/2])
        dx,dy = x-g.uniform(.16,.84)*w,y-g.uniform(.16,.84)*h
        a,b = np.cos(angle),np.sin(angle)
        along = a*dx+b*dy
        half = g.uniform(.16,.49)*min(h,w)
        door = g.uniform(-.55,.55)*half
        wall = ((abs(-b*dx+a*dy)<g.uniform(.55,1.25)) & (abs(along)<half)
                & (abs(along-door)>g.uniform(1.4,3.1)))
        field[:,wall] = g.uniform(3,15,(2,1))
    for _ in range(pillars):
        block = (abs(x-g.uniform(3,w-3))<g.uniform(1.5,4)) & (abs(y-g.uniform(3,h-3))<g.uniform(1.5,4))
        field[:,block] = g.uniform(3,15,(2,1))
    free = np.argwhere(field[0]==0)
    ap = free[g.choice(len(free),g.integers(3,5),replace=False)]
    meta = dict(seed=seed,shape=[h,w],spacing=step,pillars=pillars,oblique=oblique,
                wall_count=nwall,ap_yx=ap.tolist(),sha256=hashlib.sha256((field[0]>0).tobytes()).hexdigest())
    return field,meta


def synthetic(seed):
    """Sample independent noisy attenuation links, then use projected accelerated least squares."""
    clean,meta = layout(seed)
    g = np.random.default_rng([seed,97])
    _,h,w = clean.shape
    ap = np.array(meta["ap_yx"])
    free = np.argwhere(clean[0]==0)
    rx = free[g.choice(len(free),int(g.integers(155,315)),replace=False)]
    visited = np.zeros((h,w),bool)
    visited[tuple(rx.T)] = True
    delta = rx[:,None]-ap
    t = (np.arange(96)+.5)/96
    ij = np.rint(ap[:,None,:]+delta[:,:,None,:]*t[:,None]).astype(int)
    cols = (ij[...,0]*w+ij[...,1]).reshape(-1,len(t))
    length = np.linalg.norm(delta,axis=-1).ravel()*meta["spacing"]
    n = len(cols)
    matrix = csr_matrix((np.repeat(length/len(t),len(t)).astype('f'),
                         (np.repeat(np.arange(n),len(t)),cols.ravel())),shape=(n,h*w))
    y = matrix @ clean.reshape(2,-1).T
    fading = gaussian_filter(g.normal(size=(2,len(ap),h,w)),(0,0,1.7,1.7))
    fading *= g.uniform(.6,2.3)/fading.std()
    y += fading[:,:,rx[:,0],rx[:,1]].transpose(2,1,0).reshape(n,2)+g.normal(0,.7,y.shape)
    cover = np.asarray(matrix.sum(0)).reshape(h,w)
    # Power iteration for the Lipschitz step, using synthetic rays only.
    v = np.ones((h*w,1),np.float32)
    for _ in range(10):
        v = matrix.T@(matrix@v)
        norm = np.linalg.norm(v)
        v /= norm
    z = prev = np.zeros((h*w,2),np.float32)
    for i in range(36):
        estimate = np.maximum(0,z-(matrix.T@(matrix@z-y)+.035)*(.9/norm))
        estimate[visited.ravel()] = 0
        z = estimate+(estimate-prev)*(i/(i+3))
        prev = estimate
    rough = gaussian_filter(estimate.T.reshape(2,h,w),(0,.55,.55))
    rough[:,visited] = 0
    inputs = np.concatenate([rough/10,visited[None],(cover/(cover.mean()+cover))[None]])
    return inputs.astype('f'),clean/10,meta


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.SiLU())


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a,self.b,self.c = block(4,16),block(16,32),block(32,48)
        self.d,self.e = block(80,32),block(48,16)
        self.out = nn.Conv2d(16,2,1)

    def forward(self,x):
        a = self.a(x)
        b = self.b(F.avg_pool2d(a,2))
        c = self.c(F.avg_pool2d(b,2))
        d = self.d(torch.cat([b,F.interpolate(c,size=b.shape[-2:])],1))
        e = self.e(torch.cat([a,F.interpolate(d,size=a.shape[-2:])],1))
        return F.softplus(self.out(e)-2)*(1-x[:,2:3])


def train_prior(cfg,device):
    start = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    n = cfg["train"]
    total = n+cfg["validation"]
    batch = np.zeros((total,7,64,64),np.float32)
    records = []
    for j in range(total):
        x,y,meta = synthetic(cfg["seed"]+j)
        h,w = meta["shape"]
        batch[j,:4,:h,:w],batch[j,4:6,:h,:w],batch[j,6,:h,:w] = x,y,1
        records.append(meta)
    if len({m["sha256"] for m in records})!=total:
        raise ValueError("Duplicate geometry")
    tensor = torch.as_tensor(batch,device=device)
    net = SmallUNet().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["epochs"],eta_min=.0002)

    def loss(data):
        x,y,valid = data[:,:4],data[:,4:6],data[:,6:]
        error = (net(x)-y).square()*(1+.65*(y>0))
        return (error*valid).sum()/(2*valid.sum())

    history,best = [],float("inf")
    for epoch in range(cfg["epochs"]):
        net.train()
        total_loss = 0.
        for idx in torch.randperm(n,device=device).split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            value = loss(tensor[idx])
            value.backward()
            opt.step()
            total_loss += value.detach()*len(idx)
        sched.step()
        net.eval()
        with torch.no_grad():
            val = loss(tensor[n:]).item()
            history.append([float(total_loss/n),val])
            if val<best:
                best,chosen = val,epoch+1
                state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if (epoch+1)%5==0:
            print("epoch",epoch+1,history[-1],flush=True)
    return state,dict(geometry=records,history=history,best_epoch=chosen,seconds=time.perf_counter()-start)


def coverage(links):
    with torch.enable_grad():
        raw = torch.ones_like(links.visited,dtype=torch.float32,requires_grad=True)
        total = ray_loss(raw[None],links.xy,links.ap[None],links.step,links.samples).sum()
        count, = torch.autograd.grad(total,raw)
    return count/(count.mean()+count)


@torch.no_grad()
def calibrate(net, synthetic_cfg, cfg):
    """Select nonnegative soft shrinkage for precision using synthetic validation only."""
    device = next(net.parameters()).device
    net.eval()
    grid = np.array(cfg["thresholds_db_per_m"])
    beta2 = cfg["beta"]**2
    scores = []
    start = synthetic_cfg["seed"]+synthetic_cfg["train"]
    for seed in range(start,start+synthetic_cfg["validation"]):
        x,y,_ = synthetic(seed)
        prior = 10*net(torch.from_numpy(x[None]).to(device))[0].cpu().numpy()
        prediction = np.maximum(0,prior[None]-grid[:,None,None,None]).mean(1)>=cfg["detection_db_per_m"]
        wall = y[0]>0
        tp = (prediction & wall).sum((1,2))
        scores.append((1+beta2)*tp/(beta2*wall.sum()+prediction.sum((1,2))))
    means = np.mean(scores,axis=0)
    return dict(soft_threshold=float(grid[means.argmax()]),mean_f_beta=means.tolist())


def refine(links, initial, power, net, cfg, *, soft_threshold=None, los=None):
    """Alternate projected physical updates and a frozen proximal denoiser."""
    net.eval().requires_grad_(False)
    cover = coverage(links)
    sigma,p = initial.clone(),power.clone()
    trace = []

    def error(field,intercept):
        return (links.predict(field,intercept)-links.observed).square().mean().sqrt().item()

    limit = error(sigma,p)+cfg["max_observed_increase_db"]
    for _ in range(cfg["rounds"]):
        anchor = sigma.detach()
        field = nn.Parameter(anchor.clone())
        bias = nn.Parameter(p.clone())
        opt = torch.optim.Adam([dict(params=[field],lr=cfg["lr"]),dict(params=[bias],lr=.03)])
        for _ in range(cfg["steps"]):
            opt.zero_grad(set_to_none=True)
            projected = links.project(field)
            data = F.huber_loss(links.predict(projected,bias),links.observed,delta=4.)
            if los is not None:
                data = data + links.carving(projected,bias,los).mean()
            tv = sum(projected.diff(dim=d).abs().mean() for d in (1,2))
            loss = data+cfg["anchor"]*(projected-anchor).square().mean()+.25*tv+.2*projected.mean()+links.prior(bias)
            loss.backward()
            opt.step()
            with torch.no_grad():
                field.clamp_(min=0)
        with torch.no_grad():
            raw,p = links.project(field),bias.detach()
            x = torch.cat((raw/10,links.visited[None].float(),cover[None]))
            prior = links.project(10*net(x[None])[0])
            if soft_threshold is not None:
                # Conservative consensus: the denoiser can remove unsupported mass,
                # but only a physics update may introduce new support.
                prior = torch.minimum(raw,(prior-soft_threshold).clamp_min(0))
            alpha = cfg["blend"]
            sigma = raw.lerp(prior,alpha)
            while error(sigma,p)>limit and alpha>.001:
                alpha *= .5
                sigma = raw.lerp(prior,alpha)
            if soft_threshold is not None:
                # Closed-form offset correction uses only the acquired links.
                residual = links.observed-links.predict(sigma,p)
                precision = 1/links.prior_sd**2
                p = p+(residual.sum(0)+precision*(links.initial-p))/(len(residual)+precision)
            trace.append(dict(physical_db=error(raw,p),blend=alpha,proximal_db=error(sigma,p)))
    return sigma,p,dict(rounds=trace,observed_limit_db=limit)

"""Differentiable attenuation tomography. Inputs are observed links and room extent."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def los_gate(excess_db, cfg):
    """Confidence from the current free-space prediction minus measured RSSI."""
    return torch.sigmoid((cfg["tau_los"]-excess_db)/cfg["s_los"])


def los_penalty(free, observed, attenuation, cfg, delta=4.):
    """Extra per-link cost. Reduce only after applying visibility/bootstrap weights."""
    excess = free-observed
    over = (attenuation-excess).relu()
    asymmetric = (cfg["beta_asym"]-1)*F.huber_loss(
        over, torch.zeros_like(over), reduction="none", delta=delta)
    return asymmetric+cfg["lambda_los"]*los_gate(excess,cfg)*attenuation


def cfr_weight(std_db, cfg):
    """Unit weight up to the higher of an absolute floor and this AP's observed 90th percentile."""
    cutoff = torch.quantile(std_db, cfg["cfr_quantile"], dim=0).clamp_min(cfg["cfr_floor_db"])
    excess = (std_db - cutoff).clamp_min(0)
    return 1 - (1-cfg["cfr_min_weight"])*excess/(1+excess)


def ray_loss(sigma, xy, ap, spacing, samples):
    """Midpoint quadrature on horizontal rays. Axes: ensemble, receiver, AP."""
    e, h, w = sigma.shape[0], *sigma.shape[-2:]
    delta = xy[None, :, None] - ap[:, None]
    t = (torch.arange(samples, device=xy.device, dtype=xy.dtype) + 0.5) / samples
    points = ap[:, None, :, None] + delta[..., None, :] * t[:, None]
    grid = 2 * points / xy.new_tensor([w*spacing, h*spacing]) - 1
    values = F.grid_sample(sigma.reshape(e, -1, h, w), grid.reshape(e, len(xy), -1, 2),
                           align_corners=False, padding_mode="border")
    loss = values.reshape(e, -1, len(xy), ap.shape[1], samples).mean(-1) * delta.norm(dim=-1)[:, None]
    return loss.transpose(1, 2).flatten(2)  # band-major AP columns


class RadioField(nn.Module):
    def __init__(self, shape, aps, cfg, seed, device, unknown=False, *, isotropic=False, initial_p0=None, bands=1):
        super().__init__()
        if bands not in (1, 2):
            raise ValueError("Expected one or two bands")
        self.bands = bands
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        e = cfg["ensemble"]
        self.isotropic = isotropic
        self.density = nn.Parameter(torch.zeros((e, bands*(1 if isotropic else 3), *shape), dtype=torch.float32, device=device))
        self.register_buffer("visited", torch.zeros(shape, dtype=torch.bool, device=device))
        self.warm_position = None
        initial = self.tensor(np.broadcast_to(aps, (e, *aps.shape)).copy())
        self.ap = nn.Parameter(initial, requires_grad=unknown)
        prior = np.broadcast_to(cfg["p0_prior_dbm"], (bands,)) if np.isscalar(cfg["p0_prior_dbm"]) else np.array(cfg["p0_prior_dbm"][:bands])
        self.register_buffer("prior", self.tensor(np.repeat(prior, len(aps))))
        power = self.rng.normal(self.prior.cpu().numpy(), 0.5, (e, bands*len(aps)))
        if initial_p0 is not None:
            power[:] = initial_p0
        self.power = nn.Parameter(self.tensor(power))
        groups = [dict(params=[self.density], lr=cfg["field_lr"]),
                  dict(params=[self.power], lr=cfg["power_lr"])]
        if unknown:
            groups.append(dict(params=[self.ap], lr=cfg["unknown_ap_lr_m"]))
        self.optimizer = torch.optim.Adam(groups)
        self.history = [aps.tolist()]

    def tensor(self, values):
        return torch.as_tensor(values, device=self.density.device, dtype=self.density.dtype)

    def unprojected_field(self):
        raw = self.density
        if not self.isotropic:
            fields = []
            for member, k in zip(raw, self.cfg["wall_basis_cells"], strict=True):
                h = F.avg_pool2d(member[0::3], (1,k), 1, (0,k//2))
                v = F.avg_pool2d(member[1::3], (k,1), 1, (k//2,0))
                fields.append(h + v + member[2::3]*0.3)
            raw = torch.stack(fields)
        return raw[:, 0] if self.bands == 1 else raw

    def field(self):
        return self.unprojected_field().masked_fill(self.visited, 0)

    def free_path(self, xy):
        cfg = self.cfg
        distance_sq = (xy[None, :, None] - self.ap[:, None]).square().sum(-1) + cfg["dz_m"]**2
        return self.power[:, None] - 5*cfg["path_exponent"]*distance_sq.log10().repeat(1, 1, self.bands)

    def forward(self, xy):
        return self.free_path(xy) - ray_loss(self.field(), xy, self.ap, self.cfg["step_m"], self.cfg["ray_samples"])

    @torch.no_grad()
    def constrain_ap(self):
        h, w = self.visited.shape
        step = self.cfg["step_m"]
        self.ap.copy_(self.ap.clamp_min(step/2).minimum(self.tensor([w,h])*step - step/2))

    def warmup(self, xy, observed):
        """Fit the upper RSSI envelope with zero attenuation, using observed links only."""
        cfg = self.cfg
        xy, obs = self.tensor(xy), self.tensor(observed)
        with torch.no_grad():
            self.density.zero_()
        opt = torch.optim.Adam([self.ap, self.power], lr=cfg["warmup_ap_lr_m"])
        # Nearest, strong observations carry more range information. Smooth weights
        # keep distant unshadowed samples in the fit and handle AP-specific gains.
        strength = 0.15 + 0.85*torch.sigmoid((obs-torch.quantile(obs, 0.70, dim=0))/3)
        for i in range(cfg["warmup_steps"]):
            opt.zero_grad(set_to_none=True)
            residual = self.free_path(xy) - obs
            loss = F.huber_loss(residual, torch.zeros_like(residual), delta=cfg["huber_db"], reduction="none")
            asymmetric = torch.where(residual > 0, cfg["shadow_weight"], 1.0)
            term = (loss*asymmetric*strength).mean(dim=1)/strength.mean(dim=0)
            objective = term.mean() + 0.5*((self.power-self.prior)/cfg["p0_prior_sd_db"]).square().mean()
            objective.backward()
            opt.step()
            self.constrain_ap()
            if (i+1)%20 == 0 or i+1 == cfg["warmup_steps"]:
                self.history.append(self.ap.detach().mean(0).cpu().tolist())
        self.warm_position = self.ap.detach().clone()
        return self.warm_position.mean(0).cpu().numpy()

    def fit(self, xy, observed, std, steps, *, visited_cells, los=None):
        cfg = self.cfg
        pos, targets = self.tensor(xy), self.tensor(observed)
        rc = torch.as_tensor(np.asarray(visited_cells), dtype=torch.long, device=pos.device)
        self.visited[rc[:,0], rc[:,1]] = True
        flown_y, flown_x = self.visited.nonzero(as_tuple=True)
        # Bayesian bootstrap over observed positions; paired policies share draws.
        bootstrap = self.tensor(self.rng.exponential(size=(len(self.ap), len(xy), 1)))
        weights = (0.5 + 0.5*bootstrap) * (1 if std is None else cfr_weight(self.tensor(std), cfg))
        weights = weights.expand(-1, -1, targets.shape[1])
        for i in range(steps):
            self.optimizer.zero_grad(set_to_none=True)
            raw = self.unprojected_field()
            sigma = raw.masked_fill(self.visited, 0)
            free = self.free_path(pos)
            attenuation = ray_loss(sigma, pos, self.ap, cfg["step_m"], cfg["ray_samples"])
            residual = free - attenuation - targets
            loss = F.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=cfg["huber_db"])
            if los is not None:
                loss = loss + los_penalty(free,targets,attenuation,los,cfg["huber_db"])
            if self.isotropic:
                dx = F.pad(sigma.diff(dim=-1),(0,1))
                dy = F.pad(sigma.diff(dim=-2),(0,0,0,1))
                tv = torch.linalg.vector_norm(torch.stack((dx,dy)), dim=0).mean()
            else:
                tv = sigma.diff(dim=-2).abs().mean() + sigma.diff(dim=-1).abs().mean()
            objective = ((weights*loss).sum((1, 2))/weights.sum((1, 2))).mean()
            objective += cfg["tv"]*tv + cfg["l1"]*sigma.mean()
            if self.bands == 2:
                # Group sparsity favours co-located support without tying magnitudes.
                objective += cfg.get("shared_support", 0.)*torch.linalg.vector_norm(sigma, dim=1).mean()
            # Also constrain the wall basis before hard projection; otherwise a
            # segment can cross a visited track with artificial holes punched in it.
            objective += cfg["visited_penalty"]*raw[...,flown_y,flown_x].square().mean()
            objective += 0.5*((self.power-self.prior)/cfg["p0_prior_sd_db"]).square().mean()
            if self.warm_position is not None:
                objective += 0.5*((self.ap-self.warm_position)/cfg["warmup_anchor_sd_m"]).square().mean()
            objective.backward()
            self.optimizer.step()
            with torch.no_grad():
                self.density.clamp_(min=0)
                if self.ap.requires_grad:
                    self.constrain_ap()
                    if (i+1) % 20 == 0 or i == steps-1:
                        self.history.append(self.ap.mean(0).cpu().tolist())

    @torch.no_grad()
    def predict(self, xy):
        return np.concatenate([self(self.tensor(batch)).cpu().numpy()
                               for batch in np.array_split(xy, max(1, (len(xy)+255)//256))], axis=1)

    @torch.no_grad()
    def sigma(self):
        return self.field().mean(0).cpu().numpy()

"""Causal exploration. No scene handle, ground-truth map or scoring callback."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from .planner import FlightGraph, tomo_gain
from .rf_field import RadioField


def rng(seed, stream):
    return np.random.default_rng([seed, stream])


def envelope(model, xy, obs):
    """Global 0.5 m range search with AP-specific robust intercepts, then local refinement."""
    cfg = model.cfg
    h, w = model.visited.shape
    candidates = np.indices((h, w))[:, 1::2, 1::2].reshape(2, -1)[::-1].T*cfg["step_m"]
    d2 = ((candidates[:, None]-xy)**2).sum(-1) + cfg["dz_m"]**2
    loss = 5*cfg["path_exponent"]*np.log10(d2)
    n = model.ap.shape[1]
    scores = np.zeros((len(candidates), n))
    for j, column in enumerate(obs.T):
        intercept = column + loss
        p = np.quantile(intercept, .80, axis=1)
        r = p[:, None]-intercept
        weight = .1 + .9/(1+np.exp((np.quantile(column, .75)-column)/2))
        scores[:, j % n] += (np.where(r > 0, .2, 1.)*np.sqrt(r*r+4)*weight).mean(1)
    with torch.no_grad():
        model.ap.copy_(model.tensor(candidates[scores.argmin(0)]))
    previous = model.density.detach().clone()
    model.warmup(xy, obs)
    with torch.no_grad():
        model.density.copy_(previous)
    for parameter in (model.ap, model.power):
        model.optimizer.state.pop(parameter, None)


def goal_route(graph, path, xy, model, spreads, gen):
    cfg = model.cfg
    elapsed = len(path)-1
    parent, dist = graph.tree(path[-1])
    goals = sorted(q for q, d in dist.items() if 0 < d <= cfg["edge_budget"]-elapsed
                   and (elapsed+d) % cfg["sample_every_edges"] == 0)
    if not goals:
        return [graph.edges[path[-1]][0]]
    n = min(len(goals), cfg["nbv_candidates"])
    goals = [goals[i] for i in ((np.arange(n)+gen.random(n))*len(goals)/n).astype(int)]
    travel = np.array([dist[q] for q in goals])*graph.step
    routes = [graph.path(parent, q) for q in goals]
    views = []
    for route in routes:
        measured = route[(elapsed+1) % 2::2]
        views.extend(measured[i] for i in np.rint(np.linspace(0, len(measured)-1, 5)[1:]).astype(int))
    unique, inv = np.unique(views, axis=0, return_inverse=True)
    points = graph.xy(unique)
    coverage = cKDTree(xy).query(points)[0]
    if elapsed < cfg["coverage_edges"]:
        gain = coverage
    else:
        ap_hat = model.ap.detach().mean(0).cpu().numpy()
        std = model.field().detach().std(0, unbiased=False).cpu().numpy()
        uncertainty = std if model.bands == 1 else std.mean(0)
        hint = spreads.reshape(len(xy), model.bands, -1).mean(1)
        gain = tomo_gain(points, ap_hat, xy, uncertainty, graph.step, cfg, hint)
        gain *= 1 + .12*coverage
    value = gain[inv].reshape(-1, 4) @ [.15, .2, .2, .45]
    return routes[np.argmax(value/(1+cfg["dist_weight_per_m"]*travel))]


def online_blind_active(shape, start, receive, sense, bands, cfg, seed, device):
    return _fly(shape, start, receive, sense, bands, cfg, seed, device, None)


def oracle_ap_active(shape, start, receive, sense, bands, cfg, seed, device, known_xy):
    return _fly(shape, start, receive, sense, bands, cfg, seed, device, known_xy)


def _fly(shape, start, receive, sense, bands, cfg, seed, device, known_xy):
    step = cfg["step_m"]
    possible = np.ones(shape, bool)
    possible[[0, -1], :] = possible[:, [0, -1]] = False
    path, samples, obs, spreads, frames, route = [start], [], [], [], [], []
    gen = rng(seed, 1)
    blind = known_xy is None
    for edge in range(cfg["edge_budget"]+1):
        here = path[-1]
        for blocked in sense(here):
            possible[blocked] = False
        if edge % cfg["sample_every_edges"] == 0:
            y, std = receive(here)
            samples.append(here)
            obs.append(y)
            spreads.append(std)
        if edge == 0:
            count = len(y)//bands
            initial = (rng(seed, 3).uniform(.5, np.array(shape[::-1])*step-.5, (count, 2))
                       if blind else known_xy)
            span = cfg["unknown_p0_offset_db"]
            p0 = np.repeat(cfg["p0_prior_dbm"][:bands], count) + rng(seed, 8).uniform(-span, span, len(y))
            model = RadioField(shape, initial, cfg, seed, device, unknown=blind,
                               initial_p0=p0, bands=bands)
            model.prior.copy_(model.tensor(p0))
        xy = (np.array(samples)[:, ::-1]+.5)*step
        checkpoint = edge in cfg["checkpoints_edges"]
        if edge and (edge % cfg["replan_edges"] == 0 or checkpoint):
            if blind and (edge <= cfg["coverage_edges"] or checkpoint or edge % 24 == 0):
                envelope(model, xy, np.array(obs))
            if edge >= cfg["coverage_edges"]:
                steps = cfg["checkpoint_steps"] if checkpoint else cfg["field_steps"]
                model.fit(xy, np.array(obs), np.array(spreads), steps, visited_cells=path)
            if checkpoint:
                grid = (np.indices(shape)[::-1].reshape(2, -1).T+.5)*step
                frames.append(dict(edge=edge, ap_hat=model.ap.detach().mean(0).cpu().numpy(),
                                   p0=model.power.detach().mean(0).cpu().numpy(),
                                   sigma=model.sigma(), prediction=model.predict(grid).mean(0).reshape(*shape, -1)))
                route = []
        if edge == cfg["edge_budget"]:
            break
        if not route or any(not possible[q] for q in route):
            graph = FlightGraph(possible, step)
            route = goal_route(graph, path, xy, model, np.array(spreads), gen)
        path.append(route.pop(0))
    return dict(path=path, samples=samples, initial_xy=initial, initial_p0=p0, frames=frames)

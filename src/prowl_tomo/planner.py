"""Four-connected flight graph. Policies receive measurements exclusively from past visits."""
from collections import deque

import numpy as np
from scipy.ndimage import gaussian_filter


class FlightGraph:
    def __init__(self, free, step):
        self.free = free
        self.step = step
        self.nodes = [tuple(p) for p in np.argwhere(free)]
        self.edges = {p: [] for p in self.nodes}
        for y, x in self.nodes:
            self.edges[y, x] = [q for q in ((y+1,x), (y,x+1), (y-1,x), (y,x-1)) if q in self.edges]

    def xy(self, cells):
        return (np.asarray(cells)[:, ::-1] + 0.5) * self.step

    def tree(self, start):
        parent, dist = {start: None}, {start: 0}
        queue = deque([start])
        while queue:
            p = queue.popleft()
            for q in self.edges[p]:
                if q not in parent:
                    parent[q], dist[q] = p, dist[p]+1
                    queue.append(q)
        return parent, dist

    @staticmethod
    def path(parent, goal):
        route = []
        while parent[goal] is not None:
            route.append(goal)
            goal = parent[goal]
        return route[::-1]

    def collisions(self, trajectory):
        return sum(q not in self.edges.get(p, ()) for p, q in zip(trajectory, trajectory[1:]))


def ray_cells(points, aps, shape, step, bins):
    """Midpoint quadrature, sub-cell spacing, axial angles modulo pi."""
    delta = points[:, None] - aps
    length = np.linalg.norm(delta, axis=-1)
    n = max(1, int(np.ceil(2*length.max()/step)))
    t = (np.arange(n)+0.5)/n
    grid = np.floor((aps[None,:,None] + delta[:,:,None]*t[:,None])/step).astype(int)
    flat = grid[...,1].clip(0,shape[0]-1)*shape[1] + grid[...,0].clip(0,shape[1]-1)
    angle = (np.arctan2(delta[...,1],delta[...,0]) % np.pi) * (bins/np.pi)
    return flat, angle.astype(int).clip(max=bins-1), length


def tomo_gain(points, aps, observed_xy, sigma_std, step, cfg, spreads=None):
    shape, bins = sigma_std.shape, cfg["angle_bins"]
    old, angles, _ = ray_cells(observed_xy, aps, shape, step, bins)
    crossed = np.zeros((sigma_std.size, bins), bool)
    crossed[old, angles[...,None]] = True
    cells, angles, length = ray_cells(points, aps, shape, step, bins)
    counts = crossed.sum(axis=1)[cells]
    fresh = ~crossed[cells, angles[...,None]]
    # A second, transverse ray can triangulate attenuation that a single view
    # only constrains along a line. Parallel rays provide little such leverage.
    bin_angles = np.arange(bins)*np.pi/bins
    transverse = np.sin(bin_angles[:,None]-bin_angles[None,:])**2
    crossing = crossed.astype(float) @ transverse
    crossing /= np.maximum(1, crossed.sum(axis=1))[:,None]
    diversity = (0.04 + fresh)*(1+crossing[cells,angles[...,None]])/(1+counts)
    std = sigma_std.ravel()[cells]
    utility = diversity + cfg["uncertainty_weight"] * (std/(2+std)) * (0.2+0.8*fresh)
    if spreads is not None:
        # Per-AP hints only at observed receivers, smoothed over nearby meter-scale cells.
        rc = np.floor(observed_xy/step).astype(int)
        cutoff = np.maximum(np.quantile(spreads, cfg["cfr_quantile"], axis=0), cfg["cfr_floor_db"])
        for j in range(len(aps)):
            hint = np.zeros(shape)
            np.maximum.at(hint, (rc[:,1],rc[:,0]), np.maximum(0, spreads[:,j]-cutoff[j]))
            hint = gaussian_filter(hint, 0.6/step)
            if hint.max() > 0:
                utility[:,j] *= 1 + cfg["cfr_boundary_bonus"]*fresh[:,j]*hint.ravel()[cells[:,j]]/hint.max()
    return (utility.mean(axis=-1)*length).sum(axis=-1)


class Planner:
    def __init__(self, policy, graph, rng):
        self.policy, self.graph, self.rng = policy, graph, rng
        self.queue = []
        # Serpentine lanes spaced 1.5 m apart; the graph connects separated segments.
        self.sweep = []
        for i, y in enumerate(sorted({p[0] for p in graph.nodes})[::6]):
            row = sorted(p for p in graph.nodes if p[0] == y)
            self.sweep.extend(row[::-1] if i % 2 else row)
        self.cursor = 0

    def step(self, path, xy, rssi, model, horizon, spreads=None):
        graph, current = self.graph, path[-1]
        neighbors = graph.edges[current]
        if self.policy == "random_walk":
            choices = [q for q in neighbors if len(path) == 1 or q != path[-2]] or neighbors
            return choices[self.rng.integers(len(choices))]
        if self.policy == "rssi_greedy":
            # Locally regress the strongest observed AP against visited coordinates.
            here = graph.xy([current])[0]
            offset = xy - here
            weight = np.exp(-np.sum(offset**2, axis=1)/2)
            j = np.argmax(rssi[-1])
            design = np.column_stack((np.ones(len(xy)), offset))
            coeff = np.linalg.solve(design.T @ (weight[:, None]*design) + np.diag([0.001,0.1,0.1]),
                                    design.T @ (weight*rssi[:, j]))
            choices = [q for q in neighbors if len(path) == 1 or q != path[-2]] or neighbors
            score = (graph.xy(choices)-here) @ coeff[1:] + self.rng.normal(0, 0.10, len(choices))
            return choices[int(np.argmax(score))]
        if not self.queue:
            parent, dist = graph.tree(current)
            if self.policy == "lawnmower":
                while self.sweep[self.cursor] == current:
                    self.cursor = (self.cursor+1) % len(self.sweep)
                goal = self.sweep[self.cursor]
                self.cursor = (self.cursor+1) % len(self.sweep)
                self.queue = graph.path(parent, goal)
            else:
                remaining = model.cfg["edge_budget"] - (len(path)-1)
                period = model.cfg["sample_every_edges"]
                candidates = sorted(p for p in dist if 0 < dist[p] <= remaining
                                    and (len(path)-1+dist[p])%period == 0)
                if not candidates:
                    return neighbors[0]
                n = min(len(candidates), model.cfg["nbv_candidates"])
                # Stratify the full row-major reachable list. Each stratum contributes one goal.
                ids = ((np.arange(n)+self.rng.random(n))*len(candidates)/n).astype(int)
                candidates = [candidates[i] for i in ids]
                aps = model.ap.detach().mean(0).cpu().numpy()
                sigma_std = model.field().detach().std(0, unbiased=False).cpu().numpy()
                routes = [graph.path(parent,p) for p in candidates]
                # Endpoint utility plus three interior quadrature views on the
                # actual shortest path, restricted to the receiver's sampling clock.
                views = []
                for route in routes:
                    measured = route[(period-len(path)%period)%period::period]
                    views.extend(measured[i] for i in np.rint(np.linspace(0,len(measured)-1,5)[1:]).astype(int))
                unique, inverse = np.unique(views,axis=0,return_inverse=True)
                view_gain = tomo_gain(graph.xy(unique), aps, xy, sigma_std, graph.step, model.cfg, spreads)
                gain = view_gain[inverse].reshape(-1,4) @ np.array([0.15,0.2,0.2,0.45])
                travel = np.array([dist[p] for p in candidates])*graph.step
                score = gain/(1 + model.cfg["dist_weight_per_m"]*travel)
                goal = candidates[int(np.argmax(score))]
                # Commit to the selected view so a doorway detour is actually traversed.
                self.queue = graph.path(parent, goal)
        return self.queue.pop(0)

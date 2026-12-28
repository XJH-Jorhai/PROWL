"""Sequential RF particle filter with a persistent two-axis odometry bias state."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def revisit(track_xy, cfg, rng):
    outbound = track_xy[:cfg["revisit_outbound_edges"]+1]
    truth = np.concatenate((outbound, outbound[-2::-1]))
    n = len(truth)-1
    angle = rng.uniform(-np.pi, np.pi)
    bias = cfg["endpoint_bias_m"] * np.array([np.cos(angle), np.sin(angle)])/n
    jitter = rng.normal(0, cfg["odom_increment_sd_m"], (n, 2))
    increments = np.diff(truth, axis=0) + bias + jitter - jitter.mean(axis=0)
    odom = np.vstack([truth[0], truth[0] + increments.cumsum(axis=0)])
    return truth, odom


def novel_outbound(graph, track, samples, cfg, rng):
    """Geometry-only selection. Stop at the first qualifying self-avoiding outbound walk."""
    flown = set(map(tuple, track))
    sampled = set(map(tuple, samples))
    region = set(flown)
    frontier = set(flown)
    for _ in range(int(cfg["explored_radius_m"]/graph.step)):
        frontier = {q for p in frontier for q in graph.edges[p]} - region
        region.update(frontier)
    start = tuple(track[0])
    steps = cfg["revisit_outbound_edges"]
    for _ in range(1024):
        path, used = [start], {start}
        while len(path) <= steps:
            choices = [q for q in graph.edges[path[-1]] if q in region and q not in used]
            if not choices:
                break
            # Prefer completely unflown cells and forward motion over tight meanders.
            direction = np.subtract(path[-1],path[-2]) if len(path)>1 else np.zeros(2)
            weights = np.array([(1 if q in flown else 8) *
                                (3 if np.array_equal(np.subtract(q,path[-1]), direction) else 1)
                                for q in choices], dtype=float)
            next_cell = choices[rng.choice(len(choices), p=weights/weights.sum())]
            path.append(next_cell)
            used.add(next_cell)
        if len(path)==steps+1:
            closed = path + path[-2::-1]
            if (np.mean([q not in sampled for q in closed]) >= cfg["novel_sample_fraction"]
                    and np.mean([q not in flown for q in closed]) >= cfg["novel_sample_fraction"]):
                return path
    raise ValueError("No qualifying novel path within the explored region")


def revisit_map(model, shape, xy, observed, cfg, *, use_residual=True):
    """Calibrate the fitted field near visited fingerprints. No truth raster enters."""
    step = cfg["step_m"]
    y, x = np.indices(shape)
    points = (np.column_stack((x.ravel(), y.ravel())) + 0.5)*step
    base = model.predict(points).mean(0)
    if not use_residual:
        return base.reshape(*shape, -1)
    residual = observed - model.predict(xy).mean(0)
    tree = cKDTree(xy)
    distance, idx = tree.query(points, k=min(8, len(xy)))
    weight = np.exp(-0.5*(distance/cfg["fingerprint_radius_m"])**2)
    adjustment = (residual[idx]*weight[..., None]).sum(axis=1)/(0.4+weight.sum(axis=1))[:, None]
    return (base + adjustment).reshape(*shape, -1)


def wall_loss(previous, proposed, sigma, step):
    """Line integral in dB plus a half-cell landing cost on learned density."""
    length = np.linalg.norm(proposed-previous, axis=1)
    count = max(1, int(np.ceil(2*length.max()/step)))
    t = np.r_[(np.arange(count)+0.5)/count, 1.]
    points = previous[:, None] + (proposed-previous)[:, None]*t[:, None]
    values = map_coordinates(sigma, points[..., ::-1].transpose(2, 0, 1)/step-0.5,
                             order=1, mode="nearest")
    return length*values[:, :-1].mean(1) + 0.5*step*values[:, -1]


def correct(odom, observations, radio_map, cfg, rng, *, sigma=None):
    n = cfg["particles"]
    step = cfg["step_m"]
    extent = np.array(radio_map.shape[:2][::-1])*step
    xy = np.broadcast_to(odom[0], (n, 2)).copy()
    bias = rng.normal(0, cfg["particle_bias_sd_m_per_edge"], (n, 2))
    logw = np.zeros(n)
    estimated = [odom[0]]
    for motion, measured in zip(np.diff(odom, axis=0), observations[1:]):
        previous = xy
        xy = previous + motion - bias + rng.normal(0, 0.015, (n, 2))
        if sigma is not None:
            logw -= cfg["wall_weight"]*wall_loss(previous, xy, sigma, step)
        bias += rng.normal(0, 0.001, (n, 2))
        coords = (xy[:, ::-1].T/step - 0.5)
        pred = np.column_stack([map_coordinates(layer, coords, order=1, mode="nearest")
                                for layer in radio_map.transpose(2, 0, 1)])
        # Heavy tails tolerate map error and multipath nulls.
        logw -= 2*np.log1p(((measured-pred)/cfg["rf_scale_db"])**2/3).sum(axis=1)
        logw -= 12*np.any((xy < 0) | (xy > extent), axis=1)
        logw -= logw.max()
        weights = np.exp(logw)
        weights /= weights.sum()
        estimated.append(weights @ xy)
        resample_offset = rng.random()
        if 1/(weights @ weights) < 0.6*n:
            ids = np.searchsorted(weights.cumsum(), (resample_offset+np.arange(n))/n).clip(max=n-1)
            xy, bias = xy[ids], bias[ids]
            logw.fill(0)
    return np.asarray(estimated)

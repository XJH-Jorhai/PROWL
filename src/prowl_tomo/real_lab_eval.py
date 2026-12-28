"""WO-04b2. Passive measurements only. All distances are planar and in metres."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu

from .baselines_external import covariance, ellipse_weights, solve_rti

BUDGETS = (5, 7, 10, 15, 20)
POLICIES = ("Active-Legacy", "Random", "Random-MatchedQuota", "Active-Density")
SEED, DRAWS = 404, 32


@dataclass(frozen=True)
class Band:
    center_hz: int
    half_width_hz: int

    def accepts(self, hz):
        return np.abs(hz - self.center_hz) <= self.half_width_hz


def dominant(hz):
    """Unsupervised CFO-only mode. Quantize to 1 kHz for stability across starts."""
    x = np.sort(np.asarray(hz, float))
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("need nonempty finite CFO vector")
    centers, counts = np.unique(np.rint(x / 1000), return_counts=True)
    mode = centers[counts.argmax()] * 1000
    near = x[np.abs(x - mode) <= 4000]
    median = np.median(near)
    robust_sd = 1.4826 * np.median(abs(near - median))
    return Band(int(round(median / 1000)) * 1000,
                max(2, int(np.ceil(3 * robust_sd / 1000))) * 1000)


def reduce_frames(frames, band=None):
    """Rows are CFO (Hz), gain-corrected power (dB). No fill for absent modes."""
    kept = frames if band is None else frames[band.accepts(frames[:, 0])]
    return float(np.median(kept[:, 1])) if len(kept) else None


def describe(frames, band):
    good = band.accepts(frames[:, 0])
    return dict(n=len(frames), retained=int(good.sum()), fraction=float(good.mean()),
                center_hz=band.center_hz, bandwidth_hz=2 * band.half_width_hz,
                cfo_percentiles_hz=np.percentile(frames[:, 0], [10, 50, 90]),
                selected_median_hz=float(np.median(frames[good, 0])) if good.any() else None,
                raw_db=reduce_frames(frames), selected_db=reduce_frames(frames, band))


def design(xy, ap):
    # Heights were not logged. Clamp horizontal range to one tile at co-location.
    d = np.maximum(0.55, np.linalg.norm(xy - ap, axis=1))
    return np.column_stack([np.ones(len(xy)), -10 * np.log10(d)])


def shadow(tiles, xy, power, ap):
    good = np.array([p is not None for p in power])
    t, y = tiles[good], np.asarray(power, object)[good].astype(float)
    east = t[:, 0] >= 20
    front = (t[:, 1] == 7) & np.isin(t[:, 0], [16, 17])
    back = (t[:, 1] == 7) & np.isin(t[:, 0], [20, 21, 22])
    x = design(xy[good], ap)
    beta = np.linalg.lstsq(x[~east], y[~east], rcond=None)[0]
    free = [np.mean((y - 2*x[:, 1])[~east]), 2.]
    result = dict(n_west=int(sum(~east)), n_east=int(sum(east)), tiles=t,
                  row7_n=[int(front.sum()), int(back.sum())],
                  row7_drop_db=y[front].mean() - y[back].mean())
    for name, b in (("fitted", beta), ("free_space", free)):
        loss = x @ b - y
        test = mannwhitneyu(loss[east], loss[~east], alternative="two-sided", method="asymptotic")
        result[name] = dict(p0=b[0], exponent=b[1], residual_db=loss,
                            east_mean_db=loss[east].mean(), east_median_db=np.median(loss[east]),
                            west_mean_db=loss[~east].mean(),
                            row7_excess_db=loss[back].mean() - loss[front].mean(),
                            u_east=test.statistic, p_two_sided=test.pvalue)
    return result


def active_paths(dist, starts, observe, density=False, limit=20):
    """Batched greedy paths. No test coordinates, regions or unrevealed power."""
    batch, n = len(starts), len(dist)
    idx = np.arange(batch)
    paths = np.empty((batch, limit), int)
    paths[:, :2] = starts
    nearest = np.full((batch, n), np.inf)
    mean = np.zeros_like(nearest)
    mass, m2 = mean.copy(), mean.copy()
    inv = np.maximum(dist, 1e-6)**-2
    for j in range(limit - 1):
        sel = paths[:, j]
        np.minimum(nearest, dist[sel], out=nearest)
        if not density:
            w = inv[sel]
            mass += w
            power = observe(idx, sel)[:, None]
            delta = power - mean
            mean += delta * (w / mass)
            m2 += w * delta * (power - mean)
        if j == 0:
            continue
        if density:
            # Equal mass per candidate. Dense neighbourhoods contribute more
            # terms to the marginal reduction in total nearest-point distance.
            score = np.maximum(nearest[:, None, :] - dist[None, :, :], 0).sum(2)
        else:
            score = nearest * (1 + np.sqrt(np.maximum(m2 / mass, 0)) / 6)
            # Resolve numerical near-ties using the original full IDW formula.
            ties = (score.max(1)[:, None] - score < 1e-10).sum(1) > 1
            for i in np.flatnonzero(ties):
                used = np.sort(paths[i, :j+1])
                weights = inv[:, used]
                weights /= weights.sum(1, keepdims=True)
                vals = observe(i, used)
                mu = weights @ vals
                sd = np.sqrt((weights * (vals - mu[:, None])**2).sum(1))
                score[i] = nearest[i] * (1 + sd / 6)
        paths[:, j+1] = score.argmax(1)
    return paths


def quota_mask(is_east, quota, budget):
    """Oracle comparator ONLY. Keep the first q east and b-q west of each shuffle."""
    ranks = is_east.cumsum(-1)
    return np.where(is_east, ranks <= quota[..., None],
                    np.arange(1, is_east.shape[-1]+1) - ranks <= budget - quota[..., None])


def paired_fold(dist, weights, y, target, east, rng):
    """y is one map per starting pair. target is only used to score predictions."""
    pool = np.arange(len(dist))
    starts = np.array(list(combinations(pool, 2)))
    paths = [active_paths(dist, starts, lambda i, j: y[i, j], density)
             for density in [False, True]]
    out = np.zeros((4, len(BUDGETS), 2))
    quotas = []
    for k, path in zip([0, 3], paths):
        w = weights[path]
        pred = (w * np.take_along_axis(y, path, 1)).cumsum(1) / w.cumsum(1)
        counts = east[path].cumsum(1)
        for j, b in enumerate(BUDGETS):
            out[k, j] = [abs(pred[:, b-1] - target).mean(), counts[:, b-1].mean()]
            if k == 0:
                quotas.append(counts[:, b-1])
    tail = np.broadcast_to(pool, (len(starts), len(pool)))
    tail = tail[(tail != starts[:, :1]) & (tail != starts[:, 1:])].reshape(len(starts), -1)
    order = np.stack([np.column_stack([starts, rng.permuted(tail, axis=1)]) for _ in range(DRAWS)])
    w = weights[order]
    wy = w * y[np.arange(len(starts))[None, :, None], order]
    tags = east[order]
    for j, b in enumerate(BUDGETS):
        est = wy[:, :, :b].sum(2) / w[:, :, :b].sum(2)
        out[1, j] = [abs(est - target).mean(), tags[:, :, :b].sum(2).mean()]
        match = quota_mask(tags, quotas[j], b)
        if not match[:, :, :2].all() or not np.all(match.sum(2) == b):
            raise AssertionError("infeasible paired quota")
        est = (wy * match).sum(2) / (w * match).sum(2)
        out[2, j] = [abs(est - target).mean(), (tags & match).sum(2).mean()]
    return out


def replay(tiles, xy, frames, clean):
    """Enumerate every LOO/start pair. Clean mode fits CFO from the two starts only."""
    n = len(xy)
    rng = np.random.default_rng(SEED)
    maps, bands = {}, {}
    for i, j in combinations(range(n), 2):
        band = dominant(np.r_[frames[i][:, 0], frames[j][:, 0]]) if clean else None
        bands[i, j] = band
        if band not in maps:
            values = [reduce_frames(f, band) for f in frames]
            if None in values:
                raise ValueError("missing Ch 1 mode, cannot claim full paired coverage")
            maps[band] = np.array(values)
    east = tiles[:, 0] >= 20
    folds = []
    for h in range(n):
        pool = np.delete(np.arange(n), h)
        y = np.stack([maps[bands[pair]] for pair in combinations(pool, 2)])
        dist = np.linalg.norm(xy[pool, None] - xy[None, pool], axis=-1)
        weights = 1 / np.sum((xy[pool] - xy[h])**2, axis=1)
        folds.append(paired_fold(dist, weights, y[:, pool], y[:, h], east[pool], rng))
    arr = np.stack(folds)
    result = dict(tiles=tiles, n=n, combinations=n*(n-1)*(n-2)//2,
                  pair_bands=[dict(**vars(b), pairs=list(bands.values()).count(b)) for b in maps if b],
                  budgets={})
    for j, b in enumerate(BUDGETS):
        rows = {}
        for k, name in enumerate(POLICIES):
            err, counts = arr[:, k, j].T
            rows[name] = dict(all=err.mean(), east=err[east].mean(), west=err[~east].mean(),
                              mean_east_count=counts.mean(), by_tile_db=err)
        result["budgets"][str(b)] = rows
    a, r, q, den = result["budgets"]["10"].values()
    diff = r["by_tile_db"] - a["by_tile_db"]
    result["diagnostics_10"] = dict(
        east_quota_penalty_db=q["east"]-r["east"],
        east_legacy_minus_quota_db=a["east"]-q["east"],
        density_improves_both=bool(den["east"] < a["east"] and den["all"] < a["all"]),
        legacy_net_sum_db=diff.sum(), pair_6_6_7_contribution_db=diff[
            (tiles[:, 0] == 6) & np.isin(tiles[:, 1], [6, 7])].sum())
    return result

SHAPE = (12, 25)
STEP = .55
TV, L1, HUBER, SMOOTH = .40, .32, 4., .02
WIDTH, DELTA, ALPHA = .08, 1.30, 1.


def ray_lengths(a, b, shape=SHAPE, step=STEP):
    """Exact cell intersection lengths, with corner crossings counted once."""
    v = b - a
    cuts = [0., 1.]
    for k, n in enumerate(shape[::-1]):
        if v[k]:
            t = (np.arange(1, n)*step - a[k]) / v[k]
            cuts.extend(t[(0 < t) & (t < 1)])
    t = np.unique(np.round(cuts, 13))
    xy = a + (t[1:] + t[:-1])[:, None] * .5 * v
    col, row = (xy / step).astype(int).T
    lens = np.zeros(shape)
    np.add.at(lens, (row, col), np.diff(t) * np.linalg.norm(v))
    return lens.ravel()


def pixel_objective(params, x, lengths, power):
    """Huber link residuals, smooth anisotropic TV and L1 on nonnegative pixels."""
    k = x.shape[1]
    field = params[k:].reshape(SHAPE)
    residual = x @ params[:k] - lengths @ params[k:] - power
    slope = residual.clip(-HUBER, HUBER)
    value = np.mean(slope * (residual - slope/2)) + L1 * field.mean()
    grad = np.r_[x.T @ slope, -lengths.T @ slope] / len(power)
    image_grad = grad[k:].reshape(SHAPE)
    image_grad += L1 / field.size
    for axis in [0, 1]:
        diff = np.diff(field, axis=axis)
        norm = np.sqrt(diff**2 + SMOOTH**2)
        value += TV * (norm - SMOOTH).mean()
        g = TV * diff / norm / diff.size
        image_grad.swapaxes(axis, 0)[:-1] -= g.swapaxes(axis, 0)
        image_grad.swapaxes(axis, 0)[1:] += g.swapaxes(axis, 0)
    return value, grad


def fit_maps(x, lengths, ellipse, power, visited, cov):
    """Fit link intercepts and exponents separately, but share the planar medium."""
    beta = np.linalg.lstsq(x, power, rcond=None)[0]
    bounds = [(None, None)] * len(beta) + [(0., 0. if v else None) for v in visited]
    opt = minimize(pixel_objective, np.r_[beta, np.zeros(len(visited))],
                   args=(x, lengths, power), method="L-BFGS-B", jac=True, bounds=bounds,
                   options=dict(maxiter=2000, ftol=1e-10, gtol=1e-6))
    if not opt.success:
        raise RuntimeError(opt.message)
    # Classic covariance RTI with unknown log-distance reference profiled out.
    # Use native ellipse coefficients for prediction, convert only for density scores.
    proj = np.eye(len(x)) - x @ np.linalg.pinv(x)
    w = ellipse.copy()
    w[:, visited] = 0
    native = solve_rti(proj @ w, -proj @ power, cov, ALPHA, visited)
    loss = w @ native
    ref = np.linalg.lstsq(x, power + loss, rcond=None)[0]
    line = lengths @ native
    scale = (line @ loss) / max(line @ line, 1e-12)
    return dict(distance=beta, pixel=opt.x[:len(beta)], rti=ref,
                Pixel_TV=opt.x[len(beta):], Classic_RTI=native*scale,
                native=native, rti_scale=scale, iterations=opt.nit)


def links(xy, aps):
    grid = (np.indices(SHAPE)[::-1].reshape(2, -1).T + .5) * STEP
    x, lengths, ellipse = [], [], []
    for i, ap in enumerate(aps):
        block = np.zeros((len(xy), 2*len(aps)))
        block[:, 2*i:2*i+2] = design(xy, ap)
        x.append(block)
        lengths.extend(ray_lengths(ap, p) for p in xy)
        ellipse.extend(ellipse_weights(xy, ap[None], grid, WIDTH).toarray())
    return np.vstack(x), np.stack(lengths), np.stack(ellipse), covariance(grid, DELTA)


def clean_links(frames, train, fixed_band=None):
    """Fit only on training CFOs. Silent/absent modes remain missing."""
    bands, groups = [], []
    for channel in frames:
        band = fixed_band or dominant(np.concatenate([f[:, 0] for f, keep in zip(channel, train) if keep]))
        bands.append(vars(band))
        groups.extend(reduce_frames(f, band) for f in channel)
    return bands, groups


def fit_fold(xy, frames, matrices, held=None, fixed_band=None):
    x, lengths, ellipse, cov = matrices
    n = len(xy)
    train = np.ones(n, bool)
    if held is not None:
        train[held] = False
    bands, values = clean_links(frames, train, fixed_band)
    valid = np.array([v is not None for v in values])
    use = valid & np.tile(train, len(frames))
    cells = (xy[train] / STEP).astype(int)
    visited = np.zeros(SHAPE, bool)
    visited[cells[:, 1], cells[:, 0]] = True
    power = np.array(values, object)[use].astype(float)
    fit = fit_maps(x[use], lengths[use], ellipse[use], power, visited.ravel(), cov)
    fit.update(visited=visited.ravel(), covered=(lengths[use] > 0).any(0),
               bands=bands, n_links=int(use.sum()))
    predictions = []
    for i in np.flatnonzero(valid & ~use):
        group = i // n
        block = slice(group*n, (group+1)*n)
        mask = use[block]
        weights = 1 / np.sum((xy[mask]-xy[held])**2, axis=1)
        predictions.append(dict(index=int(held), channel=[1, 11][group], truth=values[i],
                                IDW=np.average(np.array(values[block], object)[mask].astype(float),
                                               weights=weights),
                                Distance=x[i] @ fit["distance"],
                                Pixel_TV=x[i] @ fit["pixel"] - lengths[i] @ fit["Pixel_TV"],
                                Classic_RTI=x[i] @ fit["rti"] - ellipse[i] @ fit["native"]))
    return fit, predictions


def score_map(field, mask, positive, negative):
    pos, neg = field[mask & positive], field[mask & negative]
    diff = pos[:, None] - neg
    allowed = mask & (positive | negative)
    cols = np.arange(len(field)) % SHAPE[1] + 1
    peak = int(cols[np.where(allowed, field, -np.inf).argmax()])
    return dict(auc=np.mean((diff > 0) + .5*(diff == 0)), n_positive=len(pos), n_negative=len(neg),
                cabinet_mean_db_m=pos.mean(), other_mean_db_m=neg.mean(),
                contrast_db_m=pos.mean()-neg.mean(), peak_column=peak,
                peak_signed_offset_from_center=peak-18.5,
                peak_offset_columns=min(abs(peak-18), abs(peak-19)))


def tomography(tiles, xy, aps, frames, central, other, fixed_band=None):
    matrices = links(xy, aps)
    full, _ = fit_fold(xy, frames, matrices, fixed_band=fixed_band)
    predictions, folds = [], []
    for h in range(len(xy)):
        fit, pred = fit_fold(xy, frames, matrices, h, fixed_band)
        folds.append(dict(held=tiles[h], bands=fit["bands"], train_links=fit["n_links"]))
        predictions.extend(pred)
    # Truth enters scoring only after all models and predictions are frozen.
    covered, visited = full["covered"], full["visited"]
    neg = ~(central | other)
    scores = {}
    for name in ["Pixel_TV", "Classic_RTI"]:
        field = full[name]
        scores[name] = dict(covered=score_map(field, covered, central, neg),
                            unvisited=score_map(field, covered & ~visited, central, neg),
                            measured_max_abs=float(abs(field[visited]).max()))
    errors = {}
    for channel in [1, 11][:len(frames)] + ["tile_mean"]:
        errors[str(channel)] = {}
        for name in ["Distance", "IDW", "Classic_RTI", "Pixel_TV"]:
            rows = []
            for i in range(len(xy)):
                vals = [abs(p[name]-p["truth"]) for p in predictions
                        if p["index"] == i and channel in ("tile_mean", p["channel"])]
                if vals:
                    rows.append((i, np.mean(vals)))
            east = np.array([tiles[i, 0] >= 20 for i, _ in rows])
            err = np.array([v for _, v in rows])
            errors[str(channel)][name] = dict(n=len(rows), n_east=int(sum(east)),
                                              all=err.mean(), east=err[east].mean(), west=err[~east].mean())
    return dict(full=full, scores=scores, covered_n=int(sum(covered)), coverage=covered.mean(),
                central_covered=int(sum(covered & central)), horizontal_covered=int(sum(covered & other)),
                predictions=predictions, folds=folds, loo_mae_db=errors)


CH1_BAND = Band(9000, 2000)
BOUNDS = np.array([13.75, 6.60])
DZ = .70  # WO-03 warmup convention, not a measurement of either AP.


def ch1_tomography(tiles, xy, ap, frames, central, other):
    """The historical frequency gate is fixed before holding out any tile."""
    if any(reduce_frames(f, CH1_BAND) is None for f in frames):
        raise ValueError("incomplete Ch 1 support")
    return tomography(tiles, xy, [ap], [frames], central, other, fixed_band=CH1_BAND)


def profile_power(candidates, xy, y, exponent, method):
    """Profile the unknown relative intercept separately for every candidate.

    RadioField.warmup data term without the simulator's absolute dBm prior.
    Its weighted asymmetric Huber derivative is monotone in the intercept.
    """
    d2 = ((candidates[:, None] - xy)**2).sum(axis=-1) + DZ**2
    adjusted = y + 5 * exponent * np.log10(d2)
    if method == "L2":
        p = adjusted.mean(1)
        return ((adjusted - p[:, None])**2).mean(1), p
    if method != "PROWL":
        raise ValueError("unknown objective")
    strength = .15 + .85 / (1 + np.exp((np.quantile(y, .70) - y)/3))
    low, high = adjusted.min(1), adjusted.max(1)
    for _ in range(34):
        p = (low + high)/2
        r = p[:, None] - adjusted
        slope = (strength * np.where(r > 0, .15, 1.) * r.clip(-HUBER, HUBER)).sum(1)
        low = np.where(slope < 0, p, low)
        high = np.where(slope > 0, p, high)
        low = np.where(slope == 0, p, low)
        high = np.where(slope == 0, p, high)
    r = p[:, None] - adjusted
    clipped = r.clip(-HUBER, HUBER)
    cost = clipped * (r - .5*clipped) * np.where(r > 0, .15, 1.)
    return (cost*strength).sum(1)/strength.sum(), p


def blind_ap(xy, power, exponent, method):
    """Only observations and room extent. No geometry labels or reference AP."""
    good = np.array([v is not None for v in power])
    pts = np.asarray(xy)[good]
    y = np.asarray(power, object)[good].astype(float)
    if len(pts) < 3 or not np.isfinite(y).all():
        raise ValueError("insufficient observations")
    grid = np.stack(np.meshgrid(*[np.linspace(0, b, round(b/.05)+1) for b in BOUNDS]), -1)
    candidates = grid.reshape(-1, 2)
    def evaluate(q):
        return profile_power(q, pts, y, exponent, method)
    costs = np.concatenate([evaluate(q)[0] for q in np.array_split(candidates, 10)])
    loc = candidates[costs.argmin()]
    # Refine the best global grid point at 5 mm then 0.5 mm spacing.
    offsets = np.stack(np.meshgrid(np.arange(-10, 11), np.arange(-10, 11)), -1).reshape(-1, 2)
    for step in (.005, .0005):
        points = np.clip(loc + step*offsets, 0, BOUNDS)
        loc = points[evaluate(points)[0].argmin()]
    cost, intercept = evaluate(loc[None])
    tile = np.minimum(np.floor(loc/STEP + 1e-10).astype(int)+1, SHAPE[::-1])
    return dict(xy_m=loc, tile=tile, n_tiles=len(y), objective=cost[0],
                intercept_db=intercept[0], boundary=bool(np.any((loc == 0) | (loc == BOUNDS))))

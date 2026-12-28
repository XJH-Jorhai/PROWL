"""Online drift posterior with a conservative update and prefix-only step groups."""

import numpy as np
from scipy.special import softmax

from .revisit_guard import evidence


def grouped_stats(odometry, observations=None, prediction=None, *, step=0.25):
    x, b, lp, z, t, motion, quiet, rf, stable, regular = evidence(
        odometry, observations, prediction, step=step
    )
    u = np.diff(x, axis=0)
    length = np.hypot(u[:, 0, None] - b[:, 0], u[:, 1, None] - b[:, 1])
    groups = regular.astype(int)
    for idx in np.flatnonzero(~regular):
        n = idx + 1
        order = length[:n, z].argsort()
        values = length[order]
        cuts = np.flatnonzero(np.diff(values[:, z]) > 3 * 0.012) + 1
        if not len(cuts):
            continue
        start = np.r_[0, cuts]
        size = np.diff(np.r_[start, n])
        if size[size > 1].sum() * 2 < n:
            continue
        sums = np.add.reduceat(values, start, axis=0)
        ss = np.maximum(
            0, (values**2).sum(axis=0) - (sums**2 / size[:, None]).sum(axis=0)
        )
        if ss.min() <= 0.03**2 * n:
            groups[idx] = len(size)
            motion[idx] = -ss / (2 * 0.012**2)
    return x, b, lp, z, t, motion, quiet, rf, stable, groups


def posterior(stats, weight=0.12, threshold=0.75):
    x, b, lp, z, t, motion, quiet, rf, stable, groups = stats
    stop = quiet.copy()
    scores = lp + motion
    if weight:
        if rf is None:
            raise ValueError("Missing observations")
        scores += weight * rf
        stop &= stable
    prob = softmax(scores, axis=1)
    mass = 1.0 - prob[:, z]
    active = mass > threshold
    y = x.copy()
    y[1:] -= t * (prob @ b) * active[:, None]
    for k in np.flatnonzero(stop):
        y[k + 1] = y[k] if stop[k - 1] else y[k - 3]
    return y, {
        "nonzero": mass,
        "steps_used": active & ~stop,
        "stop": stop,
        "groups": groups,
    }


def localize(odometry, observations, prediction, *, step=0.25):
    """No motion labels, nominal speed, true APs, path length, or future samples."""
    return posterior(grouped_stats(odometry, observations, prediction, step=step))[0]

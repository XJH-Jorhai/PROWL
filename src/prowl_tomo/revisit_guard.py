"""Causal drift hypotheses. Input poses are odometry, never reference positions."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import softmax


def hypotheses():
    b = (
        np.stack(np.meshgrid(np.arange(-10, 11), np.arange(-10, 11)), axis=-1).reshape(
            -1, 2
        )
        * 0.005
    )
    logp = -0.5 * ((b / 0.025) ** 2).sum(1)
    z = np.flatnonzero((b == 0).all(1)).item()
    logp[z] = np.log(np.exp(logp[np.arange(len(b)) != z]).sum())
    return b, logp, z


def evidence(odometry, observed=None, prediction=None, *, step=0.25):
    """Batch computation of causal prefix statistics. No final-length normalization."""
    x = np.asarray(odometry, float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite planar odometry")
    b, lp, z = hypotheses()
    t = np.arange(1, len(x))[:, None]
    u = np.diff(x, axis=0)
    length = np.hypot(u[:, 0, None] - b[:, 0], u[:, 1, None] - b[:, 1])
    varsum = np.maximum((length**2).cumsum(0) - length.cumsum(0) ** 2 / t, 0.0)
    informative = np.min(varsum, axis=1, keepdims=True) <= t * 0.03**2
    motion = np.where(informative, -varsum / (2 * 0.012**2), 0.0)
    # Stop decisions never rewrite preceding outputs.
    quiet = np.zeros(len(u), bool)
    if len(u) >= 4:
        quiet[3:] = (
            np.lib.stride_tricks.sliding_window_view(length[:, z], 4).max(axis=1)
            < 0.075
        )
    cost = None
    stable = None
    if observed is not None:
        obs = np.asarray(observed, float)
        grid = np.asarray(prediction, float)
        if (
            grid.ndim != 3
            or obs.shape != (len(x), grid.shape[-1])
            or not np.isfinite(obs).all()
            or not np.isfinite(grid).all()
        ):
            raise ValueError("Expected aligned finite channel maps and observations")
        stable = np.zeros(len(u), bool)
        if len(u) >= 4:
            window = np.lib.stride_tricks.sliding_window_view(obs, 5, axis=0)
            stable[3:] = window.var(axis=2).mean(axis=1) <= 2**2
        coords = ((x[1:, None, :] - t[:, :, None] * b[None, :, :]) / step - 0.5)[
            :, :, ::-1
        ].transpose(2, 0, 1)
        ll = np.zeros_like(length)
        for i, layer in enumerate(grid.transpose(2, 0, 1)):
            pred = map_coordinates(layer, coords, order=1, mode="nearest")
            ll -= 2 * np.log1p((obs[1:, i, None] - pred) ** 2 / 48.0)
        cost = np.clip(ll - ll[:, z, None], -2, 2).cumsum(0)
    return x, b, lp, z, t, motion, quiet, cost, stable, informative[:, 0]


def estimate(stats, weight=0.0, gated=False, *, equal_steps=True):
    x, b, lp, z, t, motion, quiet, rf, stable, informative = stats
    scores = lp + motion if equal_steps else np.broadcast_to(lp, motion.shape)
    enabled = np.zeros(len(t), bool)
    stop = quiet.copy()
    if weight:
        if rf is None:
            raise ValueError("No power observations supplied")
        enabled[:] = True
        if gated:
            enabled = softmax(scores, axis=1)[:, z] < 0.5
        scores = scores + enabled[:, None] * weight * rf
        stop &= stable
    prob = softmax(scores, axis=1)
    y = x.copy()
    y[1:] -= t * (prob @ b)
    for k in np.flatnonzero(stop):
        y[k + 1] = y[k]
    return y, {
        "stop": stop,
        "rf_enabled": enabled,
        "nonzero": 1.0 - prob[:, z],
        "regular": informative,
    }


def track(odometry, observed, prediction, weight, gated, *, step=0.25):
    return estimate(evidence(odometry, observed, prediction, step=step), weight, gated)[
        0
    ]

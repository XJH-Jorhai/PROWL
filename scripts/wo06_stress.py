"""WO-06 sensitivity analyses. Same PF as localization.correct with skipped factors."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import map_coordinates
from wo06_evidence import HOME, PLAN, ROOT, cli, evidence, save, verified
from wo06_trials import CFG, error, rng

from prowl_tomo.localization import wall_loss

SURVEY = HOME / "wo06_trials/attempt1"


def scheduled(odom, observations, radio_map, cfg, rng, *, sigma=None):
    n = cfg["particles"]
    step = cfg["step_m"]
    extent = np.array(radio_map.shape[:2][::-1]) * step
    xy = np.broadcast_to(odom[0], (n, 2)).copy()
    bias = rng.normal(0, cfg["particle_bias_sd_m_per_edge"], (n, 2))
    logw = np.zeros(n)
    estimated = [odom[0]]
    for motion, measured in zip(np.diff(odom, axis=0), observations[1:]):
        previous = xy
        xy = previous + motion - bias + rng.normal(0, 0.015, (n, 2))
        if sigma is not None:
            logw -= cfg["wall_weight"] * wall_loss(previous, xy, sigma, step)
        bias += rng.normal(0, 0.001, (n, 2))
        coords = xy[:, ::-1].T / step - 0.5
        pred = np.column_stack(
            [
                map_coordinates(layer, coords, order=1, mode="nearest")
                for layer in radio_map.transpose(2, 0, 1)
            ]
        )
        # Heavy tails tolerate map error and multipath nulls.
        residual = np.where(np.isfinite(measured), measured - pred, 0.0)
        logw -= 2 * np.log1p((residual / cfg["rf_scale_db"]) ** 2 / 3).sum(axis=1)
        logw -= 12 * np.any((xy < 0) | (xy > extent), axis=1)
        logw -= logw.max()
        weights = np.exp(logw)
        weights /= weights.sum()
        estimated.append(weights @ xy)
        resample_offset = rng.random()
        if 1 / (weights @ weights) < 0.6 * n:
            ids = np.searchsorted(
                weights.cumsum(), (resample_offset + np.arange(n)) / n
            ).clip(max=n - 1)
            xy, bias = xy[ids], bias[ids]
            logw.fill(0)
    return np.asarray(estimated)


def trial(job):
    dest, label = job
    folder = SURVEY / label
    with np.load(folder / "test.npz") as f:
        test = dict(f)
    n = test["obs"].shape[1] // 2
    seed = int(test["seed"])
    tracks = {}
    out = {}

    def evaluate(name, radio, sigma, readings, odom=None):
        tr = scheduled(
            test["odom"] if odom is None else odom,
            readings,
            radio,
            CFG,
            rng(seed, 6),
            sigma=sigma,
        )
        tracks[name] = tr
        out[name] = dict(**error(tr, test), used=int(np.isfinite(readings[1:]).sum()))
        return tr

    def read(key):
        with np.load(folder / f"{key}.npz") as f:
            return (
                f["prediction"],
                f["sigma"].reshape(-1, *f["prediction"].shape[:2]).mean(0),
                f["wall"],
            )

    mono = test["obs"][:, :n]
    blank = mono * np.nan
    keep = rng(seed, 808).random(mono.shape) > 0.3
    for key in ("act", "cov", "random"):
        pred, sigma, arch = read(key)
        np.testing.assert_allclose(
            evaluate(key, pred, sigma, mono), arch, rtol=0, atol=1e-10
        )
        evaluate(key + "_drop30", pred, sigma, np.where(keep, mono, np.nan))
        sub = mono.copy()
        sub[1::2] = np.nan
        evaluate(key + "_half", pred, sigma, sub)
        evaluate(key + "_wall_only", pred, sigma, blank)
        delta = (test["odom"] - test["truth"])[-1]
        for d in (1.0, 4.0):
            motion = test["odom"] + np.linspace(0, d / 2 - 1, 97)[:, None] * delta
            suffix = f"_drift{int(d)}"
            evaluate(key + suffix, pred, sigma, mono, motion)
            if key == "act":
                evaluate("off" + suffix, pred, None, blank, motion)
    for key in ("equal1", "equal2", "act_dual"):
        pred, sigma, arch = read(key)
        sample = test["obs"][:, : pred.shape[-1]].copy()
        np.testing.assert_allclose(
            evaluate(key, pred, sigma, sample), arch, rtol=0, atol=1e-10
        )
        if key == "equal1":
            continue
        sub = sample.copy()
        sub[1::2] = np.nan
        evaluate(key + "_paired", pred, sigma, sub)
        sub = sample.copy()
        sub[1::2, n:] = np.nan
        sub[2::2, :n] = np.nan
        evaluate(key + "_alt", pred, sigma, sub)
        lag = sample.copy()
        lag[1:, n:] = sample[:-1, n:]
        evaluate(key + "_lag", pred, sigma, lag)
    assert (
        out["equal1"]["used"]
        == out["equal2_paired"]["used"]
        == out["equal2_alt"]["used"]
        == 96 * n
    )
    np.savez(dest / f"{label}.npz", **tracks)
    print(label, flush=True)
    return label, out


def main():
    verified(SURVEY)
    labels = [f"{k}{s}" for k, v in PLAN["seeds"].items() for s in v]
    files = [ROOT / "scripts/wo06_trials.py", SURVEY / "receipt.json"]
    files += [
        SURVEY / l / f"{k}.npz"
        for l in labels
        for k in ("test", "act", "cov", "random", "equal1", "equal2", "act_dual")
    ]
    with (
        evidence("stress", cli().parse_args().attempt, files) as dest,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        results = dict(pool.map(trial, [(dest, l) for l in labels]))
        save(dest / "metrics.json", results)


if __name__ == "__main__":
    main()

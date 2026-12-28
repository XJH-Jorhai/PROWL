"""Offline checks use synthetic arrays and never open an SDR."""
import numpy as np
from scipy.spatial.distance import cdist

from prowl_tomo import real_lab_eval as lab


def test_dominant_permutation_and_missing():
    hz = np.r_[np.linspace(8100, 9900, 35), np.linspace(-4400, -3400, 8)]
    b = lab.dominant(hz)
    assert b == lab.dominant(np.random.default_rng(51).permutation(hz))
    # 3 x scaled MAD = 2.12 kHz, rounded up to the next kHz.
    assert b.center_hz == 9000 and b.half_width_hz == 3000
    assert b.accepts(hz).sum() == 35
    assert lab.reduce_frames(np.array([[0., 1.]]), b) is None


def test_no_peek_and_density_is_coordinate_only():
    xy = np.random.default_rng(13).normal(size=(24, 2))
    known = {0, 3}
    calls = []

    def observe(i, j):
        calls.append(int(j[0]))
        if len(calls) <= 2:
            assert j[0] in known
        return j.astype(float)

    starts = np.array([[0, 3]])
    path = lab.active_paths(cdist(xy, xy), starts, observe)[0]
    assert len(set(path)) == 20
    np.testing.assert_array_equal(calls, path[:-1])
    density = lab.active_paths(cdist(xy, xy), starts, None, True)[0]
    assert len(set(density)) == 20
    nearest = cdist(xy, xy[starts[0]]).min(1)
    assert density[2] == np.minimum(nearest, cdist(xy, xy)).sum(1).argmin()


def test_quota_and_regional_isolation():
    rng = np.random.default_rng(16)
    xy = rng.normal(size=(21, 2))
    east = np.arange(21) >= 11
    data = rng.normal(size=(210, 21))
    results = [lab.paired_fold(cdist(xy, xy), np.ones(21), data, 0., labels,
                               np.random.default_rng(51))
               for labels in [east, np.roll(east, 5)]]
    for r in results:
        np.testing.assert_allclose(r[0, :, 1], r[2, :, 1])
    np.testing.assert_allclose(results[0][[0, 1, 3], :, 0], results[1][[0, 1, 3], :, 0])
    assert np.any(results[0][2, :, 0] != results[1][2, :, 0])


def test_exact_lengths_and_corner_touches():
    a, b = np.array([.5, .5]), np.array([3.5, 3.5])
    ray = lab.ray_lengths(a, b, (4, 4), 1.).reshape(4, 4)
    np.testing.assert_allclose(ray, np.diag([.5, 1., 1., .5])*np.sqrt(2))
    assert not lab.ray_lengths(a, a).any()
    p = np.array([5.2, 2.8])
    w = lab.ray_lengths(a, p)
    np.testing.assert_allclose(w.sum(), np.linalg.norm(a-p))
    np.testing.assert_allclose(w, lab.ray_lengths(p, a))


def test_pixel_gradient():
    rng = np.random.default_rng(19)
    params = rng.uniform(.1, 1, 304)
    x = rng.normal(size=(20, 4))
    lengths = rng.random((20, 300)) / 30
    power = rng.normal(size=20)*5
    def fun(p):
        return lab.pixel_objective(p, x, lengths, power)
    _, grad = fun(params)
    for direction in rng.normal(size=(10, 304)):
        step = 1e-6 * direction
        central = (fun(params+step)[0]-fun(params-step)[0])/2e-6
        np.testing.assert_allclose(central, grad @ direction, atol=1e-6)


def test_held_site_excludes_both_channels_and_air_constraint():
    xy = (np.array([[2, 4], [3, 8], [2, 6], [9, 8], [7, 4], [10, 6]])-.5)*lab.STEP
    aps = (np.array([[6, 5], [13, 7]])-.5)*lab.STEP
    samples = [[np.array([[9000., -30.-i], [9100., -31.-i]]) for i in range(len(xy))]
               for _ in aps]
    matrices = lab.links(xy, aps)
    a, pred = lab.fit_fold(xy, samples, matrices, 0)
    for ch in samples:
        ch[0] += [300., 40.]
    b, other = lab.fit_fold(xy, samples, matrices, 0)
    assert a["visited"].sum() == 5 and a["n_links"] == 10
    assert a["bands"] == b["bands"]
    for k in ("Pixel_TV", "Classic_RTI"):
        assert not a[k][a["visited"]].any()
        np.testing.assert_array_equal(a[k], b[k])
    for p, q in zip(pred, other, strict=True):
        assert p.pop("truth") != q.pop("truth")
        assert p == q


def test_scores_ignore_blind_pixels_and_tie_rank():
    val = np.array([100., 2., 1., 1.])
    mask = np.array([False, True, True, True])
    positive = np.array([False, True, True, False])
    result = lab.score_map(val, mask, positive, ~positive)
    assert result["auc"] == .75 and result["peak_column"] == 2


def test_single_tomography_fixed_gate_and_loo():
    tiles = np.array([[6, 6], [10, 7], [14, 2], [17, 7], [20, 7], [22, 8], [21, 4]])
    xy = (tiles - .5)*lab.STEP
    ap = (np.array([6, 5])-.5)*lab.STEP
    frames = [np.array([[7000, -30.-i], [11000, -32.-i], [11001, -80.]]) for i in range(len(xy))]
    row, col = (np.indices(lab.SHAPE)+1).reshape(2, -1)
    truth = (col >= 18) & (col <= 19) & (row >= 3) & (row <= 10)
    result = lab.ch1_tomography(tiles, xy, ap, frames, truth, row == 1)
    assert result["full"]["n_links"] == len(tiles)
    assert len(result["predictions"]) == len(tiles)
    for i, (fold, obs) in enumerate(zip(result["folds"], result["predictions"])):
        assert fold["bands"] == [dict(center_hz=9000, half_width_hz=2000)]
        assert obs["truth"] == -31.-i and fold["train_links"] == len(tiles)-1
    assert all(v["measured_max_abs"] == 0 for v in result["scores"].values())
    assert "11" not in result["loo_mae_db"]


def test_global_blind_recovers_synthetic_ap_without_reference():
    xy = np.random.default_rng(73).uniform([0., 0.], lab.BOUNDS, (19, 2))
    for ap, n in [(np.array([12.81, 1.28]), 1.5), (np.array([0., 6.6]), 2.)]:
        y = -44. - 5*n*np.log10(np.sum((xy-ap)**2, axis=1)+lab.DZ**2)
        for method in ("PROWL", "L2"):
            result = lab.blind_ap(xy, y, n, method)
            np.testing.assert_allclose(result["xy_m"], ap, atol=.002)
            assert abs(result["intercept_db"] + 44) < .003
            assert (result["tile"] >= 1).all() and (result["tile"] <= [25, 12]).all()


def test_profile_power_shadow_direction_and_offset():
    xy = np.array([[0., 1.], [1., 0.], [0., -1.], [-1., 0.]])
    y = np.array([-30., -30., -30., -55.])
    candidates = np.zeros((1, 2))
    _, l2 = lab.profile_power(candidates, xy, y, 2, "L2")
    loss, upper = lab.profile_power(candidates, xy, y, 2, "PROWL")
    shifted, power = lab.profile_power(candidates, xy, y+22., 2, "PROWL")
    assert upper[0] > l2[0]
    np.testing.assert_allclose(shifted, loss)
    np.testing.assert_allclose(power-upper, 22.)



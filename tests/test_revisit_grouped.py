import numpy as np

from prowl_tomo.revisit_grouped import grouped_stats, localize, posterior


def test_variable_and_causality():
    rng = np.random.default_rng(77)
    u = np.array([[0.2, 0], [0, 0.45], [-0.2, 0], [0, -0.45]] * 9) + [0.011, -0.018]
    x = np.vstack([[1.0, 1.0], 1 + u.cumsum(0)])
    power = rng.normal(0, 1, (len(x), 3))
    pred = rng.normal(0, 3, (20, 22, 3))
    ref = localize(x, power, pred)
    stats = grouped_stats(x, power, pred)
    assert posterior(stats)[1]["groups"][-1] == 2
    for n in (2, 4, 12, 25):
        np.testing.assert_allclose(
            ref[:n], localize(x[:n], power[:n], pred), rtol=0, atol=1e-10
        )
    np.testing.assert_allclose(
        posterior(stats, 0)[0], posterior(grouped_stats(x), 0)[0]
    )


def test_early_stop_and_slow_motion_limit():
    # A slowly moving input and a flat channel can mimic a stop.
    x = np.arange(16).reshape(8, 2) * 0.01
    p = np.zeros((8, 2))
    y = localize(x, p, np.zeros((6, 6, 2)))
    assert np.all(y[4:] == x[0]) and np.array_equal(y[:4], x[:4])
    p[::2] = 12
    assert np.array_equal(localize(x, p, np.zeros((6, 6, 2))), x)

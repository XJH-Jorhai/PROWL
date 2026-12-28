import numpy as np
import pytest

from prowl_tomo.revisit_guard import estimate, evidence, hypotheses, track


def test_no_future_reads():
    rng = np.random.default_rng(230)
    x = np.cumsum(rng.normal(0, 0.17, (28, 2)), axis=0) + 2
    y = rng.normal(0, 1, (28, 3))
    field = rng.normal(0, 2, (14, 15, 3))
    for gated in (True, False):
        full = track(x, y, field, 0.3, gated)
        for n in (2, 5, 9, 22):
            np.testing.assert_allclose(
                track(x[:n], y[:n], field, 0.3, gated), full[:n], atol=1e-11
            )
    with pytest.raises(ValueError):
        track(x, y[:-1], field, 0.3, False)


def test_controls_and_stops():
    b, lp, z = hypotheses()
    assert len(b) == 441 and not b[z].any()
    assert np.isclose(np.exp(lp[z]) / np.exp(lp).sum(), 0.5)
    x = np.arange(14).reshape(7, 2) * 0.01
    field = np.zeros((10, 10, 2))
    y = np.ones((7, 2))
    full = evidence(x, y, field)
    for step_model in (True, False):
        ref = estimate(evidence(x), equal_steps=step_model)[0]
        a, info = estimate(full, 0.3, equal_steps=step_model)
        np.testing.assert_allclose(ref, a)
        assert info["stop"].tolist() == [False] * 3 + [True] * 3
        assert np.all(a[4:] == a[3])
    y[1::2] *= 10
    assert not estimate(evidence(x, y, field), 0.3)[1]["stop"].any()

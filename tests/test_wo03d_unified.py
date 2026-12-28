import inspect
import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from prowl_tomo.rf_field import RadioField, ray_loss
from prowl_tomo.localization import correct, wall_loss
from prowl_tomo.online import online_blind_active
from prowl_tomo.planner import FlightGraph

CFG = json.loads((ROOT/"configs/experiments_wo03d.yaml").read_text())


def test_dual_gradient():
    ap = torch.tensor([[[.41, .52]]], dtype=torch.double, requires_grad=True)
    sigma = torch.rand((1, 2, 5, 6), dtype=torch.double, requires_grad=True)
    xy = torch.tensor([[1.24, .82]], dtype=torch.double)
    assert torch.autograd.gradcheck(lambda s, a: ray_loss(s, xy, a, .25, 8), (sigma, ap))


def test_band_projection():
    aps = np.array([[.5, .5], [1., 1.]])
    m = RadioField((8, 8), aps, CFG, 3, "cpu", bands=2)
    assert m.power.shape == (3, 4) and m.ap.shape == (3, 2, 2)
    with torch.no_grad():
        m.density[:, 2] = 2
        m.density[:, 5] = 6
    m.fit([[.625, .625]], [[-40]*4], None, 0, visited_cells=[(2, 2)])
    assert not m.sigma()[:, 2, 2].any()
    np.testing.assert_allclose(m.sigma()[1], 3*m.sigma()[0], rtol=1e-6)
    with pytest.raises(ValueError):
        RadioField((8, 8), aps, CFG, 3, "cpu", bands=3)


def test_crossing_landing_and_empty():
    sigma = np.zeros((10, 10))
    sigma[:, 4] = 10
    a = np.array([[.375, .375]])
    b = np.array([[1.875, .375]])
    assert wall_loss(a, b, sigma, .25) > 0
    assert wall_loss(b, b, sigma, .25) == 0
    assert wall_loss(a, (a+b)/2, sigma, .25) > 0
    assert list(inspect.signature(correct).parameters)==["odom","observations","radio_map","cfg","rng","sigma"]


@pytest.mark.parametrize("bands", [1, 2])
def test_causal_flight_without_scene(bands):
    torch.set_num_threads(1)
    cfg = dict(CFG, edge_budget=24, coverage_edges=12, checkpoints_edges=[12, 24],
               field_steps=2, checkpoint_steps=2, warmup_steps=2, nbv_candidates=20)
    calls, sensed = [], []

    def receive(q):
        assert q == sensed[-1]
        calls.append(q)
        return np.full(2*bands, -40.), np.zeros(2*bands)

    def sense(q):
        sensed.append(q)
        return [(6, 6)]

    run = online_blind_active((14, 14), (3, 3), receive, sense, bands, cfg, 17, "cpu")
    assert calls == run["path"][::2] and sensed == run["path"]
    assert (6, 6) not in sensed
    assert FlightGraph(np.ones((14, 14), bool), .25).collisions(sensed)==0
    assert np.max(abs(run["initial_p0"]-np.repeat(CFG["p0_prior_dbm"][:bands], 2))) <= 6
    assert all(np.isfinite(f["prediction"]).all() for f in run["frames"])


def test_real_sensor_boundary_with_forbidden_truth():
    sys.path.insert(0, str(ROOT/"scripts"))
    from run_wo03d_unified import sensors

    class Guard(dict):
        def __getitem__(self, key):
            if key not in {"free_space_mask", "rssi_dbm", "cfr_freq_std_db"}:
                raise AssertionError(key)
            return super().__getitem__(key)

    data = Guard(free_space_mask=np.ones((16, 16), bool), rssi_dbm=np.full((2, 16, 16), -42.),
                 cfr_freq_std_db=np.ones((2, 16, 16)))
    cfg = dict(CFG, edge_budget=24, coverage_edges=12, checkpoints_edges=[12, 24],
               checkpoint_steps=2, warmup_steps=2, nbv_candidates=12)
    run = online_blind_active((16, 16), (4, 4), *sensors([data, data], 17), 2, cfg, 17, "cpu")
    assert len(run["samples"])==13


def test_empty_learned_map_matches_unpenalized_filter():
    odom = np.array([[.5, .5], [.75, .5], [1., .5]])
    args = (odom, np.zeros((3, 2)), np.zeros((10, 10, 2)), dict(CFG, particles=128))
    base = correct(*args, np.random.default_rng(42))
    constrained = correct(*args, np.random.default_rng(42), sigma=np.zeros((10, 10)))
    np.testing.assert_array_equal(base, constrained)

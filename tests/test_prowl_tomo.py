import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import torch

from prowl_tomo.planner import FlightGraph, Planner, tomo_gain
from prowl_tomo.rf_field import RadioField, cfr_weight, ray_loss
from prowl_tomo.metrics import map_scores
from prowl_tomo.localization import novel_outbound, revisit_map

CFG = json.loads((Path(__file__).resolve().parents[1]/"configs/experiments_wo03.yaml").read_text())


def test_joint_gradient_and_integral():
    rng = np.random.default_rng(8)
    sigma = torch.tensor(rng.uniform(size=(1, 7, 8)), dtype=torch.double, requires_grad=True)
    ap = torch.tensor([[[0.413, 0.324]]], dtype=torch.double, requires_grad=True)
    xy = torch.tensor([[1.332, 1.289], [0.814, 0.612]], dtype=torch.double)
    fn = lambda s, a: ray_loss(s, xy, a, 0.25, 23)
    assert torch.autograd.gradcheck(fn, (sigma, ap))
    assert all(x.abs().sum() > 0 for x in torch.autograd.grad(fn(sigma, ap).sum(), (sigma, ap)))
    torch.testing.assert_close(fn(torch.ones_like(sigma)*3, ap)[0, :, 0], 3*(xy-ap[0,0]).norm(dim=-1))


def test_cfr_weight():
    # A consistently selective link retains its weight. A rare spike on another is tempered.
    spread = torch.full((20,2), 5.0)
    spread[:,1] = 1
    spread[-1,1] = 8
    w = cfr_weight(spread, CFG)
    assert torch.all(w[:,0]==1) and torch.all(w[:-1,1]==1)
    assert CFG["cfr_min_weight"] < w[-1,1] < 1


def test_flown_prefix_only():
    aps = np.array([[0.375, 0.625]])
    model = RadioField((8,12), aps, CFG, 7, "cpu")
    with torch.no_grad():
        model.density.fill_(1)
    positions = np.array([[0.875,0.875]])
    flown = [(3,3),(3,4)]
    model.fit(positions, [[-45.]], None, 3, visited_cells=flown)
    assert model.visited.sum()==2 and torch.all(model.field()[:,3,3:5]==0)
    assert torch.all(model.field()[:,3,5]>0)
    model.fit(positions, [[-45.]], None, 2, visited_cells=flown+[(3,5)])
    assert model.visited.sum()==3 and torch.all(model.field()[:,3,3:6]==0)


def test_zero_field_warmup_then_joint():
    xy = np.array([[.4,.4],[.4,2],[1.1,.6],[1.1,2.4],[2.3,2.8],[2.2,.7],[2.7,1.4]])
    true = np.array([[1.25,1.5]])
    initial = true + [.5,.4]
    cfg = dict(CFG, warmup_steps=180)
    model = RadioField((14,14), initial, cfg, 7, "cpu", unknown=True)
    rss = cfg["p0_prior_dbm"]-10*np.log10(np.square(xy[:,None]-true).sum(-1)+cfg["dz_m"]**2)
    rss[-1] -= 12
    warm = model.warmup(xy,rss)
    assert model.field().count_nonzero()==0
    assert np.linalg.norm(warm-true)<np.linalg.norm(initial-true)
    model.fit(xy,rss,None,8,visited_cells=np.floor(xy[:,::-1]/cfg["step_m"]).astype(int))
    assert model.field().count_nonzero()>0 and model.field()[:,model.visited].count_nonzero()==0


def test_ray_angle_novelty():
    aps = np.array([[1.125,1.125]])
    points = np.array([[2.625,1.125],[1.125,2.625]])
    gain = tomo_gain(points,aps,points[:1],np.zeros((12,12)),.25,CFG)
    assert gain[1]>gain[0]


@pytest.mark.parametrize("policy", ["random_walk","lawnmower","rssi_greedy","active_tomo_rssi","active_tomo_cfr"])
def test_motion(policy):
    free = np.ones((12, 11), bool)
    free[:10, 5] = False
    g = FlightGraph(free, 0.25)
    parent, dist = g.tree((0, 4))
    route = [(0,4)] + g.path(parent, (0,6))
    assert len(dist) == free.sum() and dist[0,6] == 22 and g.collisions(route) == 0
    class Model:
        ap = torch.tensor([[[0.25, 1.2]]])
        cfg = CFG
        def field(self):
            return torch.zeros((3,12,11))
    planner = Planner(policy, g, np.random.default_rng(7))
    path = [(0,4)]
    for _ in range(80):
        xy = g.xy(path[::2])
        path.append(planner.step(path, xy, xy[:, :1], Model(), 5))
    assert g.collisions(path) == 0


def test_map_metrics():
    mask = np.zeros((8, 8), bool)
    mask[2:6, 3] = True
    out = map_scores(np.ones(3), np.ones(3), mask*8, mask, mask.astype(int),
                     {"occupancy_threshold_db_per_m": 4})
    assert out == dict(radio_rmse_db=0, wall_auc=1, obstacle_f1=1, wall_iou_025=1, free_iou=1,
                       unvisited_wall_auc=1, no_rf_geom_auc=0.5)


def test_unvisited_material_domains_and_ties():
    mat = np.zeros((4,5), int)
    mat[1,1:3] = [1,2]
    visited = np.zeros_like(mat, bool)
    visited[2,1:3] = True
    field = (~visited).astype(float)
    field[1,1] = 2
    result = map_scores(np.zeros(1),np.zeros(1),field,mat>0,mat,CFG,visited)
    assert result["no_rf_geom_auc"] == .75
    assert result["wood_auc"] == .75 and result["unvisited_wood_auc"] == .5
    assert result["unvisited_concrete_auc"] == 1 and result["unvisited_wall_auc"] == .75


def test_isotropic_pixel_and_power_initialization():
    weak = dict(CFG,p0_prior_sd_db=15.)
    f = RadioField((6,9),np.array([[.5,.5],[1.5,1.0]]),weak,1,"cpu",True,
                   isotropic=True,initial_p0=[-29.,-21.])
    with torch.no_grad():
        f.density[:,0,3,4] = 1
    assert f.field().count_nonzero()==CFG["ensemble"]
    assert f.power.detach().tolist()==[[-29.,-21.]]*CFG["ensemble"]
    f.fit([[.625,.625]],[[-33.,-39.]],None,3,visited_cells=[(2,2)])
    assert torch.isfinite(f.field()).all() and f.field()[:,2,2].count_nonzero()==0


def test_novel_route_and_pure_map():
    g = FlightGraph(np.ones((28,32),bool),.25)
    track = [(13,i) for i in range(3,29)]
    route = novel_outbound(g,track,track[::2],CFG,np.random.default_rng(9))
    closed = route+route[-2::-1]
    assert len(closed)==97 and not g.collisions(closed)
    assert np.mean([q not in track for q in closed])>=.7
    class Field:
        def predict(self,xy):
            return np.ones((3,len(xy),2))*-40
    pure = revisit_map(Field(),(5,6),None,None,CFG,use_residual=False)
    np.testing.assert_equal(pure,np.full((5,6,2),-40))

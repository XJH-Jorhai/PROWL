import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"scripts"),str(ROOT/"simulation")]
from prowl_tomo.wideband import extract,SPACING_HZ
from generate_scaling_bank import CFG,raster,specifications
from run_wo03i_physical_scaling import paired_inputs,conditions


def channel(n,paths):
    f = np.arange(-n//2,n//2)*SPACING_HZ
    return sum(a*np.exp(-2j*np.pi*f*ns*1e-9) for a,ns in paths)


@pytest.mark.parametrize("n",[64,512,1024])
def test_power_calibration_and_phase(n):
    h = channel(n,[(1e-4,2.34)])
    first,total,spread = extract(np.stack([h,h*1j]))
    np.testing.assert_allclose(first,-65,atol=.01)
    np.testing.assert_allclose(total,-65,atol=1e-7)
    assert np.isfinite(spread).all() and (spread>=0).all()


def test_leading_not_strongest():
    paths = [(1e-4,12),(2e-4,35)]
    wide,total,_ = extract(channel(1024,paths))
    narrow = extract(channel(64,paths))[0]
    assert abs(wide+65)<.04 and total-wide>6 and abs(narrow+65)>5
    assert list(inspect.signature(extract).parameters)==["cfr"]


def test_deep_shadow_can_hide_first_path():
    first,_,_ = extract(channel(1024,[(1e-6,10),(1e-4,60)]))
    assert abs(first+65)<.05
    for invalid in (np.zeros(64,complex),np.full(64,np.nan+1j),np.ones(72,complex)):
        with pytest.raises(ValueError):
            extract(invalid)


def test_nested_aps_and_conditions():
    config = specifications()
    for name,s in config["scenes"].items():
        n = len(s["ap_xy_m"])
        new = dict(s,ap_xy_m=s["ap_xy_m"]+CFG["extra_xy_m"][name])
        grid = raster(new,config["physics"],config["material_ids"])
        xy = grid["ap_xyz_m"][:,:2]
        np.testing.assert_array_equal(xy[:n],s["ap_xy_m"])
        assert len(np.unique(xy,axis=0))==6 and np.linalg.matrix_rank(xy-xy[0])==2
        assert grid["free_space_mask"][tuple((xy[:,::-1]/.25).astype(int).T)].all()
        assert [c for c,_ in conditions(n).values()]==[2,n,6,n,n,n,n,6]


def test_noise_reuses_original_stream():
    cfg = json.loads((ROOT/"configs/experiments_wo03e.yaml").read_text())
    path = [[1,i%20] for i in range(481)]
    for n in (3,4):
        run = dict(path=path,samples=path[::2],initial_p0=list(range(2*n)))
        _,initial,noise = paired_inputs(run,17,cfg,n)
        np.testing.assert_array_equal(initial[:,:n].ravel(),run["initial_p0"])
        for b,stream in enumerate((2,102)):
            rng = np.random.default_rng([17,stream])
            old = [rng.normal(0,cfg["noise_sd_db"],n) for _ in run["samples"]]
            np.testing.assert_array_equal(noise[b,:,:n],old)


def test_single_band_inr_propagation_and_zero_projection():
    import torch
    from run_wo03i_physical_scaling import SingleLinks,fit_single
    mask = torch.zeros((10,12),dtype=torch.bool)
    mask[1,:8] = True
    xy = (mask.nonzero().flip(1).float()+.5)*.25
    ap = torch.tensor([[.375,1.625],[2.125,1.375]])
    p = torch.tensor([-31.,-32.])
    links = SingleLinks(xy,ap,torch.full((8,2),-49.),mask,p,.25,32,.7,2.,15.)
    field = torch.ones((1,*mask.shape))
    d = (xy[:,None]-ap).norm(dim=2)
    expected = p-10*(d.square()+.7**2).log10()-d
    torch.testing.assert_close(links.predict(field,p),expected)
    result,power,info = fit_single(links,dict(width=112,frequencies=32,steps=4,check_every=2,
                                              patience=2,lr=.004,l1=.13),17)
    assert result.shape==field.shape and not result[:,mask].any() and result.min()>=0
    assert 0<info["masked_links"]<16 and torch.isfinite(power).all()


def test_cfr_delayed_stronger_echo_with_noise():
    rng = np.random.default_rng(321)
    f = channel(1024,[(1e-4,11.74),(3e-4j,32.43),(-1e-4,61.5)])
    noise = rng.normal(size=(2,8,1024))*1e-5
    first,_,_ = extract(f+noise[0]+1j*noise[1])
    np.testing.assert_allclose(first,-65,atol=.2)

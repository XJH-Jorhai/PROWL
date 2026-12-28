"""WO-05b protocol checks using synthetic inputs, without access to a radio."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_wo05b_blind_closure as w


def test_blind_interface_rejects_metadata(monkeypatch):
    seen = []
    monkeypatch.setattr(w.sim,"flight",lambda signals,start,seed,key:seen.append(key))
    d = dict(free_space_mask=None,rssi_dbm=None,cfr_freq_std_db=None)
    w.explore([d,d],(1,1),17)
    assert seen==w.sim.KEYS[2:]
    for name in ("ap_xyz_m","material_id_grid","internal_obstacle_mask"):
        with pytest.raises(ValueError):
            w.explore([dict(d,**{name:None})],(1,1),17)


def test_novelty_counts_return_visits_and_joint_support():
    runs = [dict(path=[(1,1),(1,2)],samples=[(1,1)]),dict(path=[(2,2)],samples=[(2,2)])]
    cells = [(1,1),(1,2),(1,3),(1,2),(1,1)]
    assert w.novelty(cells,runs)==dict(non_sample_fraction=.6,unflown_fraction=.2)
    assert w.novelty(cells,runs[1:])["unflown_fraction"]==1


def test_divergence_and_endpoint_are_distinct():
    truth = np.zeros((2,2))
    tied = w.score(truth,np.array([[2.,0],[2.,0]]),2.)
    assert not tied["diverged_gt_2m"] and not tied["improved_vs_odom"]
    bad = w.score(truth,np.array([[3.,0],[0.,0]]),2.)
    assert bad["diverged_gt_2m"] and bad["endpoint_error_m"]==0 and bad["max_error_m"]==3
    assert bad["reduction_pct"]<0


def test_all_blind_loo_searches_and_map_fits_exclude_held(monkeypatch):
    xy = (np.array([(i%7,i//7) for i in range(35)])+.5)*w.ev.STEP
    y = np.arange(35,dtype=float)
    calls = []
    def spy(points,power,n,method):
        keep = np.arange(35)!=len(calls)%35
        np.testing.assert_array_equal(points,xy[keep])
        np.testing.assert_array_equal(power,y[keep])
        calls.append((method,n))
        return dict(xy_m=np.array([1.0,power.mean()]))
    def maps(x,l,e,power,visited,cov):
        h = (len(calls)-1)%35
        np.testing.assert_array_equal(power,np.delete(y,h))
        assert len(x)==len(l)==len(e)==visited.sum()==34
        assert not visited.reshape(w.ev.SHAPE)[h//7,h%7]
        z = np.zeros(visited.size)
        return dict(distance=np.zeros(2),rti=np.zeros(2),pixel=np.zeros(2),
                    Pixel_TV=z,Classic_RTI=z,native=z,iterations=1)
    def design(points,aps):
        z = np.zeros((len(points),np.prod(w.ev.SHAPE)))
        assert aps[0][1]==np.delete(y,(len(calls)-1)%35).mean()
        return np.ones((len(points),2)),z,z,None
    monkeypatch.setattr(w.ev,"blind_ap",spy)
    monkeypatch.setattr(w.ev,"links",design)
    monkeypatch.setattr(w,"fit_maps",maps)
    for spec in list(w.INPUTS.values())[1:]:
        for h in range(35):
            poisoned = y.copy()
            poisoned[h] = np.nan
            fold = w.refit(xy,poisoned,h,spec)
            assert h not in fold["train_indices"] and np.isfinite(list(fold["prediction_db"].values())).all()
    assert calls==[spec for spec in list(w.INPUTS.values())[1:] for _ in range(35)]


def test_reference_is_forbidden_in_blind_mode():
    with pytest.raises(ValueError):
        w.locate(None,None,("PROWL",2.),np.ones(2))


def test_common_mask_and_both_paired_aucs():
    def full(cells,field):
        return dict(covered=np.array(cells,bool),visited=np.array([1,0,0,0,0],bool),
                    **{m:np.array(field,float) for m in w.IMAGES})
    row = dict(full=full([1,1,1,1,0],[0,1,2,0,0]),folds=[
        dict(truth_db=0,prediction_db=dict.fromkeys(w.PREDICTORS,1.)) for _ in range(2)])
    ref = full([1,1,1,0,1],[0,3,1,0,3])
    w.real_scores(row,ref,np.array([[1,1],[21,1]]),np.array([0,1,0,0,0],bool),np.zeros(5,bool))
    assert row["common_n"]==2 and row["common_positive"]==1
    for s in row["scores"].values():
        assert s["common"]["auc"]==0 and s["given_common"]["auc"]==1

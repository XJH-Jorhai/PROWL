from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"scripts")]
from prowl_tomo.baselines_external import (Survey,accumulate,classify,clusters,covariance,
    ellipse_weights,fit_r07,fit_rti,predict_r07,predict_rti,segments,solve_rti)
from run_wo03g_external_baselines import common_free_iou


def test_ellipse_and_closed_form_with_duplicate_links():
    grid = np.array([[0,0],[1,0],[2,0],[1,1]],float)
    w = ellipse_weights(np.array([[2.,0],[2.,0],[0.,0]]),grid[:1],grid,.1)
    np.testing.assert_allclose(w.toarray()[0],[2**-.5]*3+[0])
    assert not w.toarray()[2].any()
    c = covariance(grid,.6)
    np.testing.assert_allclose(c[0,1],np.exp(-1/.6))
    y = np.array([[4.,7.],[5.,8.],[10.,1.]])
    visited = np.array([True,False,False,False])
    for a in [.001,1,100]:
        expected = np.linalg.solve((w.T@w).toarray()+a*np.linalg.inv(c),w.T@y).clip(min=0)
        expected[visited] = 0
        actual = solve_rti(w,y,c,a,visited)
        np.testing.assert_allclose(actual,expected,atol=1e-9)
        assert np.isfinite(actual).all()
    with pytest.raises(ValueError):
        solve_rti(w,y,c,0,visited)


def test_r07_free_blocked_and_projected():
    visited = np.array([[True,False,False,False,True]])
    ray = np.arange(5)
    for k in [0,1,2]:
        score,decided,hits = accumulate(visited.shape,visited,[(ray,k,{})])
        assert not score[visited].any() and decided.all()
        assert (hits[~visited]==1).all()
        assert ((score[~visited]<.5) if k==0 else (score[~visited]>.5)).all()
    score,decided,_ = accumulate(visited.shape,visited,[(ray,0,{}),(ray,1,{})])
    assert (score[~visited]==.5).all() and not decided[~visited].any()


def test_r07_intersections_and_multiple_modes():
    ray = np.arange(13)
    pieces = list(segments(ray,{4:0,8:1},1))
    assert [v for _,v in pieces]==[0,1,0]
    visited = np.zeros((1,13),bool)
    visited[0,[0,4,8,12]] = True
    s,_,_ = accumulate(visited.shape,visited,[(ray,1,{4:0,8:1})],"segmented")
    assert s[0,6]>.5 and s[0,2]<.5 and s[0,10]<.5
    s,_,_ = accumulate(visited.shape,visited,[(ray,2,{})],"segmented")
    assert s[0,3]>s[0,6] and s[0,9]>s[0,6]


def test_r07_k_ordering_and_decided_iou():
    np.testing.assert_allclose(clusters([0,1,10,11,20,21]),[.5,10.5,20.5])
    p = np.array([False,True,True,False])
    t = np.array([False,True,False,True])
    assert common_free_iou(p,t,np.array([1,1,0,0],bool))==1
    assert common_free_iou(p,t,np.ones(4,bool))==pytest.approx(1/3)


def test_only_sampled_links_needed_and_mono_independent():
    from dataclasses import replace
    ap = np.array([[.125,.125]])
    rx = np.column_stack([np.full(12,1.875),.125+.25*np.arange(12)])
    visited = np.zeros((12,8),bool)
    visited[:,7] = True
    s = Survey(rx,ap,np.zeros((12,1,2)),visited,.25,.7,2)
    s = replace(s,rssi=-25-s.path_loss(rx)-np.repeat([0,10,20],4)[:,None,None]+np.zeros((1,1,2)))
    cfg = dict(window=1,update_every=12,classes=3,log_odds_step=1,gaussian_width_fraction=1/6)
    k,_ = classify(s,cfg)
    np.testing.assert_array_equal(k.ravel(),np.repeat([0,1,2],4))
    f = fit_r07(s,cfg)
    assert np.isfinite(predict_r07(s,f,rx)).all()
    params = dict(lambda_m=[.03],delta_m=[.5],alpha=[.1,1],reference_quantile=.85,folds=3)
    mono,dual = fit_rti(s,params,17)
    s.rssi[:,:,1] += np.arange(12)[:,None]*10
    changed,_ = fit_rti(s,params,17)
    np.testing.assert_allclose(mono["score"],changed["score"])
    for result in [mono,dual]:
        assert not result["score"][visited].any()
        assert np.isfinite(predict_rti(s,result,rx)).all()


def test_r07_strongest_router_and_all_router_control():
    rx = np.array([[.375,.125],[.625,.125],[.875,.125]])
    ap = np.array([[.125,.125],[1.625,.125]])
    y = np.array([[-25,-60],[-30,-55],[-35,-50]],float)[...,None]
    occupied = np.zeros((3,8),bool)
    occupied[0,1:4] = True
    s = Survey(rx,ap,y,occupied,.25,.7,2)
    cfg = dict(window=1,update_every=3,classes=3,log_odds_step=1,gaussian_width_fraction=1/6,raw_rssi=True)
    focus = fit_r07(s,cfg)
    all_ap = fit_r07(s,cfg,focus=False)
    assert focus["diagnostics"]["mapped_counts"].sum()==3
    assert all_ap["diagnostics"]["mapped_counts"].sum()==6
    assert not focus["decided"][0,5] and all_ap["diagnostics"]["hits"][0,5]>0
    assert not focus["score"][occupied].any()

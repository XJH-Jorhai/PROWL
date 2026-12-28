"""Scoring is separate from model fitting and planning."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata


def rmse(delta):
    return float(np.sqrt(np.mean(np.square(delta))))


def position_rmse(estimated, truth):
    return float(np.sqrt(np.mean(np.sum((np.asarray(estimated)-truth)**2, axis=-1))))


def binary_auc(truth, score):
    n = int(truth.sum())
    if not 0 < n < truth.size:
        raise ValueError("AUC needs at least one positive and one negative cell")
    ranks = rankdata(score.ravel()).reshape(truth.shape)
    return float((ranks[truth].sum()-n*(n+1)/2)/(n*(truth.size-n)))


def map_scores(prediction, reference, sigma, internal, material, cfg, visited=None):
    # Omit the one-cell outer shell on all sides; keep pillars and wall contacts inside.
    domain = np.s_[1:-1, 1:-1]
    truth, score = internal[domain], sigma[domain]
    n = int(truth.sum())
    auc = binary_auc(truth, score)
    pred = score >= cfg["occupancy_threshold_db_per_m"]
    tp = (truth & pred).sum()
    # Symmetric tolerant IoU: count unmatched predictions and missed truth;
    # average both directional match counts so identical masks score one.
    matched_pred = int((pred & (distance_transform_edt(~truth) <= 1)).sum())
    matched_truth = int((truth & (distance_transform_edt(~pred) <= 1)).sum()) if pred.any() else 0
    matched = (matched_pred+matched_truth)/2
    union = matched + pred.sum()-matched_pred + n-matched_truth
    scores = dict(radio_rmse_db=rmse(prediction-reference), wall_auc=float(auc),
                  obstacle_f1=float(2*tp/(n+pred.sum())), wall_iou_025=float(matched/union),
                  free_iou=float((~pred & ~truth).sum()/(~pred | ~truth).sum()))
    unseen = np.ones_like(truth) if visited is None else ~visited[domain]
    scores.update(unvisited_wall_auc=binary_auc(truth[unseen], score[unseen]),
                  no_rf_geom_auc=binary_auc(truth, unseen.astype(int)))
    if np.any(truth & (material[domain] == 2)):
        for name, mid in (("concrete",1),("wood",2)):
            positive = truth & (material[domain] == mid)
            for prefix, valid in (("", ~truth | positive), ("unvisited_", unseen & (~truth | positive))):
                scores[f"{prefix}{name}_auc"] = binary_auc(positive[valid], score[valid])
        heavy = score[truth & (material[domain] == 1)].mean()
        light = score[truth & (material[domain] == 2)].mean()
        scores.update(concrete_db_per_m=float(heavy), wood_db_per_m=float(light),
                      concrete_wood_ratio=float(heavy/max(light, 1e-12)))
    return scores

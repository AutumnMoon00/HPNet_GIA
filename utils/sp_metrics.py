"""Hungarian matching and per-instance diagnostics in original point order."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from dataloader.SuperpointABCDataset import majority


def expand(node_ids, point2sp):
    return np.asarray(node_ids)[point2sp]


def score(sample, sp_instance, sp_type):
    membership = sample["point2sp"]
    predicted = expand(sp_instance, membership)
    gt = sample["orig_instance_gt"]
    known = gt >= 0
    gt_ids, g = np.unique(gt[known], return_inverse=True)
    pred_ids, p = np.unique(predicted[known], return_inverse=True)
    ng, nc = len(gt_ids), len(pred_ids)
    intersections = np.bincount(g * nc + p, minlength=ng * nc).reshape(ng, nc)
    union = intersections.sum(1)[:, None] + intersections.sum(0) - intersections
    iou = intersections / np.maximum(union, 1)
    rows, cols = linear_sum_assignment(-iou)
    matched = np.zeros(ng)
    matched[rows] = iou[rows, cols]
    overlap = intersections > 0
    types = sample["orig_type_gt"]
    typed = known & (types >= 0) & (types < 10)
    instances = []
    for label, value in zip(gt_ids, matched):
        ix = gt == label
        kind, _ = majority(types[ix])
        support = len(np.unique(membership[ix]))
        group = "1" if support == 1 else "2" if support == 2 else "3-5" if support <= 5 else ">5"
        instances.append(dict(gt_id=int(label), type_id=int(kind), iou=float(value),
                              intersecting_sps=support, support_bin=group, recalled=int(value >= 0.5)))
    row = dict(miou=float(matched.mean()) if ng else None, gt_instances=ng,
               predicted_clusters=int(len(np.unique(sp_instance))), scored_clusters=nc,
               unmatched_gt=ng-len(rows), surplus_clusters=nc-len(cols),
               splits=int((overlap.sum(1) > 1).sum()), merges=int((overlap.sum(0) > 1).sum()),
               type_correct=int((expand(sp_type, membership)[typed] == types[typed]).sum()),
               type_points=int(typed.sum()))
    return row, instances

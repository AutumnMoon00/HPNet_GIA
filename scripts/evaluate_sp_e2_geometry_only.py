"""E2-04 geometry-only clustering with parent-bandwidth semantic fallback."""

from time import perf_counter

import numpy as np

from scripts.evaluate_sp_e2 import Processed
from scripts.evaluate_sp_e2_members import member_processor, score_prediction
from scripts.sp_e2_validation import Trial
from utils.sp_clustering import cluster
from utils.sp_hybrid_features import fuse


def geometry_features(processor, trial, policy):
    """Reuse E2-02's spectral output and G scaling without running hybrid clustering."""
    graph, _, timing, (u, rank, dropped, reason, feature_s) = processor._geometry(trial.sigma, trial.k)
    start = perf_counter()
    g, constant = None, False
    if reason is None:
        _, g, reason, constant = fuse(processor.f, u, graph.active, trial.beta,
                                      policy["rms_tol"], policy["constant_f_scale"])
    diagnostics = dict(timing, fallback=reason or "", rank=rank, dropped_modes=dropped, constant_f=constant,
                       residual_s=processor.residual_s, spectral_features_s=feature_s,
                       fusion_s=perf_counter() - start)
    valid = processor.reasons == "valid"
    active = np.isin(np.arange(len(processor.f)), graph.active)
    return g, valid, active, diagnostics


def predict_geometry(f, geometry, bandwidth, parent_bandwidth, semantic_labels):
    g, valid, active, diagnostics = geometry
    start = perf_counter()
    if g is None:
        labels, source, used = semantic_labels(), "semantic_fallback", parent_bandwidth
        mixed_clusters = 0
    else:
        labels, source, used = cluster(g, bandwidth), "geometry", bandwidth
        mixed_clusters = len(np.intersect1d(labels[active], labels[~active]))
    support = "fallback" if g is None else "all_nodes" if active.all() else "partial_nodes"
    return Processed(f, labels, g, valid, active,
                     dict(diagnostics, source=source, bandwidth_used=used, support=support,
                          inactive_active_clusters=mixed_clusters, cluster_s=perf_counter() - start), None)


def evaluate_geometry_only(production, sample, points, bandwidths, policy, hybrid_trial, parent_bandwidth,
                           *, control=False, verify_hybrid=False, export=False):
    """Share one graph and descriptor across bandwidths, plus one F fallback."""
    processor, full = member_processor(production, points, sample["point2sp"], sample["sp_size"],
                                       [hybrid_trial], policy, export=export)
    semantic = Trial(parent_bandwidth)
    cached_parent = None

    def parent_prediction():
        nonlocal cached_parent
        if cached_parent is None:
            cached_parent = processor.predict(semantic)
        return cached_parent

    geo = geometry_features(processor, hybrid_trial, policy)
    records, predictions, memo = {}, {}, {}
    for bandwidth in bandwidths:
        start = perf_counter()
        pred = predict_geometry(processor.f, geo, bandwidth, parent_bandwidth, lambda: parent_prediction().labels)
        if export:
            pred.debug = processor.debug_matrices(hybrid_trial.sigma, full[hybrid_trial.sigma])
            predictions[bandwidth] = pred
        records[bandwidth] = score_prediction(pred, production, sample, start, memo=memo)
        records[bandwidth][0]["geometry_bandwidth"] = bandwidth
    parent = hybrid = None
    if control:
        start = perf_counter()
        parent = score_prediction(parent_prediction(), production, sample, start, memo=memo)
        expected = parent[0]["partition_sha256"]
        if any(r[0]["support"] == "fallback" and r[0]["partition_sha256"] != expected for r in records.values()):
            raise ValueError("Geometry fallback differs from the frozen semantic path")
        if export:
            predictions["parent"] = cached_parent
    if verify_hybrid or export:
        start = perf_counter()
        pred = processor.predict(hybrid_trial)
        if not np.array_equal(pred.geometry, geo[0]) or not np.array_equal(pred.active, geo[2]):
            raise ValueError("Geometry features or active mask differ from E2-02")
        hybrid = score_prediction(pred, production, sample, start, memo=memo)
        if export:
            predictions["hybrid"] = pred
    return records, parent, hybrid, predictions

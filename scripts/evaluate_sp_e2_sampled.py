"""E2-06 sampled mean affinity with exact E2-02 graph and scorer."""

from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from scripts.evaluate_sp_e2_members import MatrixPostprocessor, member_processor, score_prediction
from utils.sp_feature_cache import arrays_sha
from utils.sp_member_affinity import member_affinities
from utils.sp_member_sampling import sample_members
from utils.sp_primitive_geometry import decode_candidates


def sampled_processor(production, points, membership, sample, trial, policy, *, export=False):
    start = perf_counter()
    kinds, decoded, reasons = decode_candidates(production["pred_type_raw"], production["param_pred"])
    candidates = np.flatnonzero(reasons == "valid")
    if len(reasons) != len(production["embedding"]):
        raise ValueError("Prediction heads disagree on node count")
    rows = sample.positions
    chunk = dict(point_chunk=policy["point_chunk"], candidate_chunk=policy["candidate_chunk"])
    args = points[rows], membership[rows], sample.counts, kinds, decoded, candidates, [trial.sigma]
    timings = {}
    weights = member_affinities(*args, **chunk, timings=timings)
    processor = MatrixPostprocessor(production, policy, candidates, reasons, weights, perf_counter()-start, timings)
    full = member_affinities(*args, **chunk, all_sources=True) if export else {}
    return processor, full


def score_mode(production, sample, points, trial, policy, cap, seed, *, export=False, retained=None):
    """One standalone method. None denotes exact, zero denotes semantic control."""
    start = perf_counter()
    selection_s = 0.
    membership, counts = sample["point2sp"], sample["sp_size"]
    if not trial.beta:
        processor, full = ObjectPostprocessor(production, policy), {}
    elif cap is None:
        processor, full = member_processor(production, points, membership, counts, [trial], policy, export=export)
    else:
        tick = perf_counter()
        if retained is None:
            retained = sample_members(sample["object_id"], membership, counts, [cap], seed)[cap]
            selection_s = perf_counter() - tick
        processor, full = sampled_processor(production, points, membership, retained, trial, policy, export=export)
    pred = processor.predict(trial)
    record = score_prediction(pred, production, sample, start)
    row = record[0]
    row["sampling_s"] = selection_s
    if retained is not None:
        row.update(sample_sha256=retained.digest, retained_rows=len(retained.positions),
                   truncated_nodes=int((retained.counts < counts).sum()),
                   retained_valid_rows=int(retained.counts[pred.valid].sum()))
    elif trial.beta:
        row.update(retained_rows=int(counts.sum()), truncated_nodes=0,
                   retained_valid_rows=int(counts[pred.valid].sum()))
    if export and trial.beta:
        pred.debug = processor.debug_matrices(trial.sigma, full[trial.sigma])
        pred.debug["F"] = production["embedding"]
        pred.debug["original_counts"] = counts
        pred.debug["sampled_counts"] = counts if retained is None else retained.counts
        pred.debug["sampled_row_ids"] = np.arange(len(points)) if retained is None else retained.row_ids
    return record, pred, processor


def error_summary(values, prefix):
    v = np.asarray(values, dtype=np.float64)
    return {f"{prefix}_pairs": v.size, f"{prefix}_mae": float(v.mean()) if v.size else None,
            f"{prefix}_rmse": float(np.sqrt(np.mean(v**2))) if v.size else None,
            f"{prefix}_max": float(v.max()) if v.size else None,
            f"{prefix}_p95": float(np.quantile(v, .95)) if v.size else None}


def compare_geometry(exact, sampled, trial, membership, counts):
    a, p, left = exact
    b, q, right = sampled
    if not np.array_equal(p.valid, q.valid):
        raise ValueError("Sampled and exact primitive eligibility differ")
    diff = p.active ^ q.active
    common = p.active & q.active
    row = dict(object_id=a[0]["object_id"], exact_partition_sha256=a[0]["partition_sha256"],
               sampled_partition_sha256=b[0]["partition_sha256"], sample_sha256=b[0]["sample_sha256"],
               active_diff_nodes=int(diff.sum()), active_diff_points=int(counts[diff].sum()),
               common_active_nodes=int(common.sum()), rank_diff=q.diagnostics["rank"]-p.diagnostics["rank"],
               fallback_changed=p.diagnostics["fallback"] != q.diagnostics["fallback"],
               partition_ari=float(adjusted_rand_score(p.labels[membership], q.labels[membership])))
    row.update(error_summary(np.abs(left.weights[trial.sigma]-right.weights[trial.sigma]), "affinity"))
    if p.geometry is None or q.geometry is None or common.sum() < 2:
        u_error = g_error = np.empty(0)
        row["spectral_skip"] = "degenerate_geometry_or_insufficient_common_support"
    else:
        u_left = left.embeddings[trial.sigma, trial.k][0]
        u_right = right.embeddings[trial.sigma, trial.k][0]
        u_error = np.abs(pdist(u_left[common])-pdist(u_right[common]))
        g_error = np.abs(pdist(p.geometry[common])-pdist(q.geometry[common]))
        row["spectral_skip"] = ""
    row.update(error_summary(u_error, "spectral_u"))
    row.update(error_summary(g_error, "scaled_g"))
    return row


def compare_object(production, sample, points, trial, policy, caps, seed, *, export=False):
    membership, counts = sample["point2sp"], sample["sp_size"]
    selections = sample_members(sample["object_id"], membership, counts, caps, seed)
    exact = score_mode(production, sample, points, trial, policy, None, seed, export=export)
    diagnostics, hashes, predictions = {}, {}, {}
    if export:
        predictions["exact"] = exact[1]
    mapping_sha = arrays_sha(dict(point2sp=membership.astype(np.int64), counts=counts.astype(np.int64)))
    for cap in caps:
        retained = selections[cap]
        result = score_mode(production, sample, points, trial, policy, cap, seed, export=export, retained=retained)
        diagnostics[cap] = compare_geometry(exact, result, trial, membership, counts)
        hashes[cap] = dict(object_id=sample["object_id"], mapping_sha256=mapping_sha,
                           sample_sha256=retained.digest, original_counts=counts.tolist(),
                           sampled_counts=retained.counts.tolist())
        if export:
            predictions[f"S{cap}"] = result[1]
    return diagnostics, hashes, predictions

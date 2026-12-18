"""E2-03 RMS affinity, shared scoring and common-active-set diagnostics."""

from time import perf_counter

import numpy as np

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from scripts.evaluate_sp_e2_members import MatrixPostprocessor, member_processor, score_prediction
from utils.sp_geometric_consistency import centroid_affinity, induced_graph
from utils.sp_member_rms import member_mean_squared_residuals, rms_affinity
from utils.sp_primitive_geometry import decode_candidates


def rms_processor(production, points, membership, counts, trials, policy, *, export=False):
    sigmas = tuple(dict.fromkeys(t.sigma for t in trials if t.beta))
    if not sigmas:
        return ObjectPostprocessor(production, policy), None
    start = perf_counter()
    kinds, decoded, reasons = decode_candidates(production["pred_type_raw"], production["param_pred"])
    if len(kinds) != len(production["embedding"]):
        raise ValueError("Prediction heads disagree on node count")
    candidates = np.flatnonzero(reasons == "valid")
    chunk = dict(point_chunk=policy["point_chunk"], candidate_chunk=policy["candidate_chunk"])
    args = points, membership, counts, kinds, decoded, candidates
    timings = {}
    mean_q = member_mean_squared_residuals(*args, **chunk, timings=timings)
    kernel_start = perf_counter()
    weights = {sigma: rms_affinity(mean_q, sigma) for sigma in sigmas}
    timings["kernel_s"] = perf_counter() - kernel_start
    processor = MatrixPostprocessor(production, policy, candidates, reasons, weights, perf_counter() - start, timings)
    if not export:
        return processor, None
    full = member_mean_squared_residuals(*args, **chunk, all_sources=True)
    full[candidates] = mean_q
    return processor, full


def evaluate_rms(production, sample, points, trials, policy, *, scores_only=False):
    processor, _ = rms_processor(production, points, sample["point2sp"], sample["sp_size"], trials, policy)
    result, memo = {}, {}
    for trial in trials:
        start = perf_counter()
        pred = processor.predict(trial)
        result[trial.id] = score_prediction(pred, production, sample, start, scores_only=scores_only, memo=memo)
    return result


def compare_smoke_object(production, sample, points, trial, policy):
    args = production, points, sample["point2sp"], sample["sp_size"], [trial], policy
    start = perf_counter()
    rms, _ = rms_processor(*args)
    result = score_prediction(rms.predict(trial), production, sample, start)
    start = perf_counter()
    mean, _ = member_processor(*args)
    reference = score_prediction(mean.predict(trial), production, sample, start)
    if not np.array_equal(rms.candidates, mean.candidates):
        raise ValueError("Candidate eligibility differs")
    gap = mean.weights[trial.sigma] - rms.weights[trial.sigma]
    if (gap < -1e-12).any():
        raise ValueError("Mean affinity fell below RMS affinity")
    diagnostic = dict(object_id=sample["object_id"], edges=gap.size,
                      min_mean_minus_rms=float(gap.min()) if gap.size else None)
    return result, reference, diagnostic


def restrict_to_common_active(first_w, second_w, candidates, common, degree_tol):
    """Restrict the original directed matrices until both active sets agree."""
    while True:
        keep = np.isin(candidates, common)
        index = np.ix_(keep, keep)
        wa, wb = first_w[index], second_w[index]
        first = induced_graph(wa, common, degree_tol)
        second = induced_graph(wb, common, degree_tol)
        next_common = np.intersect1d(first.active, second.active)
        if np.array_equal(common, next_common):
            return common, wa, wb
        common = next_common


def common_scores(production, sample, points, trial, policy, comparator):
    args = production, points, sample["point2sp"], sample["sp_size"], [trial], policy
    start = perf_counter()
    rms, _ = rms_processor(*args)
    a = rms.predict(trial)
    primary = score_prediction(a, production, sample, start)
    start = perf_counter()
    if comparator == "mean":
        ref, _ = member_processor(*args)
        b = ref.predict(trial)
        wb = ref.weights[trial.sigma]
    elif comparator == "centroid":
        ref = ObjectPostprocessor(production, policy)
        b = ref.predict(trial)
        wb = centroid_affinity(ref.q, trial.sigma)
    else:
        raise ValueError("Unknown common-set comparator")
    reference = score_prediction(b, production, sample, start)
    if not np.array_equal(a.valid, b.valid):
        raise ValueError("Candidate eligibility differs")
    common, wa, wb = restrict_to_common_active(rms.weights[trial.sigma], wb, rms.candidates,
                                               np.flatnonzero(a.active & b.active), policy["degree_tol"])
    diagnostic = []
    for w in (wa, wb):
        processor = MatrixPostprocessor(production, policy, common, rms.reasons, {trial.sigma: w})
        start = perf_counter()
        diagnostic.append(score_prediction(processor.predict(trial), production, sample, start))
    return primary, reference, *diagnostic

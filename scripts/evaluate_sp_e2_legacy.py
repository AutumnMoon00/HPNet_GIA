"""E2-08 fourth-power affinity with the frozen E2-02 graph and scorer."""

from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from scripts.evaluate_sp_e2_members import MatrixPostprocessor, member_processor, score_prediction
from scripts.evaluate_sp_e2_rms import restrict_to_common_active
from utils.sp_member_legacy_affinity import legacy_member_affinities
from utils.sp_primitive_geometry import decode_candidates


def legacy_processor(production, points, membership, counts, trials, policy, *, export=False):
    sigmas = tuple(dict.fromkeys(t.sigma for t in trials if t.beta))
    if not sigmas:
        return ObjectPostprocessor(production, policy), {}
    start = perf_counter()
    kinds, decoded, reasons = decode_candidates(production["pred_type_raw"], production["param_pred"])
    if len(kinds) != len(production["embedding"]):
        raise ValueError("Prediction heads disagree on node count")
    candidates = np.flatnonzero(reasons == "valid")
    chunk = dict(point_chunk=policy["point_chunk"], candidate_chunk=policy["candidate_chunk"])
    args = points, membership, counts, kinds, decoded, candidates, sigmas
    timings = {}
    weights = legacy_member_affinities(*args, **chunk, timings=timings)
    processor = MatrixPostprocessor(production, policy, candidates, reasons, weights,
                                    perf_counter() - start, timings)
    full = legacy_member_affinities(*args, **chunk, all_sources=True) if export else {}
    return processor, full


def evaluate_legacy(production, sample, points, trials, policy, *, scores_only=False):
    processor, _ = legacy_processor(production, points, sample["point2sp"], sample["sp_size"], trials, policy)
    result, memo = {}, {}
    for trial in trials:
        start = perf_counter()
        pred = processor.predict(trial)
        result[trial.id] = score_prediction(pred, production, sample, start, scores_only=scores_only, memo=memo)
    return result


def error_summary(values, prefix):
    return {f"{prefix}_pairs": values.size,
            f"{prefix}_mae": float(values.mean()) if values.size else None,
            f"{prefix}_rmse": float(np.sqrt(np.mean(values**2))) if values.size else None,
            f"{prefix}_max": float(values.max()) if values.size else None,
            f"{prefix}_p95": float(np.quantile(values, .95)) if values.size else None}


def compare_object(production, sample, points, trial, policy):
    membership, counts = sample["point2sp"], sample["sp_size"]
    args = production, points, membership, counts, [trial], policy
    start = perf_counter()
    legacy, _ = legacy_processor(*args)
    a = legacy.predict(trial)
    candidate = score_prediction(a, production, sample, start)
    start = perf_counter()
    mean, _ = member_processor(*args)
    b = mean.predict(trial)
    reference = score_prediction(b, production, sample, start)
    if not np.array_equal(a.valid, b.valid) or not np.array_equal(legacy.candidates, mean.candidates):
        raise ValueError("Candidate eligibility differs between kernels")
    difference = a.active ^ b.active
    common = a.active & b.active
    wa, wb = legacy.weights[trial.sigma], mean.weights[trial.sigma]
    diagnostic = dict(object_id=sample["object_id"], differing_nodes=int(difference.sum()),
                      differing_points=int(counts[difference].sum()), common_active_nodes=int(common.sum()),
                      same_partition_hash=candidate[0]["partition_sha256"] == reference[0]["partition_sha256"],
                      partition_ari=float(adjusted_rand_score(a.labels[membership], b.labels[membership])),
                      fallback_changed=a.diagnostics["fallback"] != b.diagnostics["fallback"],
                      rank_difference=a.diagnostics["rank"] - b.diagnostics["rank"])
    diagnostic.update(error_summary(np.abs(wa - wb), "affinity"))
    for name, weights in (("legacy", wa), ("mean", wb)):
        diagnostic.update({f"{name}_zero_weights": int((weights == 0).sum()),
                           f"{name}_unit_weights": int((weights == 1).sum()),
                           f"{name}_near_zero_weights": int((weights <= 1e-12).sum()),
                           f"{name}_near_one_weights": int((weights >= 1 - 1e-12).sum())})
    u_error = g_error = np.empty(0)
    if common.sum() >= 2:
        ua = legacy.embeddings[trial.sigma, trial.k][0]
        ub = mean.embeddings[trial.sigma, trial.k][0]
        if a.diagnostics["rank"] and b.diagnostics["rank"]:
            u_error = np.abs(pdist(ua[common]) - pdist(ub[common]))
        if a.geometry is not None and b.geometry is not None:
            g_error = np.abs(pdist(a.geometry[common]) - pdist(b.geometry[common]))
    diagnostic.update(error_summary(u_error, "spectral_u"))
    diagnostic.update(error_summary(g_error, "scaled_g"))
    if not difference.any():
        return candidate, reference, candidate, reference, diagnostic

    common_ids, wa, wb = restrict_to_common_active(wa, wb, legacy.candidates, np.flatnonzero(common),
                                                   policy["degree_tol"])
    restricted = []
    for weights in (wa, wb):
        processor = MatrixPostprocessor(production, policy, common_ids, legacy.reasons, {trial.sigma: weights})
        start = perf_counter()
        restricted.append(score_prediction(processor.predict(trial), production, sample, start))
    if restricted[0][2] != restricted[1][2]:
        raise ValueError("Common-active diagnostic masks differ")
    return candidate, reference, *restricted, diagnostic

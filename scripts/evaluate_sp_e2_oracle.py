"""Validation-only GT primitive diagnostic on the frozen E2-02 geometry pipeline."""

from time import perf_counter

import numpy as np

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from scripts.evaluate_sp_e2_members import MatrixPostprocessor, member_processor, score_prediction
from scripts.sp_e2_validation import Trial
from scripts.evaluate_sp_e2_rms import restrict_to_common_active
from utils.sp_feature_cache import arrays_sha
from utils.sp_member_affinity import member_affinities
from utils.sp_primitive_geometry import SLICES, POLICY, decode_candidates, primitive_squared_residual

PATHS = ("predicted", "oracle", "matched_predicted", "matched_oracle",
         "common_active_predicted", "common_active_oracle")


def oracle_candidates(sample):
    """Use the verified E0 target arrays, retaining the existing decoder policy."""
    raw, params = sample["sp_type_gt"], sample["sp_param_gt"]
    label_valid, target_valid = sample["sp_label_valid"], sample["sp_param_valid"]
    kinds, decoded, reasons = decode_candidates(raw, params)
    m = len(kinds)
    for mask in (label_valid, target_valid):
        if mask.shape != (m,) or mask.dtype.kind != "b":
            raise ValueError("Invalid GT target mask")
    supported = np.isin(kinds, [k for k in SLICES if k != 3 or POLICY["cones_enabled"]])
    reasons[supported & ~target_valid] = "invalid_gt_target"
    reasons[~label_valid] = "no_eligible_gt_instance"
    return kinds, decoded, reasons


def restrict_processor(processor, candidates, weights, trial, policy, *, reason="excluded_by_match"):
    """Build a fresh induced graph on the ordered allowed source and target IDs."""
    reasons = processor.reasons.copy()
    reasons[(reasons == "valid") & ~np.isin(np.arange(len(reasons)), candidates)] = reason
    return MatrixPostprocessor(processor.production, policy, candidates, reasons,
                               {trial.sigma: weights})


def matched_primitive_residuals(points, membership, counts, predicted, oracle, intersection):
    pk, pp, _ = predicted
    ok, op, _ = oracle
    order = np.argsort(membership, kind="stable")
    bounds = np.r_[0, counts.cumsum()]
    results = []
    for kind in (1, 4, 5):
        common = intersection[(pk[intersection] == kind) & (ok[intersection] == kind)]
        predicted_rms, oracle_rms = [], []
        for i in common:
            xyz = points[order[bounds[i]:bounds[i+1]]]
            sl = SLICES[kind]
            predicted_rms.append(float(np.sqrt(primitive_squared_residual(xyz, kind, pp[i:i+1, sl]).mean())))
            oracle_rms.append(float(np.sqrt(primitive_squared_residual(xyz, kind, op[i:i+1, sl]).mean())))
        results.append(dict(kind=kind, nodes=len(common), points=int(counts[common].sum()),
                            predicted_rms_sum=float(sum(predicted_rms)), oracle_rms_sum=float(sum(oracle_rms))))
    return results


def evaluate_oracle_object(production, sample, points, trial, parent_bw, policy, *, oracle=False, export=False):
    if not oracle:
        raise ValueError("Explicit oracle authorization is required")
    if not trial.beta:
        raise ValueError("Oracle diagnostic requires the locked E2-02 geometry settings")
    start = perf_counter()
    membership, counts = sample["point2sp"], sample["sp_size"]
    predicted, predicted_debug = member_processor(production, points, membership, counts, [trial], policy, export=export)
    decoded_pred = decode_candidates(production["pred_type_raw"], production["param_pred"])
    decoded_gt = oracle_candidates(sample)
    kinds, params, reasons = decoded_gt
    candidates = np.flatnonzero(reasons == "valid")
    if len(reasons) != len(predicted.f):
        raise ValueError("Oracle target rows differ from frozen node order")
    chunk = dict(point_chunk=policy["point_chunk"], candidate_chunk=policy["candidate_chunk"])
    tick = perf_counter()
    timings = {}
    weights = member_affinities(points, membership, counts, kinds, params, candidates, [trial.sigma],
                                **chunk, timings=timings)
    gt = MatrixPostprocessor(production, policy, candidates, reasons, weights, perf_counter()-tick, timings)
    intersection = np.intersect1d(predicted.candidates, gt.candidates)
    results, predictions, used_processors = {}, {}, {}
    memo = {}

    def record(name, processor, setting=trial):
        begin = perf_counter()
        pred = processor.predict(setting)
        results[name] = score_prediction(pred, production, sample, begin, memo=memo)
        predictions[name] = pred
        used_processors[name] = processor
        return pred

    record("predicted", predicted)
    record("oracle", gt)
    for name, processor in (("matched_predicted", predicted), ("matched_oracle", gt)):
        keep = np.isin(processor.candidates, intersection)
        matrix = processor.weights[trial.sigma][np.ix_(keep, keep)]
        if np.array_equal(processor.candidates, intersection):
            original = "predicted" if processor is predicted else "oracle"
            results[name], predictions[name] = results[original], predictions[original]
            used_processors[name] = processor
        else:
            record(name, restrict_processor(processor, intersection, matrix, trial, policy))
    pm, om = predictions["matched_predicted"], predictions["matched_oracle"]
    if not np.array_equal(pm.valid, om.valid):
        raise ValueError("Matched candidate masks differ")
    active_diff = pm.active ^ om.active
    if active_diff.any():
        a = used_processors["matched_predicted"]
        b = used_processors["matched_oracle"]
        common, wa, wb = restrict_to_common_active(a.weights[trial.sigma], b.weights[trial.sigma], intersection,
                                                  np.flatnonzero(pm.active & om.active), policy["degree_tol"])
        for name, proc, w in (("common_active_predicted", a, wa), ("common_active_oracle", b, wb)):
            record(name, restrict_processor(proc, common, w, trial, policy, reason="excluded_by_active_match"))
    else:
        for name, source in (("common_active_predicted", "matched_predicted"),
                             ("common_active_oracle", "matched_oracle")):
            results[name], predictions[name] = results[source], predictions[source]
            used_processors[name] = used_processors[source]
    if not np.array_equal(predictions["common_active_predicted"].active, predictions["common_active_oracle"].active):
        raise ValueError("Common active masks differ")

    record("parent_locked", ObjectPostprocessor(production, policy), Trial(parent_bw))
    pv, ov = predictions["predicted"].valid, predictions["oracle"].valid
    diagnostics = dict(object_id=sample["object_id"], nodes=len(counts), points=int(counts.sum()),
                       matched_active_diff_nodes=int(active_diff.sum()),
                       matched_active_diff_points=int(counts[active_diff].sum()),
                       target_sha256=arrays_sha({key: sample[key] for key in
                                                ("sp_type_gt", "sp_param_gt", "sp_param_valid", "sp_label_valid")}),
                       predicted_target_same_type_nodes=int((decoded_pred[0][intersection] == kinds[intersection]).sum()))
    for name, mask in (("both_valid", pv & ov), ("predicted_only", pv & ~ov),
                       ("oracle_only", ov & ~pv), ("neither_valid", ~(pv | ov))):
        diagnostics[name+"_nodes"] = int(mask.sum())
        diagnostics[name+"_points"] = int(counts[mask].sum())
    validity = {}
    for prefix, decoded in (("predicted", decoded_pred), ("oracle", decoded_gt)):
        for reason in np.unique(decoded[2]):
            mask = decoded[2] == reason
            validity[f"{prefix}/{reason}"] = (int(mask.sum()), int(counts[mask].sum()))
    residuals = matched_primitive_residuals(points, membership, counts, decoded_pred, decoded_gt, intersection)
    diagnostics["object_total_s"] = perf_counter() - start

    if export:
        oracle_debug = member_affinities(points, membership, counts, kinds, params, candidates, [trial.sigma],
                                         **chunk, all_sources=True)
        predictions["predicted"].debug = predicted.debug_matrices(trial.sigma, predicted_debug[trial.sigma])
        predictions["oracle"].debug = gt.debug_matrices(trial.sigma, oracle_debug[trial.sigma])
        for name in PATHS[2:]:
            p = used_processors[name]
            full = np.zeros((len(counts), len(p.candidates)), dtype=np.float64)
            full[p.candidates] = p.weights[trial.sigma]
            if predictions[name].debug is None:
                predictions[name].debug = p.debug_matrices(trial.sigma, full)
        predictions["oracle"].debug.update(oracle_type=sample["sp_type_gt"],
                                           oracle_parameters=sample["sp_param_gt"],
                                           oracle_target_valid=sample["sp_param_valid"])
    return results, diagnostics, validity, residuals, predictions if export else {}

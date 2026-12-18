"""Score exact member mean affinity with the frozen E2 graph and evaluator."""

from time import perf_counter

import numpy as np
from sklearn.metrics import adjusted_rand_score

from scripts.evaluate_sp_e2 import ObjectPostprocessor
from utils.sp_feature_cache import sha
from utils.sp_geometric_consistency import centroid_affinity, induced_graph
from utils.sp_member_affinity import member_affinities
from utils.sp_metrics import expand, score
from utils.sp_primitive_geometry import decode_candidates
from utils.sp_spectral import decompose, spectral_features


class MatrixPostprocessor(ObjectPostprocessor):
    """Use the shared fusion, fallback and clustering with directed matrices."""

    def __init__(self, production, policy, candidates, reasons, weights, affinity_s=0., member_timings=None):
        super().__init__(production, policy)
        self.candidates = candidates
        self.reasons = reasons
        self.weights = weights
        self.affinity_s = affinity_s
        self.member_timings = member_timings or {}
        self.residual_s = self.member_timings.get("residual_s", 0.)

    def _geometry(self, sigma, k):
        policy = self.policy
        if sigma not in self.spectra:
            w = self.weights[sigma]
            start = perf_counter()
            graph = induced_graph(w, self.candidates, policy["degree_tol"])
            spectral_start = perf_counter()
            spectrum = decompose(graph, policy["eigenpair_tol"])
            self.spectra[sigma] = graph, spectrum, dict(
                affinity_s=self.affinity_s, graph_s=spectral_start - start,
                eigensolve_s=perf_counter() - spectral_start,
                zero_weights=int(np.count_nonzero(w == 0)), unit_weights=int(np.count_nonzero(w == 1)),
                directed_edges=w.size, eigenpair_residual=spectrum.residual,
                min_active_degree=float(graph.degree.min()) if graph.degree.size else None,
                max_active_degree=float(graph.degree.max()) if graph.degree.size else None,
                **{k: v for k, v in self.member_timings.items() if k != "residual_s"})
        graph, spectrum, timing = self.spectra[sigma]
        key = sigma, k
        if key not in self.embeddings:
            start = perf_counter()
            result = spectral_features(spectrum, graph.active, len(self.f), k,
                                       policy["eigenvalue_tol"], policy["tie_tol"])
            self.embeddings[key] = (*result, perf_counter() - start)
        return graph, spectrum, timing, self.embeddings[key]

    def debug_matrices(self, sigma, full_source_weights):
        graph, spectrum, _ = self.spectra[sigma]
        w = np.zeros((len(self.f), len(self.f)))
        w[:, self.candidates] = full_source_weights
        w[np.ix_(self.candidates, self.candidates)] = self.weights[sigma]
        a, normalized = np.zeros_like(w), np.zeros_like(w)
        index = np.ix_(graph.active, graph.active)
        a[index], normalized[index] = graph.weights, graph.normalized
        return dict(W=w, A=a, normalized=normalized, eigenvalues=spectrum.values, reasons=self.reasons)


def member_processor(production, points, membership, counts, trials, policy, *, export=False):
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
    weights = member_affinities(*args, **chunk, timings=timings)
    processor = MatrixPostprocessor(production, policy, candidates, reasons, weights,
                                    perf_counter() - start, timings)
    full = member_affinities(*args, **chunk, all_sources=True) if export else {}
    return processor, full


def score_prediction(pred, production, sample, start, *, scores_only=False, memo=None):
    labels = pred.labels.astype("<i8").tobytes()
    score_start = perf_counter()
    if memo is not None and labels in memo:
        row, instances = memo[labels]
    else:
        row, instances = score(sample, pred.labels, production["pred_type_raw"])
        if memo is not None:
            memo[labels] = row, instances
    if scores_only:
        return row["miou"]
    counts = sample["sp_size"]
    oid = sample["object_id"]
    timings = dict(member_group_s=0., kernel_s=0., aggregation_s=0., graph_s=0., candidate_point_pairs=0)
    timings.update(pred.diagnostics)
    row = dict(row, object_id=oid, partition_sha256=sha(labels), nodes=len(counts),
               points=int(counts.sum()), ceiling=float(sample["raw_hits"].sum() / counts.sum()),
               score_s=perf_counter() - score_start, trial_s=perf_counter() - start, **timings)
    masks = {}
    if pred.valid is not None:
        row.update(valid_nodes=int(pred.valid.sum()), valid_points=int(counts[pred.valid].sum()),
                   active_nodes=int(pred.active.sum()), active_points=int(counts[pred.active].sum()),
                   spline_nodes=int(np.isin(production["pred_type_raw"], [0, 2, 6, 7, 8, 9]).sum()))
        masks = dict(valid_mask=pred.valid.tolist(), active_mask=pred.active.tolist())
    return row, [dict(object_id=oid, **r) for r in instances], masks, {}


def evaluate_members(production, sample, points, trials, policy, *, scores_only=False):
    processor, _ = member_processor(production, points, sample["point2sp"], sample["sp_size"], trials, policy)
    result, memo = {}, {}
    for trial in trials:
        start = perf_counter()
        pred = processor.predict(trial)
        result[trial.id] = score_prediction(pred, production, sample, start, scores_only=scores_only, memo=memo)
    return result


def compare_object(production, sample, points, trial, policy):
    start = perf_counter()
    counts = sample["sp_size"]
    membership = sample["point2sp"]
    member, _ = member_processor(production, points, membership, counts, [trial], policy)
    a = member.predict(trial)
    member_score = score_prediction(a, production, sample, start)
    start = perf_counter()
    centroid = ObjectPostprocessor(production, policy)
    b = centroid.predict(trial)
    centroid_score = score_prediction(b, production, sample, start)
    if not np.array_equal(a.valid, b.valid):
        raise ValueError("Member and centroid candidate eligibility differs")
    difference = a.active ^ b.active
    diagnostics = dict(object_id=sample["object_id"], differing_nodes=int(difference.sum()),
                       differing_points=int(counts[difference].sum()),
                       partition_ari=float(adjusted_rand_score(a.labels[membership], b.labels[membership])))
    if not difference.any():
        return member_score, centroid_score, member_score, centroid_score, diagnostics

    common = np.flatnonzero(a.active & b.active)
    member_w = member.weights[trial.sigma]
    centroid_w = centroid_affinity(centroid.q, trial.sigma)
    while True:
        keep = np.isin(member.candidates, common)
        idx = np.ix_(keep, keep)
        wa, wb = member_w[idx], centroid_w[idx]
        ga = induced_graph(wa, common, policy["degree_tol"])
        gb = induced_graph(wb, common, policy["degree_tol"])
        new_common = np.intersect1d(ga.active, gb.active)
        if np.array_equal(common, new_common):
            break
        common = new_common
    common_scores = []
    for weights in (wa, wb):
        processor = MatrixPostprocessor(production, policy, common, member.reasons, {trial.sigma: weights})
        start = perf_counter()
        common_scores.append(score_prediction(processor.predict(trial), production, sample, start))
    return member_score, centroid_score, *common_scores, diagnostics


def point_export(pred, production, sample, points):
    membership = sample["point2sp"]
    result = dict(pred.debug or {}, points=points, original_rows=np.arange(len(points)),
                  point2sp=membership, point_pred_instance=expand(pred.labels, membership),
                  point_pred_type=expand(production["pred_type_raw"], membership),
                  sp_pred_instance=pred.labels, orig_instance_gt=sample["orig_instance_gt"])
    if pred.valid is not None:
        result.update(valid=pred.valid, active=pred.active)
    if pred.geometry is not None:
        result["G"] = pred.geometry
    return result

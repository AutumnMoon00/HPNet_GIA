"""Score cached E2 postprocessing with the frozen parent evaluator."""
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from utils.sp_clustering import cluster
from utils.sp_feature_cache import sha
from utils.sp_geometric_consistency import centroid_affinity, centroid_residuals, induced_graph
from utils.sp_hybrid_features import fuse
from utils.sp_metrics import expand, score
from utils.sp_primitive_geometry import decode_candidates
from utils.sp_spectral import decompose, spectral_features


@dataclass
class Processed:
    semantic: np.ndarray
    labels: np.ndarray
    geometry: np.ndarray | None
    valid: np.ndarray | None
    active: np.ndarray | None
    diagnostics: dict
    debug: dict | None


class ObjectPostprocessor:
    """Object-scoped residual and eigenspace reuse across bandwidths, K and beta."""
    def __init__(self, production, policy, *, debug=False):
        self.production = production
        self.policy = policy
        self.debug = debug
        self.f = production["embedding"]
        if not np.isfinite(self.f).all():
            raise ValueError("Nonfinite semantic descriptor")
        self.q = None
        self.spectra = {}
        self.embeddings = {}
        self.semantic_labels = {}
        self.residual_s = 0

    def _geometry(self, sigma, k):
        p = self.policy
        if self.q is None:
            start = perf_counter()
            kinds, decoded, self.reasons = decode_candidates(self.production["pred_type_raw"], self.production["param_pred"])
            self.candidates = np.flatnonzero(self.reasons == "valid")
            self.q = centroid_residuals(self.production["sp_centroid"], kinds, decoded, self.candidates,
                                        block=p["candidate_block"])
            self.debug_q = None
            if self.debug:
                self.debug_q = centroid_residuals(self.production["sp_centroid"], kinds, decoded, self.candidates,
                                                  block=p["candidate_block"], debug=True)
            self.residual_s = perf_counter() - start
        if sigma not in self.spectra:
            start = perf_counter()
            directed = centroid_affinity(self.q, sigma)
            graph = induced_graph(directed, self.candidates, p["degree_tol"])
            spectral_start = perf_counter()
            spectrum = decompose(graph, p["eigenpair_tol"])
            self.spectra[sigma] = graph, spectrum, dict(
                affinity_s=spectral_start - start, eigensolve_s=perf_counter() - spectral_start,
                zero_weights=int(np.count_nonzero(directed == 0)), unit_weights=int(np.count_nonzero(directed == 1)),
                directed_edges=directed.size, eigenpair_residual=spectrum.residual,
                min_active_degree=float(graph.degree.min()) if graph.degree.size else None,
                max_active_degree=float(graph.degree.max()) if graph.degree.size else None)
        graph, spectrum, timing = self.spectra[sigma]
        key = sigma, k
        if key not in self.embeddings:
            start = perf_counter()
            u, rank, dropped, reason = spectral_features(spectrum, graph.active, len(self.f), k,
                                                        p["eigenvalue_tol"], p["tie_tol"])
            self.embeddings[key] = u, rank, dropped, reason, perf_counter() - start
        return graph, spectrum, timing, self.embeddings[key]

    def predict(self, trial):
        p = self.policy
        f = features = self.f
        g = valid = active = debug = None
        diag = dict(fallback="semantic_control", rank=0, dropped_modes=0, constant_f=False,
                    residual_s=0, affinity_s=0, eigensolve_s=0, spectral_features_s=0, fusion_s=0,
                    zero_weights=0, unit_weights=0, directed_edges=0, eigenpair_residual=None,
                    min_active_degree=None, max_active_degree=None, mixed_pair_rms_f=None, mixed_pair_rms_h=None)
        if trial.beta:
            graph, spectrum, timing, (u, rank, dropped, reason, feature_s) = self._geometry(trial.sigma, trial.k)
            start = perf_counter()
            if reason is None:
                features, g, reason, constant = fuse(f, u, graph.active, trial.beta, p["rms_tol"], p["constant_f_scale"])
            else:
                constant = False
            valid = self.reasons == "valid"
            active = np.isin(np.arange(len(f)), graph.active)
            diag.update(timing, fallback=reason or "", rank=rank, dropped_modes=dropped, constant_f=constant,
                        residual_s=self.residual_s, spectral_features_s=feature_s, fusion_s=perf_counter() - start)
            if g is not None and not active.all():
                # Mean squared distance across the active/inactive boundary without a pairwise matrix.
                one, other = f[active].astype(float), f[~active].astype(float)
                diff = one.mean(axis=0) - other.mean(axis=0)
                square = one.var(axis=0).sum() + other.var(axis=0).sum() + diff @ diff
                diag["mixed_pair_rms_f"] = float(np.sqrt(square))
                diag["mixed_pair_rms_h"] = float(np.sqrt(square + trial.beta**2 * np.mean((g[active]**2).sum(axis=1))))
            if self.debug:
                n = len(f)
                full_w = np.zeros((n, n))
                full_w[:, self.candidates] = centroid_affinity(self.debug_q, trial.sigma)
                full_w[np.ix_(self.candidates, self.candidates)] = centroid_affinity(self.q, trial.sigma)
                a = np.zeros_like(full_w)
                normalized = np.zeros_like(full_w)
                index = np.ix_(graph.active, graph.active)
                a[index], normalized[index] = graph.weights, graph.normalized
                debug = dict(W=full_w, A=a, normalized=normalized, eigenvalues=spectrum.values, reasons=self.reasons)
        start = perf_counter()
        if features is f:
            if trial.bandwidth not in self.semantic_labels:
                self.semantic_labels[trial.bandwidth] = cluster(f, trial.bandwidth)
            labels = self.semantic_labels[trial.bandwidth]
        else:
            labels = cluster(features, trial.bandwidth)
        diag["cluster_s"] = perf_counter() - start
        return Processed(f, labels, g, valid, active, diag, debug)


def evaluate_object(production, sample, trials, policy, *, export=False, scores_only=False):
    """Score one object for multiple settings without re-reading predictions."""
    processor = ObjectPostprocessor(production, policy, debug=export)
    counts = sample["sp_size"]
    raw = production["pred_type_raw"]
    membership = sample["point2sp"]
    scores = {}
    results = {}
    for trial in trials:
        start = perf_counter()
        pred = processor.predict(trial)
        cluster_done = perf_counter()
        label_bytes = pred.labels.astype("<i8").tobytes()
        if label_bytes not in scores:
            scores[label_bytes] = score(sample, pred.labels, raw)
        row, instances = scores[label_bytes]
        if scores_only:
            results[trial.id] = row["miou"]
            continue
        row = dict(row, object_id=sample["object_id"], partition_sha256=sha(label_bytes),
                   nodes=len(counts), points=int(counts.sum()), ceiling=float(sample["raw_hits"].sum() / counts.sum()),
                   score_s=perf_counter() - cluster_done, trial_s=perf_counter() - start, **pred.diagnostics)
        masks = {}
        if pred.valid is not None:
            row.update(valid_nodes=int(pred.valid.sum()), valid_points=int(counts[pred.valid].sum()),
                       active_nodes=int(pred.active.sum()), active_points=int(counts[pred.active].sum()),
                       spline_nodes=int(np.isin(raw, [0, 2, 6, 7, 8, 9]).sum()))
            masks = dict(valid_mask=pred.valid.tolist(), active_mask=pred.active.tolist())
        payload = {}
        if export:
            payload = dict(pred.debug or {}, F=pred.semantic, point2sp=membership,
                           point_pred_instance=expand(pred.labels, membership), point_pred_type=expand(raw, membership),
                           sp_pred_instance=pred.labels, orig_instance_gt=sample["orig_instance_gt"])
            if pred.geometry is not None:
                payload["G"] = pred.geometry
            if pred.valid is not None:
                payload.update(valid=pred.valid, active=pred.active)
        results[trial.id] = row, [dict(object_id=sample["object_id"], **r) for r in instances], masks, payload
    return results


def grouped_instances(rows):
    by_object = defaultdict(list)
    for row in rows:
        by_object[row["object_id"]].append(row)
    return by_object


def verify_parent(objects, instances, archived_objects, archived_instances):
    expected = {r["object_id"]: r for r in archived_objects}
    expected_details = grouped_instances(archived_instances)
    keys = ("partition_sha256", "type_points", "type_correct", "miou")
    for row in objects:
        original = expected[row["object_id"]]
        for key in keys:
            value = "" if row[key] is None else str(row[key])
            if value != original[key]:
                raise ValueError(f"{row['object_id']}: frozen parent differs in {key}")
    expected_rows = [r for oid in (row["object_id"] for row in objects) for r in expected_details[oid]]
    if [{k: str(v) for k, v in row.items()} for row in instances] != expected_rows:
        raise ValueError("Frozen parent instance rows differ")

"""Per-object E3 fusion with the frozen reference MeanShift and point evaluator."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from utils.sp_boundary_smoothness import smoothness_descriptor
from utils.sp_clustering import cluster
from utils.sp_metrics import expand, score
from utils.sp_feature_cache import sha


@dataclass
class Prediction:
    labels: np.ndarray
    raw_types: np.ndarray
    feature_dtype: str
    fallback: str
    timings: dict


def postprocess_e3(reference_output, graph, mode, gamma, bandwidth, config=None, *, descriptor=None):
    if not np.isfinite(gamma) or gamma < 0 or not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Invalid fusion weight or bandwidth")
    start = perf_counter()
    features = reference_output.H_ref
    fallback = "semantic_control"
    if gamma > 0:
        if descriptor is None:
            descriptor = smoothness_descriptor(graph, reference_output.F, mode, config)
        fallback = descriptor.diagnostics["fallback"]
        if descriptor.diagnostics["mode"] != mode or len(descriptor.active) != len(features):
            raise ValueError("Descriptor mode or node order incompatible with reference")
        if descriptor.Us is not None:
            features = np.concatenate((features, gamma*descriptor.Us), axis=1)
    fused = perf_counter()
    labels = cluster(features, bandwidth)
    if len(labels) != len(reference_output.raw_types):
        raise ValueError("Prediction node coverage differs")
    return Prediction(labels, reference_output.raw_types, str(features.dtype), fallback,
                      dict(fusion_s=fused-start, clustering_s=perf_counter()-fused))


def score_prediction(record, prediction):
    start = perf_counter()
    point_labels = expand(prediction.labels, record.point2sp)
    point_types = expand(prediction.raw_types, record.point2sp)
    if len(point_labels) != len(record.points) or len(point_types) != len(record.points):
        raise ValueError("Incomplete original point predictions")
    expanded = perf_counter()
    row, instances = score(record.sample, prediction.labels, prediction.raw_types)
    row.update(object_id=record.object_id, partition_sha256=sha(prediction.labels.astype("<i8").tobytes()),
               nodes=len(record.counts), points=len(record.points))
    return (row, [dict(object_id=record.object_id, **r) for r in instances], point_labels, point_types,
            dict(expansion_s=expanded-start, scoring_s=perf_counter()-expanded))

"""E3-00 local CPU preflight, smoke, and independent cache/reference replay."""
import argparse
import csv
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from scipy.spatial.distance import pdist

from scripts.e3_00_reference import (CONFIG, PRODUCTION_SOURCES, atomic_publish, bound, check_lock,
                                    git_provenance, preflight, verify_artifacts)
from scripts.evaluate_sp_e2 import verify_parent
from scripts.evaluate_sp_e3 import postprocess_e3, score_prediction
from scripts.sp_e2_data import config, table
from scripts.sp_e2_validation import load_json
from scripts.sp_e3_data import read_record
from utils.sp_boundary_graph import aggregate_boundary_graph, build_contacts, quantiles
from utils.sp_boundary_graph_cache import FIELDS, graph_digest, publish, read
from utils.sp_boundary_smoothness import smoothness_descriptor
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha
from utils.sp_metrics import expand


MODES = ("topology", "boundary_normal")


def write_json(path, value):
    # Progress is mutable within one run; replace it atomically, never a prior run.
    temp = path.with_suffix(path.suffix+".partial")
    temp.write_bytes(encoded(value)+b"\n")
    os.replace(temp, path)


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(path.suffix+".partial")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def inventory(output, exclude=()):
    return {str(p.relative_to(output)): bound(p) for p in sorted(output.rglob("*"))
            if p.is_file() and p.name not in exclude and not p.name.endswith(".partial")}


def run_dir(settings, stage):
    root = Path("results/e3")/settings["run_prefix"]/settings["reference_id"]
    directory = root/f"{stage}-{os.environ.get('SLURM_JOB_ID', 'local')}-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    print(f"Output: {directory}", flush=True)
    return directory


def test_sources():
    return {str(p): file_sha(p) for p in sorted([*PRODUCTION_SOURCES, *Path("tests/e3_00").glob("test_*.py")])}


def run_tests(settings, output):
    sources = test_sources()
    checks = {}
    commands = {"e3": [sys.executable, "-m", "unittest", "discover", "-s", "tests/e3_00", "-v"],
                "regressions": ["bash", "run_e2_08.sh", "test"]}
    for name, command in commands.items():
        path = output/f"{name}.log"
        with path.open("w") as log:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = proc.wait()
        checks[name] = dict(command=command, exit_code=code, log=bound(path))
    status = "PASS" if all(c["exit_code"] == 0 for c in checks.values()) and sources == test_sources() else "FAIL"
    write_json(output/"tests.json", dict(status=status, sources=sources, checks=checks, provenance=git_provenance()))
    if status != "PASS":
        raise ValueError("E3 or inherited regression tests failed")


def verified_tests(settings, path=None):
    root = Path("results/e3")/settings["run_prefix"]/settings["reference_id"]
    candidates = [Path(path)] if path else sorted(root.glob("test-*/tests.json"), key=lambda p:p.stat().st_mtime, reverse=True)
    for candidate in candidates:
        receipt = load_json(candidate)
        if receipt["status"] == "PASS" and receipt["sources"] == test_sources():
            if set(receipt["checks"]) != {"e3", "regressions"} or any(c["exit_code"] for c in receipt["checks"].values()):
                raise ValueError("Invalid E3 test receipt")
            verify_artifacts({key: value["log"] for key, value in receipt["checks"].items()})
            return bound(candidate)
    raise ValueError("No PASS test receipt for these sources; run bash run_e3.sh test")


def graph_identity(record, binding, settings):
    return dict(schema=settings["graph_schema"], split="val", object_id=record.object_id,
                N=len(record.points), M=len(record.counts), source=record.identity["source"],
                prepared=record.identity["prepared"], original=record.identity["original"],
                xyz_sha256=arrays_sha(dict(points=record.points)), normals_sha256=arrays_sha(dict(normals=record.normals)),
                mapping_sha256=record.identity["mapping_sha256"], geometry_sha256=record.identity["geometry_sha256"],
                e2_reference_sha256=settings["e2_reference_sha256"],
                source_partition_digest=binding["source_partition_digest"], graph_config_hash=binding["graph_config_hash"])


def graph_path(identity, settings):
    return (Path(settings["cache_root"])/identity["source_partition_digest"]/identity["graph_config_hash"]
            /identity["split"]/(identity["object_id"]+".h5"))


def manifest_row(path, identity, graph, reused):
    return dict(**identity, E=len(graph.contact_count), path=str(path), identity_sha256=sha(encoded(identity)),
                graph_sha256=graph_digest(graph), payload_sha256=arrays_sha(graph.arrays()),
                file_sha256=file_sha(path), bytes=path.stat().st_size, reused=reused, status="PASS")


def verify_manifest_row(row, path, identity, graph):
    actual = manifest_row(path, identity, graph, True)
    if any(str(actual[key]) != str(row[key]) for key in actual if key != "reused"):
        raise ValueError(f"Changed completed graph inventory for {identity['object_id']}")


def resume_inventory(folder, binding):
    folder = Path(folder)
    old = load_json(folder/"binding.json")
    if old != binding:
        raise ValueError("Resume source/reference/config binding differs")
    rows = table(folder/"progress.csv")
    ids = [row["object_id"] for row in rows]
    if ids != binding["smoke_ids"][:len(ids)] or any(row["status"] != "PASS" for row in rows):
        raise ValueError("Resume inventory differs from the requested ordered fixtures")
    for row in rows:
        bound(row["path"], row["file_sha256"])
    return dict(zip(ids, rows))


def reference_replay(record, bundle, archived_objects, archived_instances, settings):
    pred = postprocess_e3(record.reference, None, "topology", 0., settings["b0"])
    row, instances, point_labels, point_types, timing = score_prediction(record, pred)
    verify_parent([row], instances, archived_objects, archived_instances)
    archive = next(r for r in archived_objects if r["object_id"] == record.object_id)
    for key in ("gt_instances", "splits", "merges", "predicted_clusters"):
        if row[key] != int(archive[key]):
            raise ValueError(f"Frozen reference differs: {record.object_id} {key}")
    if record.reference.H_ref is not record.reference.F or pred.feature_dtype != "float32":
        raise ValueError("Frozen semantic feature dtype/identity changed")
    npz = bundle.parent/"full_validation"/f"predictions_{settings['b0']}"/(record.object_id+".npz")
    saved_artifact = None
    error = None
    if npz.exists():
        saved_artifact = bound(npz)
        with np.load(npz) as saved:
            np.testing.assert_array_equal(point_types, saved["point_pred_type"])
            np.testing.assert_allclose(record.reference.F, saved["embedding"], atol=1e-6, rtol=1e-6)
            error = float(np.max(np.abs(record.reference.F-saved["embedding"])))
            if "point_pred_instance" in saved:
                np.testing.assert_array_equal(point_labels, saved["point_pred_instance"])
    info = dict(object_id=record.object_id, status="PASS", feature_sha256=arrays_sha(dict(F=record.reference.F)),
                raw_type_sha256=arrays_sha(dict(raw=record.reference.raw_types)), partition_sha256=row["partition_sha256"],
                points=row["points"], nodes=row["nodes"], instance_rows=len(instances), miou=row["miou"],
                type_correct=row["type_correct"], type_points=row["type_points"],
                archived_npz=str(npz) if saved_artifact else "", archived_npz_sha256=saved_artifact["sha256"] if saved_artifact else "",
                max_embedding_error=error, archived_npz_status="verified" if saved_artifact else "not exported")
    return pred, row, instances, point_labels, point_types, info, dict(pred.timings, **timing)


def boundary_diagnostic(record, contacts, graph):
    """Only called after predictions. Labels enter this diagnostic exclusively."""
    gt = record.sample["orig_instance_gt"]
    p, q = contacts.point_pairs.T
    labeled = (gt[p] >= 0) & (gt[q] >= 0)
    agree = labeled & (gt[p] == gt[q])
    valid_normals = np.isfinite(graph.contact_angles)
    keys = np.sort(np.column_stack((record.point2sp[p], record.point2sp[q])), axis=1)
    edges, inverse = np.unique(keys, axis=0, return_inverse=True)
    np.testing.assert_array_equal(edges.T, graph.edge_index)
    e = len(edges)
    labeled_count = np.bincount(inverse[labeled], minlength=e)
    matching = np.bincount(inverse[agree], minlength=e)
    labeled_valid = np.bincount(inverse[labeled & valid_normals], minlength=e)
    rows = []
    for idx, (i, j) in enumerate(edges):
        fraction = float(matching[idx]/labeled_count[idx]) if labeled_count[idx] else None
        group = ("undefined" if fraction is None else "high_match" if fraction >= .9 else
                 "low_match" if fraction <= .1 else "mixed")
        rows.append(dict(object_id=record.object_id, i=int(i), j=int(j), contacts=int(graph.contact_count[idx]),
                         valid_normal_contacts=int(graph.valid_contact_count[idx]), labeled_contacts=int(labeled_count[idx]),
                         labeled_valid_normals=int(labeled_valid[idx]), matching_contacts=int(matching[idx]),
                         label_agreement=fraction, group=group, affinity=float(graph.mean_smoothness[idx])))
    return rows


def compare_descriptors(one, two, tolerance):
    np.testing.assert_array_equal(one.active, two.active)
    np.testing.assert_allclose(one.eigenvalues, two.eigenvalues, atol=tolerance, rtol=tolerance)
    if (one.Us is None) != (two.Us is None) or one.diagnostics["fallback"] != two.diagnostics["fallback"]:
        raise ValueError("Heat descriptor fallback differs on replay")
    if one.Us is None:
        return 0., 0.
    a, b = one.Us, two.Us
    gram_a, gram_b = a@a.T, b@b.T
    distance_a, distance_b = pdist(a), pdist(b)
    np.testing.assert_allclose(gram_a, gram_b, atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(distance_a, distance_b, atol=tolerance, rtol=tolerance)
    return float(np.max(np.abs(gram_a-gram_b))), float(np.max(np.abs(distance_a-distance_b)))


def fixture_audit(record, reference, graph, settings, descriptors):
    """Run both fixed integration paths without scoring them."""
    results = {}
    for mode in MODES:
        desc = descriptors[mode]
        pred = postprocess_e3(record.reference, graph, mode, .5, settings["b0"], descriptor=desc)
        expand_start = perf_counter()
        np.testing.assert_array_equal(expand(pred.raw_types, record.point2sp), reference[4])
        if pred.labels.shape != reference[0].labels.shape or len(expand(pred.labels, record.point2sp)) != len(record.points):
            raise ValueError("Incomplete positive-gamma prediction")
        pred.timings["expansion_s"] = perf_counter()-expand_start
        results[mode] = pred
    return results


def save_example(path, record, reference, contacts, graph, descriptors, predictions):
    payload = dict(points=record.points, normals=record.normals, point2sp=record.point2sp, F=record.reference.F,
                   orig_instance_gt=record.sample["orig_instance_gt"], raw_types=record.reference.raw_types,
                   reference_labels=reference[0].labels, point_pred_instance=reference[3], point_pred_type=reference[4],
                   point_pairs=contacts.point_pairs, distances=contacts.distances, contact_angles=graph.contact_angles,
                   valid_normal_contacts=np.isfinite(graph.contact_angles), **graph.arrays())
    for mode, desc in descriptors.items():
        u = desc.Us if desc.Us is not None else np.empty((graph.nodes, 0), dtype=np.float64)
        payload.update({f"Us_{mode}": u, f"gram_{mode}": u@u.T, f"eigenvalues_{mode}": desc.eigenvalues,
                        f"active_{mode}": desc.active, f"labels_{mode}": predictions[mode].labels,
                        f"A_{mode}": graph.adjacency(mode)})
    np.savez_compressed(path, **payload)


def compare_example(path, saved_path, tolerance):
    with np.load(path) as a, np.load(saved_path) as b:
        for key in a.files:
            if key.startswith("Us_"):
                continue  # basis rotations are allowed; Gram and distances are compared.
            if key.startswith(("gram_", "eigenvalues_")):
                np.testing.assert_allclose(a[key], b[key], atol=tolerance, rtol=tolerance)
            else:
                np.testing.assert_array_equal(a[key], b[key])


def plot_audit(output, edge_rows, audited_ids):
    import matplotlib.pyplot as plt
    folder = output/"figures"
    folder.mkdir()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    angles = []
    for oid in audited_ids:
        with np.load(output/"examples"/(oid+".npz")) as data:
            a = data["contact_angles"]
            angles.extend(np.rad2deg(a[np.isfinite(a)]).tolist())
    axes[0].hist(angles, bins=np.linspace(0, 90, 37)); axes[0].set(xlabel="Contact angle (degrees)", ylabel="Contacts")
    axes[1].hist([r["affinity"] for r in edge_rows], bins=np.linspace(0, 1, 31)); axes[1].set(xlabel="Mean boundary affinity", ylabel="Edges")
    fig.tight_layout(); fig.savefig(folder/"contact_distributions.png", dpi=140); plt.close(fig)
    # Choose graph examples by geometry alone, never using a segmentation score.
    representative = sorted(audited_ids, key=lambda oid: -sum(r["object_id"] == oid for r in edge_rows))[:2]
    for oid in representative:
        with np.load(output/"examples"/(oid+".npz")) as data:
            fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
            for ax, mode in zip(axes, MODES):
                im = ax.imshow(data[f"A_{mode}"], vmin=0, vmax=1, cmap="viridis")
                ax.set(title=mode, xlabel="Superpoint row", ylabel="Superpoint row")
            fig.colorbar(im, ax=axes); fig.savefig(folder/f"{oid}_affinities.png", dpi=140); plt.close(fig)
    # Export both extremes, each chosen by measured angle among valid raw contacts.
    examples = []
    for oid in audited_ids:
        with np.load(output/"examples"/(oid+".npz")) as data:
            angle = data["contact_angles"]
            valid = np.flatnonzero(np.isfinite(angle))
            if len(valid):
                examples.extend((float(angle[idx]), oid, int(idx)) for idx in (valid[np.argmin(angle[valid])], valid[np.argmax(angle[valid])]))
    if examples:
        fig = plt.figure(figsize=(10, 5))
        for pos, chosen in enumerate((min(examples), max(examples)), 1):
            angle, oid, idx = chosen
            with np.load(output/"examples"/(oid+".npz")) as data:
                ax = fig.add_subplot(1, 2, pos, projection="3d")
                points, pairs = data["points"], data["point_pairs"]
                p, q = pairs[idx]; center = (points[p]+points[q])/2
                nearest = np.argsort(np.linalg.norm(points-center, axis=1))[:250]
                ax.scatter(*points[nearest].T, c=data["point2sp"][nearest], s=6, cmap="tab20", alpha=.55)
                ax.plot(*points[[p, q]].T, color="red", linewidth=3)
                ax.scatter(*points[[p, q]].T, c="red", s=25)
                ax.set_title(f"{oid}: {np.rad2deg(angle):.2f}°")
        fig.tight_layout(); fig.savefig(folder/"raw_contact_examples.png", dpi=140); plt.close(fig)


def audit_objects(output, bundle, binding, settings, *, previous=None, resumed=None):
    ids = binding["smoke_ids"]
    archived_objects, archived_instances = table(bundle.archived_objects), table(bundle.archived_instances)
    records = bundle.records(ids)
    analytic = {row["object_id"]: row for row in table(Path(binding["assets"]["analytic_coverage"]["path"]))}
    output.joinpath("examples").mkdir()
    object_rows, instance_rows, reference_rows, graph_rows, coverage, spectral, boundary, timings = ([] for _ in range(8))
    write_csv(output/"failed_records.csv", [], ["object_id", "stage", "error"])
    write_csv(output/"progress.csv", [], ["object_id", "status"])
    loaded, graph_audits = [], {}
    for index, oid in enumerate(ids):
        try:
            start = perf_counter()
            record = read_record(bundle, records, index)
            read_s = perf_counter()-start
            reference = reference_replay(record, bundle, archived_objects, archived_instances, settings)
            if record.object_id != oid:
                raise ValueError("Record order differs from smoke manifest")
            loaded.append((record, reference, read_s, perf_counter()-start))
            object_rows.append(reference[1]); instance_rows.extend(reference[2]); reference_rows.append(reference[5])
        except Exception as exc:
            write_csv(output/"failed_records.csv", [dict(object_id=oid, stage="reference", error=str(exc))])
            raise
    verify_parent(object_rows, instance_rows, archived_objects, archived_instances)
    if (sum(r["nodes"] for r in object_rows) != settings["smoke_nodes"]
            or sum(r["points"] for r in object_rows) != settings["smoke_points"]):
        raise ValueError("Smoke node or point coverage changed")
    write_csv(output/"objects.csv", object_rows); write_csv(output/"instances.csv", instance_rows)
    write_csv(output/"reference_replay.csv", reference_rows)
    write_json(output/"reference_replay.json", dict(status="PASS", ids=ids, inference_calls=0,
               objects=len(ids), instance_rows=len(instance_rows), nodes=settings["smoke_nodes"], points=settings["smoke_points"],
               miou=float(np.mean([r["miou"] for r in object_rows])),
               type_accuracy=sum(r["type_correct"] for r in object_rows)/sum(r["type_points"] for r in object_rows),
               artifacts={key: bound(output/key) for key in ("objects.csv", "instances.csv", "reference_replay.csv")}))
    for record, reference, read_s, ref_s in loaded:
        oid = record.object_id
        try:
            start = perf_counter()
            identity = graph_identity(record, binding, settings)
            path = graph_path(identity, settings)
            reused = path.exists()
            contacts = build_contacts(record.points, record.point2sp, record.counts, settings)
            graph = aggregate_boundary_graph(contacts, record.normals, record.point2sp, record.counts, settings)
            cold_graph_s = perf_counter()-start
            cache_write_s = 0.
            if not reused and previous is None:
                cache_started = perf_counter()
                publish(path, identity, graph)
                cache_write_s = perf_counter()-cache_started
            read_started = perf_counter()
            cached = read(path, identity)
            cache_read_s = perf_counter()-read_started
            if graph_digest(cached) != graph_digest(graph):
                raise ValueError("Cold boundary graph differs from immutable sidecar")
            row = manifest_row(path, identity, cached, reused)
            if previous is not None:
                verify_manifest_row(previous[oid], path, identity, cached)
            if oid in (resumed or {}):
                verify_manifest_row(resumed[oid], path, identity, cached)
            descriptors, warm_descriptors = {}, {}
            errors = {}
            for mode in MODES:
                descriptors[mode] = smoothness_descriptor(graph, record.reference.F, mode, settings)
                warm_descriptors[mode] = smoothness_descriptor(cached, record.reference.F, mode, settings)
                errors[mode] = compare_descriptors(descriptors[mode], warm_descriptors[mode], settings["replay_tolerance"])
            first, second = (descriptors[mode] for mode in MODES)
            np.testing.assert_array_equal(first.active, second.active)
            for key in ("dmax", "s_F", "J"):
                if first.diagnostics[key] != second.diagnostics[key]:
                    raise ValueError(f"Shared spectral context differs: {key}")
            predictions = fixture_audit(record, reference, graph, settings, descriptors)
            warm_preds = fixture_audit(record, reference, cached, settings, warm_descriptors)
            for mode in MODES:
                np.testing.assert_array_equal(predictions[mode].labels, warm_preds[mode].labels)
            # Report only gamma=0 scores. GT diagnostics begin after all predictions.
            measured = perf_counter()-start
            diag_started = perf_counter()
            boundary.extend(boundary_diagnostic(record, contacts, graph))
            audit = graph.audit
            graph_audits[oid] = audit
            coverage.append(dict(object_id=oid, **{k:v for k,v in audit.items() if not isinstance(v, (list, dict))},
                                 active_node_fraction=audit["active_nodes"]/audit["M"], active_point_fraction=audit["active_points"]/audit["N"],
                                 valid_contact_fraction=audit["valid_contacts"]/audit["cross_contacts"] if audit["cross_contacts"] else None,
                                 valid_normal_fraction=audit["valid_normals"]/audit["N"],
                                 e2_valid_nodes=int(analytic[oid]["valid_nodes"]), e2_valid_points=int(analytic[oid]["valid_points"])))
            for mode in MODES:
                d = descriptors[mode]
                spectral.append(dict(object_id=oid, **{k:v for k,v in d.diagnostics.items() if not isinstance(v,dict)},
                                     distance_min=d.diagnostics["active_pair_distance"]["min"], distance_max=d.diagnostics["active_pair_distance"]["max"],
                                     max_gram_error=errors[mode][0], max_distance_error=errors[mode][1],
                                     feature_dtype=predictions[mode].feature_dtype, integration_clusters=len(np.unique(predictions[mode].labels))))
            example = output/"examples"/(oid+".npz")
            save_example(example, record, reference, contacts, graph, descriptors, predictions)
            if previous is not None:
                compare_example(example, Path(previous[oid]["example"]), settings["replay_tolerance"])
            export_s = perf_counter()-diag_started
            graph_rows.append(row)
            timing = dict(object_id=oid, read_s=read_s, reference_total_s=ref_s, **reference[6],
                          **graph.timings, cold_graph_s=cold_graph_s, cache_write_s=cache_write_s,
                          cache_read_s=cache_read_s, cache_reused=reused,
                          cache_bytes=row["bytes"], measured_s=measured, diagnostic_export_s=export_s,
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            for mode in MODES:
                for key, val in {**descriptors[mode].timings, **predictions[mode].timings}.items():
                    timing[f"{mode}_{key}"] = val
                for key, val in {**warm_descriptors[mode].timings, **warm_preds[mode].timings}.items():
                    timing[f"warm_{mode}_{key}"] = val
            cold = ref_s+cold_graph_s+cache_write_s+sum(descriptors[m].timings["spectral_total_s"]+sum(predictions[m].timings.values()) for m in MODES)
            warm = ref_s+cache_read_s+sum(warm_descriptors[m].timings["spectral_total_s"]+sum(warm_preds[m].timings.values()) for m in MODES)
            timing.update(estimated_cold_pipeline_s=cold, estimated_warm_pipeline_s=warm)
            timings.append(timing)
            for name, rows in (("progress", graph_rows), ("coverage", coverage), ("spectral_diagnostics", spectral), ("boundary_diagnostic", boundary), ("timings", timings)):
                write_csv(output/(name+".csv"), rows)
            print(f"{oid}: {graph.nodes} nodes, {audit['E']} edges, {audit['cross_contacts']} contacts; replay PASS", flush=True)
        except Exception as exc:
            write_csv(output/"failed_records.csv", [dict(object_id=oid, stage="graph/spectral", error=str(exc))])
            raise
    write_csv(output/"graph_manifest.csv", graph_rows)
    write_json(output/"graph_audit.json", graph_audits)
    groups = {}
    for group in ("high_match", "low_match", "mixed", "undefined"):
        rows = [r for r in boundary if r["group"] == group]
        groups[group] = dict(edges=len(rows), contacts=sum(r["contacts"] for r in rows),
                             labeled_contacts=sum(r["labeled_contacts"] for r in rows),
                             labeled_valid_normals=sum(r["labeled_valid_normals"] for r in rows),
                             affinity=quantiles([r["affinity"] for r in rows]))
    write_json(output/"edge_statistics.json", dict(groups=groups, edges=len(boundary),
               contacts=sum(r["contacts"] for r in boundary), labeled_contacts=sum(r["labeled_contacts"] for r in boundary),
               valid_normal_contacts=sum(r["valid_normal_contacts"] for r in boundary)))
    plot_start = perf_counter()
    plot_audit(output, boundary, ids)
    timing_summary = {key:dict(total=float(sum(r[key] for r in timings if key in r)), **quantiles([r[key] for r in timings if key in r]))
                      for key in timings[0] if key.endswith("_s")}
    summary = dict(status="PASS", **{k:v for k,v in load_json(output/"reference_replay.json").items() if k not in ("status", "artifacts")},
                   edges=sum(r["E"] for r in coverage), cross_contacts=sum(r["cross_contacts"] for r in coverage),
                   active_nodes=sum(r["active_nodes"] for r in coverage), active_points=sum(r["active_points"] for r in coverage),
                   isolated_nodes=sum(r["isolated_nodes"] for r in coverage), valid_contacts=sum(r["valid_contacts"] for r in coverage),
                   all_invalid_edges=sum(r["all_invalid_edges"] for r in coverage), one_contact_edges=sum(r["one_contact_edges"] for r in coverage),
                   fallback_counts={mode:sum(bool(r["fallback"]) for r in spectral if r["mode"] == mode) for mode in MODES},
                   max_gram_error=max(r["max_gram_error"] for r in spectral), max_distance_error=max(r["max_distance_error"] for r in spectral),
                   cache_bytes=sum(r["bytes"] for r in graph_rows), cache_hits=sum(r["reused"] for r in graph_rows),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, plots_s=perf_counter()-plot_start,
                   N=quantiles([r["N"] for r in coverage]), M=quantiles([r["M"] for r in coverage]),
                   J=quantiles([r["J"] for r in spectral if r["mode"] == "topology"]), E=quantiles([r["E"] for r in coverage]),
                   timings=timing_summary, projected_seconds={str(n):{key:n*timing_summary[key]["total"]/len(ids)
                   for key in ("estimated_cold_pipeline_s", "estimated_warm_pipeline_s")} for n in (100,3999)},
                   selection="NOT RUN", full_validation="NOT RUN", held_out="NOT RUN")
    write_json(output/"summary.json", summary)
    (output/"AUDIT.md").write_text(f"# E3-00 CPU audit\n\nPASS: {len(ids)} reference objects, {summary['points']} original points; "
                                   f"{summary['edges']} boundary edges and {summary['cross_contacts']} distinct cross contacts. "
                                   f"Reference smoke mIoU {summary['miou']:.6%}; both descriptors and cache replay verified. "
                                   "Positive gamma integration was checked without scoring. Selection, full validation and held-out are NOT RUN.\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "audit", "smoke", "replay"))
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.workers != 1 or bool(args.smoke) != (args.stage == "replay")
            or (args.reference and args.stage != "smoke") or (args.resume and args.stage != "smoke")
            or (args.tests and args.stage not in ("smoke", "replay"))):
        parser.error("E3-00 uses one CPU worker; --smoke for replay, --reference/--resume for smoke")
    if args.dry_run:
        print(json.dumps(dict(command=[sys.executable, "-m", "scripts.audit_sp_e3", *sys.argv[1:]], cwd=os.getcwd())))
        return
    settings = config(CONFIG)
    output = run_dir(settings, args.stage)
    try:
        if args.stage == "test":
            run_tests(settings, output)
            return
        start = perf_counter()
        bundle, binding = preflight(settings)
        binding_sha = sha(encoded(binding))
        lock_path = Path(settings["reference_lock"])
        write_json(output/"binding.json", binding)
        (output/"resolved_config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
        shutil.copyfile(settings["selection_protocol"], output/"selection_protocol.yaml")
        manifests = output/"manifests"; manifests.mkdir()
        for name in ("val_manifest", "selection_manifest", "test_manifest_identity"):
            shutil.copyfile(binding["assets"][name]["path"], manifests/(name+".txt"))
        (manifests/"smoke_ids.txt").write_text("\n".join(binding["smoke_ids"])+"\n")
        write_json(output/"provenance.json", dict(**git_provenance(), host=platform.node(), cpu=platform.processor(),
                   python=sys.version, versions=binding["versions"], sources=binding["sources"], command=sys.argv,
                   workers=args.workers, inference_calls=0, preflight_s=perf_counter()-start,
                   threads={key:os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}))
        write_json(output/"reference_inventory.json", binding["evidence"])
        (output/"reference_decision.md").write_text("# Frozen E3 reference\n\n"+"\n".join(
            f"- {row['method']}: {row['miou']:.6%}, {row['reason']}" for row in binding["evidence"])+"\n")
        write_json(output/"graph_schema.json", dict(schema=settings["graph_schema"], datasets=FIELDS,
                   edge_index_shape="[2,E]", other_shapes="[E]", canonical="i<j, unique and lexically ordered"))
        if lock_path.exists():
            check_lock(load_json(lock_path), binding)
        draft = dict(binding=binding, binding_sha256=binding_sha, status="DRAFT", creation=git_provenance())
        if args.stage == "audit":
            atomic_publish(output/"reference_draft.json", draft)
            print(f"Reference draft: {output/'reference_draft.json'}", flush=True)
            return
        test_receipt = verified_tests(settings, args.tests)
        previous, resumed = None, None
        if args.stage == "smoke":
            if args.reference:
                check_lock(load_json(args.reference), binding)
            if args.resume:
                resumed = resume_inventory(args.resume, binding)
        else:
            earlier = load_json(args.smoke)
            if earlier["status"] != "PASS" or earlier["binding_sha256"] != binding_sha:
                raise ValueError("Invalid smoke receipt or binding")
            verify_artifacts(earlier["artifacts"])
            if not lock_path.exists():
                raise ValueError("Canonical reference is missing")
            rows = table(args.smoke.parent/"graph_manifest.csv")
            if [r["object_id"] for r in rows] != binding["smoke_ids"]:
                raise ValueError("Smoke inventory order changed")
            previous = {row["object_id"]: dict(row, example=str(args.smoke.parent/"examples"/(row["object_id"]+".npz"))) for row in rows}
        summary = audit_objects(output, bundle, binding, settings, previous=previous, resumed=resumed)
        if not lock_path.exists():
            atomic_publish(lock_path, dict(binding=binding, binding_sha256=binding_sha, status="PASS", creation=draft["creation"],
                                          reference_replay=bound(output/"reference_replay.json")))
        check_lock(load_json(lock_path), binding)
        receipt = dict(status="PASS", stage=args.stage, binding_sha256=binding_sha, reference=bound(lock_path),
                       tests=test_receipt, summary=summary, artifacts=inventory(output),
                       commands=dict(smoke="bash run_e3.sh smoke --split val", replay="bash run_e3.sh replay --split val --smoke <smoke.json>"))
        receipt_path = output/(args.stage+".json")
        atomic_publish(receipt_path, receipt)
        if args.stage == "replay":
            handoff = dict(status="PASS", experiment="E3-00", split="val", binding_sha256=binding_sha,
                           reference=bound(lock_path), smoke=bound(args.smoke), replay=bound(receipt_path), tests=test_receipt,
                           selection_protocol=binding["assets"]["selection_protocol"], graph_config_hash=binding["graph_config_hash"],
                           graph_manifest=bound(output/"graph_manifest.csv"), graph_cache_root=settings["cache_root"], summary=summary,
                           apis=["utils.sp_boundary_graph.build_contacts", "utils.sp_boundary_graph.aggregate_boundary_graph",
                                 "utils.sp_boundary_graph_cache.read", "utils.sp_boundary_graph_cache.publish",
                                 "utils.sp_boundary_smoothness.smoothness_descriptor", "scripts.evaluate_sp_e3.postprocess_e3",
                                 "scripts.sp_e3_data.read_record"], commands=receipt["commands"], artifacts=inventory(output))
            verify_artifacts(handoff["artifacts"])
            atomic_publish(output/"E3_00_HANDOFF.json", handoff)
            print(f"PASS handoff: {output/'E3_00_HANDOFF.json'}", flush=True)
        print(f"PASS receipt: {receipt_path}", flush=True)
    except Exception as exc:
        write_json(output/"failure.json", dict(status="BLOCKED", stage=args.stage, error=repr(exc)))
        raise


if __name__ == "__main__":
    main()

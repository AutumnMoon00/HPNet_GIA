"""Frozen E3 validation bundle, shared object evaluator, and resumable receipts."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
import math
import multiprocessing as mp
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist

from scripts.audit_sp_e3 import (boundary_diagnostic, graph_identity, graph_path, manifest_row,
                                 verify_manifest_row, write_csv, write_json)
from scripts.e3_00_reference import atomic_publish, bound, check_lock, ids_digest, preflight, verify_artifacts
from scripts.evaluate_sp_e2 import verify_parent
from scripts.evaluate_sp_e3 import postprocess_e3, score_prediction
from scripts.sp_e2_data import config, table
from scripts.sp_e2_validation import load_json
from scripts.sp_e3_data import read_record
from utils.sp_boundary_graph import aggregate_boundary_graph, build_contacts, quantiles
from utils.sp_boundary_graph_cache import graph_digest, publish, read
from utils.sp_boundary_smoothness import smoothness_descriptor
from utils.sp_feature_cache import arrays_sha, encoded, file_sha, sha


CONFIG = Path("configs/e3/e3_01_topology_smoothness.yaml")
COMPANION = Path("configs/e3/e3_02_boundary_normal_smoothness.yaml")
MODES = ("topology", "boundary_normal")
SOURCES = (CONFIG, COMPANION, Path("scripts/sp_e3_validation.py"), Path("scripts/sweep_sp_e3.py"), Path("run_e3_01.sh"))


@dataclass(frozen=True)
class Trial:
    mode: str
    gamma: float
    bandwidth: float

    def __post_init__(self):
        if (self.mode not in (*MODES, "reference") or not math.isfinite(self.gamma)
                or not math.isfinite(self.bandwidth) or self.bandwidth <= 0
                or (self.mode == "reference" and self.gamma != 0)
                or (self.mode in MODES and self.gamma <= 0)):
            raise ValueError("Invalid E3 trial")
        object.__setattr__(self,"gamma",float(self.gamma))
        object.__setattr__(self,"bandwidth",float(self.bandwidth))

    @property
    def id(self):
        return sha(encoded(asdict(self)))[:16]


def trials_for(protocol):
    if (protocol["modes"] != list(MODES) or protocol["gamma"] != [.5, 1.]
            or protocol["bandwidths"] != [.5, .575, .65] or protocol["b0"] != .5
            or protocol["bandwidth_control_gamma"] != 0 or protocol["max_trials"] != 15
            or protocol["tie_tolerance"] != .0005 or not protocol["test_locked"]):
        raise ValueError("Incompatible frozen E3 selection protocol")
    trials = [Trial(mode, gamma, bw) for mode, gamma, bw in product(
        protocol["modes"], protocol["gamma"], protocol["bandwidths"])]
    trials += [Trial("reference", 0., bw) for bw in protocol["bandwidths"]]
    if len({t.id for t in trials}) != 15:
        raise ValueError("Duplicate E3 trial IDs")
    return trials


def select_trials(scores, protocol):
    """Use a single global maximum per mode, with the frozen absolute tie tolerance."""
    if set(scores) != set(trials_for(protocol)) or not all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values()):
        raise ValueError("Selection requires all 15 complete finite trial scores")
    selected = {}
    for mode in (*MODES, "reference"):
        candidates = [t for t in scores if t.mode == mode]
        best = max(scores[t] for t in candidates)
        tied = [t for t in candidates if best-scores[t] <= protocol["tie_tolerance"]]
        ranked = sorted(tied, key=lambda t: (t.gamma, abs(t.bandwidth-protocol["b0"]), t.id))
        winner = ranked[0]
        selected[mode] = dict(trial=asdict(winner), id=winner.id, miou=scores[winner], best_miou=best,
                              tie_candidates=[t.id for t in ranked], tolerance=protocol["tie_tolerance"])
    return selected


def selected_trials(selection, mode="topology"):
    """Exact selected method plus the two unique reference configurations."""
    return list(dict.fromkeys((Trial(**selection["selected"][mode]["trial"]), Trial("reference", 0., .5),
                              Trial(**selection["selected"]["reference"]["trial"]))))


def test_sources():
    return {str(p): file_sha(p) for p in [*SOURCES, *sorted(Path("tests/e3_01").glob("test_*.py"))]}


def test_receipt(path):
    result = load_json(path)
    if result["status"] != "PASS" or result["sources"] != test_sources():
        raise ValueError("E3-01 requires a PASS test receipt for these sources")
    if set(result["checks"]) != {"e3_01", "inherited"} or any(v["exit_code"] for v in result["checks"].values()):
        raise ValueError("Incomplete E3-01 test evidence")
    verify_artifacts({key: value["log"] for key, value in result["checks"].items()})
    return bound(path)


class Validation:
    def __init__(self):
        self.settings = config(CONFIG)
        companion = config(COMPANION)
        differences = {k for k in set(self.settings) | set(companion) if self.settings.get(k) != companion.get(k)}
        if (differences != {"experiment", "run_prefix", "mode"} or self.settings["mode"] != "topology"
                or companion["mode"] != "boundary_normal" or not self.settings["test_locked"]):
            raise ValueError("E3 variant configs differ beyond their fixed identities/modes")
        self.artifacts = {k: bound(self.settings[k], self.settings[k+"_sha256"]) for k in
                          ("handoff", "reference_lock", "audit_config", "selection_protocol")}
        self.audit = config(self.settings["audit_config"])
        self.protocol = config(self.settings["selection_protocol"])
        self.grid = trials_for(self.protocol)
        self.bundle, self.binding = preflight(self.audit)
        self.lock = load_json(self.settings["reference_lock"])
        check_lock(self.lock, self.binding)
        self.handoff = load_json(self.settings["handoff"])
        if (self.lock["status"] != "PASS" or self.handoff["status"] != "PASS" or self.handoff["split"] != "val"
                or self.handoff["binding_sha256"] != self.lock["binding_sha256"]
                or self.handoff["graph_config_hash"] != self.binding["graph_config_hash"]
                or self.handoff["reference"] != self.artifacts["reference_lock"]
                or self.handoff["selection_protocol"] != self.artifacts["selection_protocol"]):
            raise ValueError("E3-00 handoff/reference binding differs")
        verify_artifacts(self.handoff["artifacts"])
        verify_artifacts({k: self.handoff[k] for k in ("smoke", "replay", "tests", "graph_manifest")})
        for key in ("smoke", "replay"):
            receipt = load_json(self.handoff[key]["path"])
            if receipt["status"] != "PASS" or receipt["binding_sha256"] != self.lock["binding_sha256"]:
                raise ValueError("Incomplete E3-00 stage")
            verify_artifacts(receipt["artifacts"])
        previous_tests = load_json(self.handoff["tests"]["path"])
        if previous_tests["status"] != "PASS":
            raise ValueError("E3-00 tests did not pass")
        verify_artifacts({k: v["log"] for k,v in previous_tests["checks"].items()})
        self.val_ids, self.selection_ids = self.bundle.val_ids, self.bundle.selection_ids
        self.smoke_ids = self.binding["smoke_ids"]
        if len(self.val_ids) != 3999 or len(self.selection_ids) != 100 or ids_digest(self.selection_ids) != self.protocol["selection_ids_sha256"]:
            raise ValueError("Unexpected E3 validation manifests")
        self.archived_objects = table(self.bundle.archived_objects)
        self.archived_instances = table(self.bundle.archived_instances)
        self.archive_by_id = {r["object_id"]:r for r in self.archived_objects}
        self.analytic = {r["object_id"]:r for r in table(Path(self.binding["assets"]["analytic_coverage"]["path"]))}
        self.known_graphs = {}
        self.add_graph_inventory(self.handoff["graph_manifest"], self.smoke_ids)
        smoke_diagnostic = self.handoff["artifacts"]["boundary_diagnostic.csv"]
        self.previous_diagnostic = defaultdict(list)
        for row in table(Path(smoke_diagnostic["path"])):
            self.previous_diagnostic[row["object_id"]].append(dict(object_id=row["object_id"],
                **{k:int(row[k]) for k in ("i", "j", "contacts", "valid_normal_contacts", "labeled_contacts", "labeled_valid_normals", "matching_contacts")},
                label_agreement=float(row["label_agreement"]) if row["label_agreement"] else None,
                group=row["group"], affinity=float(row["affinity"])))
        self.common_binding = dict(reference_binding_sha256=self.lock["binding_sha256"], artifacts=self.artifacts,
                                   checkpoint=self.binding["assets"]["checkpoint"], prediction_inventory=self.binding["assets"]["validation_inventory"],
                                   graph_config_hash=self.binding["graph_config_hash"], source_partition_digest=self.binding["source_partition_digest"],
                                   sources={str(p):file_sha(p) for p in SOURCES}, versions=self.binding["versions"],
                                   selection_ids_sha256=ids_digest(self.selection_ids), validation_ids_sha256=ids_digest(self.val_ids),
                                   test_locked=True)

    def add_graph_inventory(self, artifact, ids):
        verify_artifacts(dict(graph_manifest=artifact))
        rows = table(Path(artifact["path"]))
        if [r["object_id"] for r in rows] != ids:
            raise ValueError("Graph inventory is incomplete or unordered")
        for row in rows:
            oid = row["object_id"]
            if row["status"] != "PASS" or row["split"] != "val" or oid not in self.bundle.inventory:
                raise ValueError("Invalid graph inventory row")
            old = self.known_graphs.get(oid)
            if old and any(str(old[k]) != str(row[k]) for k in old if k != "reused"):
                raise ValueError(f"Conflicting graph inventory for {oid}")
            self.known_graphs[oid] = row

    def stage_binding(self, stage, ids, trials, **receipts):
        if len(ids) != len(set(ids)) or not set(ids) <= set(self.val_ids) or not set(trials) <= set(self.grid):
            raise ValueError("Invalid stage IDs or settings")
        if len(trials) != len(set(trials)):
            raise ValueError("Duplicate stage trial")
        return dict(common=self.common_binding, stage=stage, ids=ids, ids_sha256=ids_digest(ids),
                    trials=[asdict(t) for t in trials], receipts=receipts)

    def load_selection(self, path):
        receipt = load_json(path)
        expected = self.stage_binding("sweep", self.selection_ids, self.grid, smoke=receipt["binding"]["receipts"]["smoke"])
        if receipt["status"] != "SELECTED" or receipt["binding"] != expected:
            raise ValueError("Selection reference, IDs or trial budget changed")
        verify_artifacts(receipt["artifacts"])
        verify_artifacts(expected["receipts"])
        scores = {Trial(**v["trial"]):v["miou"] for v in receipt["trials"]}
        if len(receipt["trials"]) != 15 or any(v["id"] != Trial(**v["trial"]).id or v["objects"] != 100 for v in receipt["trials"]):
            raise ValueError("Invalid selection trial inventory")
        if receipt["selected"] != select_trials(scores, self.protocol):
            raise ValueError("Selection winners do not satisfy frozen ranking")
        for value in receipt["trials"]:
            key = f"{value['id']}/summary.json"
            if load_json(receipt["artifacts"][key]["path"]) != value:
                raise ValueError("Selection score differs from its trial summary")
        self.add_graph_inventory(receipt["graph_manifest"], self.selection_ids)
        return receipt


def graph_for_record(validation, record, *, required_cache=False):
    identity = graph_identity(record, validation.binding, validation.audit)
    path = graph_path(identity, validation.audit)
    known = validation.known_graphs.get(record.object_id)
    start = perf_counter()
    reused = path.exists()
    contacts = None
    cold = None
    if reused:
        graph = read(path, identity, known["file_sha256"] if known else None)
        timing = dict(cache_read_s=perf_counter()-start, cache_write_s=0., graph_build_s=0.)
    else:
        if known or required_cache:
            raise ValueError(f"Expected immutable graph missing: {path}")
        contacts = build_contacts(record.points, record.point2sp, record.counts, validation.audit)
        cold = aggregate_boundary_graph(contacts, record.normals, record.point2sp, record.counts, validation.audit)
        built = perf_counter()
        graph = publish(path, identity, cold)
        timing = dict(cache_read_s=0., cache_write_s=perf_counter()-built, graph_build_s=built-start, **cold.timings)
    if known:
        verify_manifest_row(known, path, identity, graph)
    row = manifest_row(path, identity, graph, reused)
    return graph, row, contacts, cold, timing


def evaluate_record(validation, record, trials, *, smoke=False, diagnostic=False, required_cache=False):
    """Read/build the graph once, compute each requested spectrum once, and score trials."""
    graph, graph_row, contacts, cold, timing = graph_for_record(validation, record, required_cache=required_cache)
    modes = sorted({t.mode for t in trials if t.gamma > 0})
    descriptors = {mode: smoothness_descriptor(graph, record.reference.F, mode, validation.audit) for mode in modes}
    if len(descriptors) == 2:
        a,b = (descriptors[mode] for mode in MODES)
        np.testing.assert_array_equal(a.active,b.active)
        if any(a.diagnostics[k] != b.diagnostics[k] for k in ("J","dmax","s_F")):
            raise ValueError("E3 paired spectral context differs")
    result, score_cache = {}, {}
    raw_hash = arrays_sha(dict(raw=record.reference.raw_types))
    feature_hash = arrays_sha(dict(F=record.reference.F))
    if smoke:
        examples = Path(validation.handoff["replay"]["path"]).parent/"examples"
        expected = np.load(examples/(record.object_id+".npz"))
        np.testing.assert_array_equal(record.reference.F,expected["F"])
        np.testing.assert_array_equal(record.reference.raw_types,expected["raw_types"])
        for mode, desc in descriptors.items():
            np.testing.assert_array_equal(desc.active,expected[f"active_{mode}"])
            np.testing.assert_allclose(desc.eigenvalues,expected[f"eigenvalues_{mode}"],atol=1e-6,rtol=1e-6)
            u = desc.Us if desc.Us is not None else np.empty((len(record.counts),0))
            np.testing.assert_allclose(u@u.T,expected[f"gram_{mode}"],atol=1e-6,rtol=1e-6)
    else:
        expected = None
    try:
        for trial in trials:
            desc = descriptors.get(trial.mode)
            prediction = postprocess_e3(record.reference, graph if trial.gamma else None,
                                        trial.mode if trial.gamma else "topology", trial.gamma, trial.bandwidth,
                                        descriptor=desc)
            np.testing.assert_array_equal(prediction.raw_types,record.reference.raw_types)
            labels = prediction.labels.astype(np.int64,copy=False)
            digest = sha(labels.astype("<i8").tobytes())
            if labels.shape != (len(record.counts),):
                raise ValueError("Incomplete E3 node labels")
            if smoke:
                key = f"labels_{trial.mode}" if trial.gamma else "reference_labels"
                np.testing.assert_array_equal(labels,expected[key])
            score_reused = digest in score_cache
            if smoke and trial.gamma:
                row, instances, score_timing = None, [], {}
            else:
                if not score_reused:
                    row, instances, _, _, score_timing = score_prediction(record,prediction)
                    archive = validation.archive_by_id[record.object_id]
                    if any(row[k] != int(archive[k]) for k in ("type_correct","type_points","gt_instances")):
                        raise ValueError("Archived raw type or GT counts differ")
                    row["ceiling"] = float(record.sample["raw_hits"].sum()/record.counts.sum())
                    score_cache[digest] = row, instances, score_timing
                row, instances, score_timing = score_cache[digest]
                analytic=validation.analytic[record.object_id]
                row = dict(row,trial_id=trial.id,**asdict(trial),feature_dtype=prediction.feature_dtype,
                           fallback=prediction.fallback,active_nodes=int(desc.active.sum()) if desc is not None else None,
                           active_points=int(record.counts[desc.active].sum()) if desc is not None else None,
                           e2_valid_points=int(analytic["valid_points"]),e2_valid_nodes=int(analytic["valid_nodes"]),
                           e2_all_spline=analytic["all_spline"]=="True",
                           graph_sha256=graph_row["graph_sha256"],prediction_sha256=record.prediction_row["payload_sha256"],
                           feature_sha256=feature_hash,raw_type_sha256=raw_hash,score_reused=score_reused,
                           **prediction.timings,**({k:0. for k in score_timing} if score_reused else score_timing))
            result[trial.id] = dict(trial=asdict(trial),labels=labels.tolist(),partition_sha256=digest,row=row,
                                    instances=instances,active=desc.active.tolist() if desc is not None else None,
                                    fallback=prediction.fallback,timings=prediction.timings)
    finally:
        if expected is not None:
            expected.close()
    diagnostic_rows = []
    diagnostic_start = perf_counter()
    diagnostic_rebuild = False
    if diagnostic:
        if record.object_id in validation.previous_diagnostic and record.object_id in validation.known_graphs:
            diagnostic_rows = validation.previous_diagnostic[record.object_id]
        else:
            # On cache hits reconstruct raw pairs only for this post-prediction diagnostic.
            if contacts is None:
                diagnostic_rebuild = True
                contacts = build_contacts(record.points,record.point2sp,record.counts,validation.audit)
                cold = aggregate_boundary_graph(contacts,record.normals,record.point2sp,record.counts,validation.audit)
                if graph_digest(cold) != graph_digest(graph):
                    raise ValueError("Diagnostic contacts disagree with cached graph")
            diagnostic_rows = boundary_diagnostic(record,contacts,cold)
        if len(diagnostic_rows) != len(graph.contact_count):
            raise ValueError("Incomplete labeled-contact diagnostic")
    timing.update(diagnostic_s=perf_counter()-diagnostic_start,diagnostic_rebuild=diagnostic_rebuild)
    timing["spectral"] = {mode:d.timings for mode,d in descriptors.items()}
    return dict(graph=graph_row,graph_audit=graph.audit,descriptors={mode:d.diagnostics for mode,d in descriptors.items()},
                trials=result,boundary=diagnostic_rows,timing=timing,feature_sha256=feature_hash,raw_type_sha256=raw_hash,
                prediction_sha256=record.prediction_row["payload_sha256"],analytic=validation.analytic[record.object_id])


def verify_object_payload(payload, binding, index, validation, record=None):
    oid = binding["ids"][index]
    if (payload["binding_sha256"] != sha(encoded(binding)) or payload["index"] != index or payload["object_id"] != oid
            or payload["status"] != "PASS" or payload["prediction_sha256"] != validation.bundle.inventory[oid]["payload_sha256"]):
        raise ValueError(f"Incompatible object receipt: {oid}")
    verify_graph = payload["graph"]
    bound(verify_graph["path"],verify_graph["file_sha256"])
    if record is not None:
        identity = graph_identity(record,validation.binding,validation.audit)
        path = graph_path(identity,validation.audit)
        graph = read(path,identity,verify_graph["file_sha256"])
        verify_manifest_row(verify_graph,path,identity,graph)
        if (payload["feature_sha256"] != arrays_sha(dict(F=record.reference.F))
                or payload["raw_type_sha256"] != arrays_sha(dict(raw=record.reference.raw_types))):
            raise ValueError(f"Changed frozen feature on resume: {oid}")
    requested = [Trial(**t) for t in binding["trials"]]
    if set(payload["trials"]) != {t.id for t in requested}:
        raise ValueError(f"Incomplete trial receipt: {oid}")
    m = int(verify_graph["M"])
    for trial in requested:
        result = payload["trials"][trial.id]
        labels = np.asarray(result["labels"],dtype=np.int64)
        if result["trial"] != asdict(trial) or labels.shape != (m,) or sha(labels.astype("<i8").tobytes()) != result["partition_sha256"]:
            raise ValueError(f"Changed partition or trial receipt: {oid}")
        if trial.gamma and len(result["active"]) != m:
            raise ValueError(f"Incomplete active mask: {oid}")
        row = result["row"]
        if binding["stage"] == "smoke" and trial.gamma:
            if row is not None or result["instances"]:
                raise ValueError("Smoke positive-gamma score was recorded")
        elif (row["object_id"] != oid or row["trial_id"] != trial.id or row["partition_sha256"] != result["partition_sha256"]
              or row["nodes"] != m or row["points"] != int(verify_graph["N"]) or len(result["instances"]) != row["gt_instances"]):
            raise ValueError(f"Incomplete scored object: {oid}")


def read_object_receipt(path):
    value = load_json(path)
    payload = value["payload"]
    if sha(encoded(payload)) != value["payload_sha256"]:
        raise ValueError(f"Corrupt object receipt: {path}")
    return payload


def resume_receipts(folder, binding, validation):
    folder = Path(folder)
    if load_json(folder/"binding.json") != binding:
        raise ValueError("Resume source, trial or manifest binding differs")
    expected = {oid:i for i,oid in enumerate(binding["ids"])}
    progress_path = folder/"progress.csv"
    saved = table(progress_path) if progress_path.exists() else []
    indexed = {row["object_id"]:row for row in saved}
    if len(indexed) != len(saved) or not set(indexed) <= set(expected):
        raise ValueError("Invalid prior progress inventory")
    rows = {}
    for path in (folder/"object_receipts").glob("*.json"):
        payload = read_object_receipt(path)
        oid = payload["object_id"]
        if oid not in expected or oid in rows or path.stem != oid:
            raise ValueError("Unexpected or duplicated resume object")
        if oid in indexed:
            if indexed[oid]["index"] != str(expected[oid]) or indexed[oid]["status"] != "PASS":
                raise ValueError("Changed prior completion row")
            bound(path,indexed[oid]["sha256"])
        verify_object_payload(payload,binding,expected[oid],validation)
        rows[oid] = path
    return rows


_worker = None


def _init_worker(validation, binding, output, resumed):
    global _worker
    _worker = (validation,binding,output,resumed,validation.bundle.records(binding["ids"]))


def _one(index):
    validation,binding,output,resumed,records = _worker
    oid = binding["ids"][index]
    try:
        start = perf_counter()
        record = read_record(validation.bundle,records,index)
        read_s = perf_counter()-start
        if record.object_id != oid:
            raise ValueError("Worker record order changed")
        if oid in resumed:
            payload = read_object_receipt(resumed[oid])
            verify_object_payload(payload,binding,index,validation,record)
            resumed_object = True
        else:
            payload = evaluate_record(validation,record,[Trial(**t) for t in binding["trials"]],
                                      smoke=binding["stage"] == "smoke", diagnostic=binding["stage"] == "sweep",
                                      required_cache=binding["stage"] in ("smoke","replay"))
            payload.update(status="PASS",object_id=oid,index=index,binding_sha256=sha(encoded(binding)),
                           read_s=read_s,wall_s=perf_counter()-start,worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            resumed_object = False
        path = output/"object_receipts"/(oid+".json")
        atomic_publish(path,dict(payload=payload,payload_sha256=sha(encoded(payload))))
        return dict(object_id=oid,index=index,status="PASS",path=str(path),sha256=file_sha(path),resumed=resumed_object,
                    worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception as exc:
        return dict(object_id=oid,index=index,status="FAIL",error=repr(exc))


def evaluate_stage(validation,binding,output,workers,resume=None):
    """Run ordered object tasks and preserve auditable completion even after an error."""
    start = perf_counter()
    ids = binding["ids"]
    output.joinpath("object_receipts").mkdir()
    resumed = resume_receipts(resume,binding,validation) if resume else {}
    progress, failures = [], []
    write_csv(output/"progress.csv",[],["object_id","index","status","path","sha256","resumed","worker_rss_kib"])
    write_csv(output/"failed_records.csv",[],["object_id","index","status","error"])
    def consume(iterator):
        for result in iterator:
            (progress if result["status"] == "PASS" else failures).append(result)
            count = len(progress)+len(failures)
            if count % 25 == 0 or count == len(ids) or result["status"] == "FAIL":
                write_csv(output/"progress.csv",progress)
                write_csv(output/"failed_records.csv",failures,["object_id","index","status","error"])
                print(f"{count}/{len(ids)} objects, {len(failures)} failed",flush=True)
    args = (validation,binding,output,resumed)
    try:
        if workers == 1:
            _init_worker(*args)
            consume(map(_one,range(len(ids))))
        else:
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork"),initializer=_init_worker,initargs=args) as executor:
                consume(executor.map(_one,range(len(ids)),chunksize=1))
    except Exception as exc:
        completed={row["object_id"] for row in progress+failures}
        failures.extend(dict(object_id=oid,index=index,status="INCOMPLETE",error=repr(exc)) for index,oid in enumerate(ids) if oid not in completed)
        write_csv(output/"progress.csv",progress,["object_id","index","status","path","sha256","resumed","worker_rss_kib"])
        write_csv(output/"failed_records.csv",failures,["object_id","index","status","error"])
        raise
    if failures or [r["object_id"] for r in progress] != ids:
        raise ValueError(f"Incomplete E3 stage: {len(progress)}/{len(ids)} objects; see failed_records.csv")
    payloads = []
    for index,row in enumerate(progress):
        bound(row["path"],row["sha256"])
        payload = read_object_receipt(row["path"])
        verify_object_payload(payload,binding,index,validation)
        payloads.append(payload)
    return payloads,dict(wall_s=perf_counter()-start,workers=workers,objects=len(ids),resumed_objects=len(resumed),
                         peak_worker_rss_kib=max(r["worker_rss_kib"] for r in progress),
                         parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def summarize_rows(rows,instances):
    values = [r["miou"] for r in rows if r["miou"] is not None]
    if not values:
        raise ValueError("No scored objects")
    strata = {}
    for group in ("type_id","support_bin"):
        by = defaultdict(list)
        for row in instances:
            by[str(row[group])].append(row)
        strata[group] = {key:dict(count=len(items),miou=float(np.mean([r["iou"] for r in items])),
                                  recall=float(np.mean([r["recalled"] for r in items]))) for key,items in by.items()}
    coverage_groups=defaultdict(list)
    for row in rows:
        fraction=row["e2_valid_points"]/row["points"]
        name="zero" if fraction==0 else "under_25pct" if fraction<.25 else "25_to_75pct" if fraction<.75 else "75pct_or_more"
        coverage_groups[name].append(row)
        if row["e2_all_spline"]:
            coverage_groups["all_spline"].append(row)
    coverage_strata={name:dict(objects=len(items),miou=float(np.mean(scores)) if scores else None)
                     for name,items in coverage_groups.items() for scores in [[r["miou"] for r in items if r["miou"] is not None]]}
    return dict(objects=len(rows),scored_objects=len(values),empty_gt=len(rows)-len(values),miou=float(np.mean(values)),
                type_accuracy=(sum(r["type_correct"] for r in rows)/sum(r["type_points"] for r in rows)
                               if sum(r["type_points"] for r in rows) else None),
                type_points=sum(r["type_points"] for r in rows),nodes=sum(r["nodes"] for r in rows),points=sum(r["points"] for r in rows),
                instances=len(instances),graph_active_nodes=sum(r["active_nodes"] or 0 for r in rows),
                graph_active_points=sum(r["active_points"] or 0 for r in rows),fallback_counts=dict(Counter(r["fallback"] for r in rows)),
                strata=strata,e2_coverage_strata=coverage_strata,mean_clusters=float(np.mean([r["predicted_clusters"] for r in rows])),
                mean_gt_instances=float(np.mean([r["gt_instances"] for r in rows])),
                splits=sum(r["splits"] for r in rows),merges=sum(r["merges"] for r in rows),
                unmatched_gt=sum(r["unmatched_gt"] for r in rows),surplus_clusters=sum(r["surplus_clusters"] for r in rows))


def aggregate_stage(validation,binding,payloads,output,resources):
    ids = binding["ids"]
    trials = [Trial(**t) for t in binding["trials"]]
    if [p["object_id"] for p in payloads] != ids:
        raise ValueError("Missing or reordered stage object")
    write_csv(output/"graph_manifest.csv",[p["graph"] for p in payloads])
    coverage, spectra, timings, boundary = [],[],[],[]
    for p in payloads:
        oid = p["object_id"]
        audit = p["graph_audit"]
        coverage.append(dict(object_id=oid,**{k:v for k,v in audit.items() if not isinstance(v,(list,dict))},
                             e2_valid_nodes=int(p["analytic"]["valid_nodes"]),e2_valid_points=int(p["analytic"]["valid_points"])))
        spectra.extend(dict(object_id=oid,**{k:v for k,v in d.items() if not isinstance(v,dict)},
                            pair_distance_min=d["active_pair_distance"]["min"],pair_distance_max=d["active_pair_distance"]["max"])
                       for d in p["descriptors"].values())
        timing = dict(object_id=oid,read_s=p["read_s"],wall_s=p["wall_s"],worker_rss_kib=p["worker_rss_kib"],
                      **{k:v for k,v in p["timing"].items() if k != "spectral"})
        for mode,values in p["timing"]["spectral"].items():
            timing.update({f"{mode}_{k}":v for k,v in values.items()})
        timings.append(timing)
        boundary.extend(p["boundary"])
    write_csv(output/"coverage.csv",coverage); write_csv(output/"spectral_diagnostics.csv",spectra); write_csv(output/"timings.csv",timings)
    if binding["stage"] == "sweep":
        write_csv(output/"boundary_diagnostic.csv",boundary)
        groups={}
        for group in ("high_match","low_match","mixed","undefined"):
            rows=[r for r in boundary if r["group"]==group]
            groups[group]=dict(edges=len(rows),contacts=sum(r["contacts"] for r in rows),labeled_contacts=sum(r["labeled_contacts"] for r in rows),
                               labeled_valid_normals=sum(r["labeled_valid_normals"] for r in rows),affinity=quantiles([r["affinity"] for r in rows]))
        write_json(output/"boundary_summary.json",groups)
    timing_summary = {key: dict(total=float(sum(r[key] for r in timings if key in r)),**quantiles([r[key] for r in timings if key in r]))
                      for key in dict.fromkeys(k for r in timings for k in r) if key.endswith("_s")}
    write_json(output/"resources.json",dict(**resources,cache_hits=sum(p["graph"]["reused"] for p in payloads),
                cache_bytes=sum(p["graph"]["bytes"] for p in payloads),timings=timing_summary,inference_calls=0))
    summaries = {}
    for trial in trials:
        folder = output/trial.id; folder.mkdir()
        items = [p["trials"][trial.id] for p in payloads]
        write_json(folder/"partitions.json",{oid:item["labels"] for oid,item in zip(ids,items)})
        write_json(folder/"active_masks.json",{oid:item["active"] for oid,item in zip(ids,items)})
        if binding["stage"] == "smoke" and trial.gamma:
            write_json(folder/"summary.json",dict(trial=asdict(trial),id=trial.id,status="INTEGRATION_PASS",objects=len(ids)))
            continue
        rows = [item["row"] for item in items]; instances = [r for item in items for r in item["instances"]]
        if trial.mode == "reference" and trial.bandwidth == validation.protocol["b0"]:
            verify_parent(rows,instances,validation.archived_objects,validation.archived_instances)
            for row in rows:
                archive=validation.archive_by_id[row["object_id"]]
                if any(row[k] != int(archive[k]) for k in ("gt_instances","predicted_clusters","splits","merges")):
                    raise ValueError("Reference control metric parity differs")
        summary = dict(trial=asdict(trial),id=trial.id,**summarize_rows(rows,instances))
        summary["trial_timing"]={key:dict(total=float(sum(r[key] for r in rows)),**quantiles([r[key] for r in rows])) for key in
                                 ("fusion_s","clustering_s","expansion_s","scoring_s")}
        write_csv(folder/"objects.csv",rows); write_csv(folder/"instances.csv",instances); write_json(folder/"summary.json",summary)
        summaries[trial] = summary
    return summaries

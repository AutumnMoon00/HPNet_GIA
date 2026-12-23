import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.complete_sp_e3 import decide_method
from scripts.e3_heldout import evaluate_object, read_test_record, roster, test_graph_identity
from scripts.sp_e2_data import config
from utils.sp_e2_prediction_cache import WIDTHS
from utils.sp_feature_cache import arrays_sha, encoded, file_sha
from utils.sp_primitive_geometry import geometry_types


class CompletionTests(unittest.TestCase):
    def test_decision_is_validation_only_and_ties_prefer_reference(self):
        self.assertEqual(decide_method(dict(reference=.644,topology=.500,boundary_normal=.423)),"reference")
        self.assertEqual(decide_method(dict(reference=.6,topology=.6,boundary_normal=.6)),"reference")
        self.assertEqual(decide_method(dict(reference=.5,topology=.6,boundary_normal=.6)),"topology")
        with self.assertRaises(ValueError): decide_method(dict(reference=.6,topology=.5))

    def test_deduplicated_locked_roster(self):
        selection=dict(selected={"reference":dict(trial=dict(mode="reference",gamma=0.,bandwidth=.5)),
                                "topology":dict(trial=dict(mode="topology",gamma=.5,bandwidth=.65)),
                                "boundary_normal":dict(trial=dict(mode="boundary_normal",gamma=.5,bandwidth=.65))})
        self.assertEqual([t.mode for t in roster(selection)],["reference","topology","boundary_normal"])
        selection["selected"]["reference"]["trial"]["bandwidth"]=.575
        self.assertEqual(len(roster(selection)),4)

    def test_synthetic_test_cache_and_common_graph_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.npz"
            points=np.arange(18,dtype=float).reshape(6,3)
            membership=np.repeat(np.arange(3),2)
            counts=np.bincount(membership)
            normals=np.tile([0.,0.,1.],(6,1))
            identity=dict(object_id="fixture",split="test",points=6,nodes=3,source="synthetic",prepared="synthetic",original="synthetic",
                          mapping_sha256="mapping",geometry_sha256="geometry")
            arrays={key:np.zeros((3,width),dtype=np.float32) for key,width in WIDTHS.items()}
            arrays["embedding"][:,0]=[0.,.1,2.]
            arrays["type_logits"][np.arange(3),[9,1,2]]=1
            arrays["pred_type_raw"]=arrays["type_logits"].argmax(axis=1)
            arrays["pred_type_geom"]=geometry_types(arrays["pred_type_raw"])
            np.savez(path,identity=np.array(encoded(identity).decode()),payload_sha256=np.array(arrays_sha(arrays)),**arrays)
            inventory=[dict(object_id="fixture",split="test",N="6",M="3",path=str(path),sha256=file_sha(path),payload_sha256=arrays_sha(arrays))]
            audit=config("configs/e3/e3_00_boundary_graph_audit.yaml"); audit["cache_root"]=tmp
            test=SimpleNamespace(lock=dict(producer={},source_partition_digest="test-frozen"),ids=["fixture"],inventory=inventory,
                                 binding=dict(source_partition_digest="validation",graph_config_hash="graph"),audit=audit,
                                 archive_by_id={"fixture":dict(type_points="6",type_correct="6",gt_instances="2")},
                                 analytic={"fixture":dict(valid_points="4",valid_nodes="2",spline_nodes="1")},
                                 trials=roster(dict(selected={"reference":dict(trial=dict(mode="reference",gamma=0.,bandwidth=.5)),
                                 "topology":dict(trial=dict(mode="topology",gamma=.5,bandwidth=.65)),
                                 "boundary_normal":dict(trial=dict(mode="boundary_normal",gamma=.5,bandwidth=.65))})))
            sample=dict(point2sp=membership,sp_size=counts,orig_instance_gt=np.array([0,0,0,0,1,1]),orig_type_gt=arrays["pred_type_raw"][membership])
            members=dict(points=points,unit_normals=normals,point2sp=membership,counts=counts)
            records=SimpleNamespace(dataset=SimpleNamespace(split="test"))
            with patch("scripts.e3_heldout.object_record",return_value=({},members,identity,sample)):
                record=read_test_record(test,records,0)
                self.assertIs(record.reference.F,record.reference.H_ref)
                graph_id=test_graph_identity(test,record)
                self.assertEqual(graph_id["split"],"test"); self.assertEqual(graph_id["source_partition_digest"],"test-frozen")
                cold=evaluate_object(test,record); warm=evaluate_object(test,record)
                self.assertFalse(cold["graph"]["reused"]); self.assertTrue(warm["graph"]["reused"])
                self.assertEqual(cold["graph"]["graph_sha256"],warm["graph"]["graph_sha256"])
                for trial in test.trials:
                    a,b=cold["results"][trial.id],warm["results"][trial.id]
                    self.assertEqual(a["labels"],b["labels"]); self.assertEqual(a["row"]["type_correct"],6)
                    self.assertEqual(a["row"]["points"],6)
                inventory[0]["sha256"]="changed"
                with self.assertRaises(ValueError): read_test_record(test,records,0)
                records.dataset.split="val"
                with self.assertRaises(ValueError): read_test_record(test,records,0)

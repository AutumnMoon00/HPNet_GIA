import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.audit_sp_e3 import write_json
from scripts.sp_e3_data import read_record
from scripts.sp_e3_validation import (Trial, Validation, aggregate_stage, evaluate_record, evaluate_stage,
                                      graph_for_record, resume_receipts, select_trials, selected_trials)
from scripts.sweep_sp_e3 import check_same_object
from utils.sp_boundary_graph import aggregate_boundary_graph, build_contacts
from utils.sp_boundary_smoothness import smoothness_descriptor


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validation=Validation()

    def test_locked_sources_and_graph_reuse(self):
        v=self.validation; oid=v.smoke_ids[0]; record=read_record(v.bundle,v.bundle.records([oid]),0)
        with patch("scripts.sp_e3_validation.build_contacts",side_effect=AssertionError("unexpected cache rebuild")), \
             patch("scripts.sp_e3_validation.smoothness_descriptor",wraps=smoothness_descriptor) as spectral:
            result=evaluate_record(v,record,v.grid,diagnostic=True)
            self.assertEqual(spectral.call_count,2)
        self.assertTrue(result["graph"]["reused"])
        self.assertEqual(len(result["trials"]),15)
        self.assertEqual(len(result["boundary"]),result["graph"]["E"])
        self.assertEqual({r["row"]["type_correct"] for r in result["trials"].values()},{int(v.archive_by_id[oid]["type_correct"])})

    def test_topology_ignores_angles_and_labels(self):
        v=self.validation; oid=v.smoke_ids[1]; record=read_record(v.bundle,v.bundle.records([oid]),0)
        contacts=build_contacts(record.points,record.point2sp,record.counts,v.audit)
        original=aggregate_boundary_graph(contacts,record.normals,record.point2sp,record.counts,v.audit)
        altered=aggregate_boundary_graph(contacts,np.tile([0,0,1.],(len(record.points),1)),record.point2sp,record.counts,v.audit)
        np.testing.assert_array_equal(original.adjacency("topology"),altered.adjacency("topology"))
        a=smoothness_descriptor(original,record.reference.F,"topology",v.audit)
        b=smoothness_descriptor(altered,record.reference.F,"topology",v.audit)
        np.testing.assert_array_equal(a.Us,b.Us)

    def test_reduced_stage_replay_and_resume(self):
        v=self.validation; ids=v.smoke_ids[:2]
        binding=v.stage_binding("sweep",ids,v.grid)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); first=root/"first"; first.mkdir(); write_json(first/"binding.json",binding)
            a,resources=evaluate_stage(v,binding,first,1)
            summaries=aggregate_stage(v,binding,a,first,resources)
            selected=select_trials({t:r["miou"] for t,r in summaries.items()},v.protocol)
            self.assertEqual(len(selected),3)
            second=root/"second"; second.mkdir(); write_json(second/"binding.json",binding)
            b,_=evaluate_stage(v,binding,second,2)
            for one,two in zip(a,b): check_same_object(one,two)
            # Interrupt one object; the complete object is reused in the new run.
            (first/"object_receipts"/(ids[1]+".json")).unlink()
            self.assertEqual(list(resume_receipts(first,binding,v)),[ids[0]])
            third=root/"third"; third.mkdir()
            c,resources=evaluate_stage(v,binding,third,1,first)
            self.assertEqual(resources["resumed_objects"],1)
            for one,two in zip(a,c): check_same_object(one,two)
            path=first/"object_receipts"/(ids[0]+".json")
            value=json.loads(path.read_text()); value["payload"]["feature_sha256"]="corrupted"; write_json(path,value)
            with self.assertRaises(ValueError): resume_receipts(first,binding,v)
            with self.assertRaises(ValueError): resume_receipts(first,dict(binding,ids=list(reversed(ids))),v)
            full_trials=selected_trials(dict(selected=selected))
            self.assertIn(Trial("reference",0.,.5),full_trials)

    def test_cli_guards_and_dry_run(self):
        for args in (["sweep","--split","test","--dry-run"],["evaluate","--split","val","--dry-run"],
                     ["smoke","--split","val","--selection","bad.json","--dry-run"]):
            r=subprocess.run(["bash","run_e3_01.sh",*args],capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)
        r=subprocess.run(["bash","run_e3_01.sh","sweep","--split","val","--dry-run"],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr); self.assertIn("--cpus-per-task",r.stdout); self.assertNotIn("--gres",r.stdout)

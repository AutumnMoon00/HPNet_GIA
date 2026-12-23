import unittest

from scripts.sp_e2_data import config
from scripts.sp_e3_validation import Trial, select_trials, selected_trials, trials_for


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.protocol=config("configs/e3/selection_protocol.yaml")
        self.trials=trials_for(self.protocol)

    def test_exact_grid_and_id_stability(self):
        self.assertEqual(len(self.trials),15)
        self.assertEqual(len({t.id for t in self.trials}),15)
        self.assertEqual([sum(t.mode==mode for t in self.trials) for mode in ("topology","boundary_normal","reference")],[6,6,3])
        self.assertEqual(Trial("reference",0,.5).id,Trial("reference",0.,.5).id)
        for args in (("topology",0,.5),("reference",1,.5),("unknown",.5,.5),("topology",.5,float("nan")),("topology",-.5,.5)):
            with self.assertRaises(ValueError): Trial(*args)
        with self.assertRaises(ValueError): trials_for(dict(self.protocol,bandwidths=[.5,.575,.7]))

    def test_global_best_tie_and_independent_winners(self):
        scores={t:.5 for t in self.trials}
        best=Trial("topology",1.,.65); lower=Trial("topology",.5,.65); chained=Trial("topology",.5,.5)
        scores.update({best:.7000,lower:.6996,chained:.6992,Trial("boundary_normal",1.,.575):.8,
                       Trial("reference",0.,.575):.71,Trial("reference",0.,.5):.7098})
        result=select_trials(scores,self.protocol)
        self.assertEqual(result["topology"]["trial"],dict(mode="topology",gamma=.5,bandwidth=.65))
        self.assertNotIn(chained.id,result["topology"]["tie_candidates"])
        self.assertEqual(result["boundary_normal"]["id"],Trial("boundary_normal",1.,.575).id)
        self.assertEqual(result["reference"]["id"],Trial("reference",0.,.5).id)
        self.assertEqual(len(selected_trials(dict(selected=result))),2)
        scores[Trial("reference",0.,.65)]=.9
        self.assertEqual(len(selected_trials(dict(selected=select_trials(scores,self.protocol)))),3)

    def test_reject_incomplete_nonfinite_selection(self):
        scores={t:.6 for t in self.trials}; scores.pop(self.trials[0])
        with self.assertRaises(ValueError): select_trials(scores,self.protocol)
        scores[self.trials[0]]=float("nan")
        with self.assertRaises(ValueError): select_trials(scores,self.protocol)

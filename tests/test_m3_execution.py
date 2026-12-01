"""Synthetic execution tests, not real medical model results."""
import unittest
from medtrust.routing.calibration import StageCalibration
from medtrust.routing.experiment import run_sample
from medtrust.data.partitions import assert_disjoint


class M3ExecutionTests(unittest.TestCase):
    def fixture(self):
        class Sampler:
            def __init__(self): self.ids=[]
            def prepare(self): pass
            def generate(self, requests):
                self.ids += [r.candidate_id for r in requests]
                return {r.candidate_id: {'text': r.candidate_id, 'logprobs': [-1.0]} for r in requests}
        class NLI:
            def __init__(self): self.calls=0
            def check_implication(self, a, b): self.calls+=1; return 2
        def cluster(texts, nli, **kwargs):
            for a in texts:
                for b in texts:
                    if a != b: nli.check_implication(a,b)
            return [0]*len(texts)
        return Sampler(), NLI(), cluster

    def test_early_accept_has_only_three_candidates(self):
        sampler,nli,cluster=self.fixture()
        c=StageCalibration(1,1.0,'locked',30,.1,risk_knots=(0.0,),error_frequencies=(0.1,))
        result=run_sample('image','q',sampler,cluster,nli,condition='R2',fingerprint='locked',calibrations={1:c})
        self.assertEqual(sampler.ids,['p0','o0','o1'])
        self.assertEqual(result['final_action'],'accept')

    def test_cached_and_uncached_routes_and_candidates_match(self):
        c={i:StageCalibration(i,None,'locked',0,1.0,risk_knots=(0.0,),error_frequencies=(.5,)) for i in (1,2,3)}
        records=[]; calls=[]
        for condition in ('R0','R1'):
            sampler,nli,cluster=self.fixture()
            r=run_sample('image','q',sampler,cluster,nli,condition=condition,fingerprint='locked',calibrations=c)
            records.append(r); calls.append(nli.calls)
        for key in ('candidates','final_action','raw_risk','final_stage'):
            self.assertEqual(records[0][key],records[1][key])
        self.assertLess(calls[1],calls[0])
        self.assertEqual(len(records[1]['candidates']),21)

    def test_no_calibration_cannot_be_performance_run(self):
        sampler,nli,cluster=self.fixture()
        with self.assertRaises(ValueError):
            run_sample('image','q',sampler,cluster,nli,condition='R0',fingerprint='locked')

    def test_partition_overlap_is_rejected(self):
        m={'samples':[{'image_rgb_sha256':'same'}]}
        with self.assertRaises(ValueError): assert_disjoint(m,m)

    def test_fixed_baseline_requires_preserved_scorer(self):
        sampler,nli,cluster=self.fixture()
        with self.assertRaises(ValueError):
            run_sample('image','q',sampler,cluster,nli,condition='B0',fingerprint='locked')

    def test_r2_full_budget_abstains_without_any_accepted_cutoff(self):
        sampler,nli,cluster=self.fixture()
        c={i:StageCalibration(i,None,'locked',0,1.0) for i in (1,2,3)}
        r=run_sample('image','q',sampler,cluster,nli,condition='R2',fingerprint='locked',calibrations=c)
        self.assertEqual(r['final_action'],'abstain')
        self.assertFalse(r['accepted'])
        self.assertEqual(len(sampler.ids),21)

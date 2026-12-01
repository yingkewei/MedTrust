"""CPU contracts, synthetic NLI fixtures; not medical performance results."""
import unittest
from pathlib import Path
from medtrust.routing.cache import DirectedNLICache,MissingRelation
from medtrust.routing.ledger import CandidateLedger
from medtrust.routing.scoring import stage_features
from medtrust.routing.calibration import fit_cutoff,route
from medtrust.upstream.vase import VaseSource
from medtrust.routing.evaluation import evaluate_risks


class RAVASETests(unittest.TestCase):
    def test_cache_direction_fingerprint_and_conflict(self):
        cache=DirectedNLICache('modelA')
        from medtrust.routing.cache import text_hash
        cache.add_hashes(text_hash('a'),text_hash('b'),2)
        self.assertEqual(cache.check_implication('a','b'),2)
        with self.assertRaises(MissingRelation): cache.check_implication('b','a')
        with self.assertRaises(MissingRelation): DirectedNLICache('modelB').check_implication('a','b')
        with self.assertRaises(ValueError): cache.add_hashes(text_hash('a'),text_hash('b'),0)

    def test_original_overwrite_and_cache_equivalence(self):
        root=Path(__file__).resolve().parents[1]/'external/VASE'
        if not root.exists(): self.skipTest('Pinned source snapshot absent')
        cluster=VaseSource(root).cluster_function()
        class Oracle:
            def check_implication(self,a,b,**kw):
                return 2 if frozenset((a,b)) in [frozenset(('a','c')),frozenset(('b','c')),frozenset(('b','d'))] else 1
        oracle=Oracle(); cache=DirectedNLICache('fixture',oracle)
        self.assertEqual(cluster(list('abcd'),oracle),[0,1,1,1])
        self.assertEqual(cluster(list('abcd'),cache),[0,1,1,1])
        forwards=cache.forward_calls
        self.assertEqual(cluster(list('abcd'),cache),[0,1,1,1])
        self.assertEqual(cache.forward_calls,forwards)

    def test_ledger_never_regenerates_and_orders_by_group(self):
        ledger=CandidateLedger('fixture')
        all_requests=[]
        for n,m in ((2,0),(5,5),(10,10)):
            new=ledger.advance(n,m); all_requests.extend(new)
            self.assertEqual(ledger.advance(n,m),[])
            for r in new: ledger.complete(r.candidate_id,{'text':r.candidate_id})
        self.assertEqual(len({r.seed for r in all_requests}),21)
        self.assertEqual([r.candidate_id for r,_ in ledger.view(10,10)],['p0']+[f'o{i}' for i in range(10)]+[f'v{i}' for i in range(10)])
        with self.assertRaises(ValueError): ledger.complete('p0',{})

    def test_stage_features_and_no_vase_without_perturbation(self):
        f=stage_features([0,0,1],[[-1],[-1]],[])
        self.assertAlmostEqual(f['SE'],0.6931471805599453)
        self.assertEqual(f['support'],0.5)
        self.assertIsNone(f['VASE'])
        with self.assertRaises(ValueError): stage_features([0,0],[[]],[])

    def test_calibration_rejects_test_and_fails_closed(self):
        with self.assertRaises(ValueError): fit_cutoff([],stage=1,fingerprint='x',source_split='test')
        self.assertEqual(route(1,0,None,'x'),'escalate')
        self.assertEqual(route(3,0,None,'x'),'abstain')
        calibration=fit_cutoff([{'risk':0.1,'error':0}]*30,stage=1,fingerprint='x',source_split='validation')
        self.assertEqual(route(1,0.1,calibration,'x'),'accept')
        with self.assertRaises(ValueError): route(2,0.1,calibration,'x')

    def test_metrics_and_empty_acceptance(self):
        records=[{'sample_id':str(i),'risk':risk,'error':error} for i,(risk,error) in enumerate(((.9,1),(.8,0),(.2,1),(.1,0)))]
        result=evaluate_risks(records,[])
        self.assertAlmostEqual(result['auroc'],.75)
        self.assertAlmostEqual(result['auprc_average_precision'],5/6)
        self.assertAlmostEqual(result['aurc_discrete_mean'],1/3)
        self.assertIsNone(result['accepted_error_rate'])

    def test_calibration_is_monotone_and_invalid_rows_fail(self):
        calibration=fit_cutoff([{'risk':.1,'error':1},{'risk':.2,'error':0}],stage=1,fingerprint='x',source_split='validation')
        self.assertEqual(calibration.calibrated_risk(.1),.5)
        self.assertEqual(calibration.calibrated_risk(.2),.5)
        with self.assertRaises(ValueError): fit_cutoff([{'risk':float('nan'),'error':0}],stage=1,fingerprint='x',source_split='validation')

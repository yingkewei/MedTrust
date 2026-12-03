"""Synthetic CPU contracts only; these are not real GPU acceptance evidence."""
import math
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from medtrust.routing.cache import DirectedNLICache, MissingRelation
from medtrust.routing.scoring import stage_features
from research.m5_1.replay import candidate_ids,score_subset,pair_quality
from research.m3_1.v2 import SamplingPlan
from research.m5_1.online import run,plan_for
from research.m5_1.routing import BudgetRule,harmonize,calibrate_validation
from research.m5_1.uncertainty import compact_metrics
from research.m5_1.replay import ranking


class LowBudgetTests(unittest.TestCase):
    def test_f3_se_degenerate_but_vase_depends_on_partition(self):
        values=[stage_features(ids,[[-.2]],[[-.8]]) for ids in ([0,0,0],[0,0,1],[0,1,0],[0,1,1],[0,1,2])]
        self.assertTrue(all(f['SE']==0 and f['normalized_SE']==0 for f in values))
        # Mirroring original/perturbed singletons permutes the amplified vector.
        self.assertEqual(len({round(f['VASE'],12) for f in values}),4)
        self.assertAlmostEqual(values[0]['VASE'],0)
        self.assertAlmostEqual(values[3]['VASE'],-sum(p*math.log(p) for p in (1/(1+math.e),math.e/(1+math.e))))

    def test_subset_calls_cluster_in_original_order_without_saved_ids(self):
        pool={c:dict(text=c,logprobs=[-.2],token_ids=[1]) for c in candidate_ids(21)}
        r=dict(question='Q',candidates=pool,stages=[dict(semantic_ids=[99]*21)])
        seen=[]
        def cluster(texts,relation,strict_entailment):
            seen.append(texts)
            self.assertFalse(strict_entailment)
            return [0,0,1]
        f=score_subset(r,3,cluster,None)
        self.assertEqual(seen,[['Q p0','Q o0','Q v0']])
        self.assertEqual(f['semantic_ids'],[0,0,1])

    def test_missing_directed_relation_not_filled_from_reverse(self):
        cache=DirectedNLICache('model:fp32')
        from medtrust.routing.cache import text_hash
        cache.add_hashes(text_hash('a'),text_hash('b'),2)
        self.assertEqual(cache.check_implication('a','b'),2)
        with self.assertRaises(MissingRelation):cache.check_implication('b','a')
        self.assertEqual(cache.forward_calls,0)

    def test_matched_chunks_share_ids_seeds_without_regeneration(self):
        for n in (2,3):
            plan=SamplingPlan('synthetic',42,stages=((n,n),(5,5),(10,10)))
            first=plan.pending(n,n)
            done={cid for ch in first for cid in ch.candidate_ids}
            tail=plan.pending(5,5,done)
            self.assertFalse(done & {cid for ch in tail for cid in ch.candidate_ids})
            self.assertEqual(done | {cid for ch in tail for cid in ch.candidate_ids},set(candidate_ids(11)))
            fixed=plan.pending(5,5)
            self.assertEqual({ch.sampling_key:ch.actual_seed for ch in first+tail},
                             {ch.sampling_key:ch.actual_seed for ch in fixed})

    def test_pair_quality_has_correct_orientation_and_ties(self):
        self.assertEqual(pair_quality(dict(raw_risk=2,error_proxy=1),dict(raw_risk=1,error_proxy=0)),1)
        self.assertEqual(pair_quality(dict(raw_risk=1,error_proxy=0),dict(raw_risk=2,error_proxy=1)),1)
        self.assertEqual(pair_quality(dict(raw_risk=1,error_proxy=1),dict(raw_risk=1,error_proxy=0)),.5)

    def test_online_stopping_and_acceptance_are_separate(self):
        class Fake:
            def __init__(self):self.done=set();self.calls=0
            def prepare(self):pass
            def generate_chunks(self,chunks):
                result={}
                for ch in chunks:
                    for cid in ch.candidate_ids:
                        if cid in self.done:raise AssertionError('regenerated')
                        self.done.add(cid);result[cid]=dict(text=cid,logprobs=[-.2])
                    self.calls+=1
                return result
            def telemetry(self):return dict(calls=self.calls)
        def cluster(texts,*args,**kwargs):return [0]*len(texts)
        for force,count,calls in [('stop',5,3),('continue',11,5)]:
            sampler=Fake()
            result=run('synthetic','Q',sampler,cluster,None,seed=42,initial=5,
                       force=force,simulated=True)
            self.assertEqual(result['generated_candidates'],count)
            self.assertEqual(result['telemetry']['calls'],calls)
            self.assertEqual(result['answer_action'],'unverified')
            self.assertIsNone(result['acceptance_threshold'])

    def test_rule_uses_current_features_only(self):
        rule=BudgetRule(5,'support','ge',.5,{str(s):1. for s in (42,20261201,20261202)})
        self.assertTrue(rule.stop(dict(budget=5,support=1.),42))
        self.assertFalse(rule.stop(dict(budget=5,support=float('nan')),42))
        with self.assertRaises(ValueError):rule.stop(dict(budget=11,support=1.),42)
        self.assertEqual(harmonize(1,[0,1,1,2]),.5)
        self.assertEqual(harmonize(-1,[0,1]),0.)
        self.assertEqual(harmonize(3,[0,1]),1.)

    def test_real_flag_cannot_be_attached_to_fake_sampler(self):
        with self.assertRaises(ValueError):run('s','q',object(),None,None,seed=42,simulated=False)

    def test_bootstrap_metric_reducer_agrees_on_tied_scores(self):
        values=[(0,0),(0,1),(1,1),(2,0),(2,1)]
        a=compact_metrics(values)
        b=ranking([dict(sample_id=str(i),raw_risk=x,error_proxy=e) for i,(x,e) in enumerate(values)])
        self.assertAlmostEqual(a['auroc'],b['auroc'])
        self.assertAlmostEqual(a['ap'],b['auprc_average_precision'])
        self.assertAlmostEqual(a['aurc'],b['aurc_tie_expected'])

    def test_calibration_rejects_development_or_repeated_images(self):
        with self.assertRaises(ValueError):calibrate_validation([dict(cohort='development',seed=42,sample_id='s')],42,'p')
        row=dict(cohort='validation',seed=42,sample_id='s')
        with self.assertRaises(ValueError):calibrate_validation([row,row],42,'p')


if __name__=='__main__':unittest.main()

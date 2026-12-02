"""Synthetic CPU boundary tests; no model evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
from research.m3_1.runtime import validate_config, descriptor, execution_identity, load_calibration, inside
from research.m3_1.calibration import fit_policy
from research.m3_1.engine import check_fixed_equivalence, simple_compute_decision


class RuntimeTests(unittest.TestCase):
    def setUp(self): self.config = json.loads((ROOT/'configs/m3_1_v2.json').read_text())

    def test_locked_profile_rejects_model_precision_batch_target_drift(self):
        validate_config(self.config)
        for kind in ('model','precision','batch','target'):
            bad = copy.deepcopy(self.config)
            if kind == 'model': bad['models']['medgemma'] = 'a'*40
            if kind == 'precision': bad['models']['precision'][0] = 'int4'
            if kind == 'batch': bad['auxiliary_batch_size'] = 10
            if kind == 'target': bad['answer_policy']['max_error_proxy'] = .4
            with self.assertRaises(ValueError): validate_config(bad)

    def test_policy_binding_survives_split_change_but_not_method_or_seed(self):
        kwargs = dict(freeze_sha='a'*64,manifest_sha='b'*64,split='development',seed=42,
                      descriptor=descriptor('F21C',{}),sample_ids=['image1'],role='development_validation_research')
        fp, execution = execution_identity(self.config, **kwargs)
        other, val = execution_identity(self.config, **{**kwargs,'manifest_sha':'c'*64,'split':'validation','sample_ids':['v1']})
        self.assertNotEqual(fp, other)
        self.assertEqual(execution['policy_fingerprint'], val['policy_fingerprint'])
        for change in ({'seed':20261201}, {'descriptor':descriptor('D2C_FORCE11',{})},
                       {'descriptor':descriptor('D2NC',{'simple':dict(risk_max=.5,support_min=1.,logprob_min=-1.)})}):
            _, altered = execution_identity(self.config, **{**kwargs,**change})
            self.assertNotEqual(execution['policy_fingerprint'], altered['policy_fingerprint'])
        with self.assertRaises(ValueError): execution_identity(self.config, **{**kwargs,'split':'internal_test'})

    def test_fixed_score_tolerance_is_a_failure_not_silent_replacement(self):
        f = dict(SE=.4,VASE=.7,support=.8)
        self.assertLess(check_fixed_equivalence(f,dict(SE=.4,VASE=.7000002,RadFlag=.8))['VASE'],1e-6)
        with self.assertRaises(ValueError): check_fixed_equivalence(f,dict(SE=.4,VASE=.8,RadFlag=.8))

    def test_simple_rule_is_budget_only_and_validated(self):
        f = dict(raw_risk=.3,support=1.,mean_token_logprob=-.2)
        rule = dict(risk_max=.5,support_min=.8,logprob_min=-1.)
        self.assertEqual(simple_compute_decision(f,rule),'stop_simple_budget_rule')
        self.assertEqual(simple_compute_decision({**f,'raw_risk':2},rule),'continue_simple_budget_rule')
        with self.assertRaises(ValueError): simple_compute_decision(f,{**rule,'support_min':2})

    def test_calibration_none_is_preserved_and_wrong_policy_rejected(self):
        rows = [dict(sample_id=str(i),seed=42,split='validation',stop_count=11,raw_risk=i/30,error=int(i>=12)) for i in range(30)]
        fitted = fit_policy(rows,policy_fingerprint='policy',validation_manifest_sha256='a'*64)
        self.assertIsNone(fitted['stages']['11']['raw_accept_threshold'])
        self.assertIsNone(fitted['stages']['21'])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'cal.json';p.write_text(json.dumps(fitted))
            self.assertIsNone(load_calibration(p,expected_fingerprint='policy',validation_manifest_sha='a'*64,stop_stage=21))
            with self.assertRaises(ValueError): load_calibration(p,expected_fingerprint='wrong',validation_manifest_sha='a'*64,stop_stage=11)
        with self.assertRaises(ValueError): fit_policy(rows+[rows[0]],policy_fingerprint='p',validation_manifest_sha256='a'*64)
        with self.assertRaises(ValueError): fit_policy(rows,policy_fingerprint='p',validation_manifest_sha256='a'*64,max_error=.3)

    def test_path_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(inside(root/'child',root),root/'child')
            with self.assertRaises(ValueError): inside(root.parent,root)

    def test_green_reuse_requires_same_reference_image_and_exact_text(self):
        from research.m3_1.green_reuse import signature
        original=signature('image','q','reference','answer')
        for args in [('other','q','reference','answer'),('image','q','other','answer'),
                     ('image','q','reference','answer ')]:
            self.assertNotEqual(original,signature(*args))

    def test_gpu_binding_and_auxiliary_cache_paths(self):
        import os
        from unittest.mock import patch
        from research.m3_1.runtime import validate_gpu_selectors,configure_v2_runtime
        first='GPU-11111111-1111-1111-1111-111111111111';second='GPU-22222222-2222-2222-2222-222222222222'
        self.assertEqual(validate_gpu_selectors(first+','+second),[first,second])
        with self.assertRaises(ValueError):validate_gpu_selectors('2,5')
        with self.assertRaises(ValueError):validate_gpu_selectors(first+','+first)
        # A mapping substitute avoids clearing/restoring Windows' native empty
        # GIT_CONFIG_VALUE_* environment entries used by the host sandbox.
        with tempfile.TemporaryDirectory() as tmp,patch.object(os,'environ',dict(os.environ)):
            paths=configure_v2_runtime(Path(tmp))
            self.assertTrue(all(Path(p).is_relative_to(Path(tmp)) for p in paths.values()))

    def test_policy_fingerprint_tracks_runtime_not_report_helpers(self):
        from unittest.mock import patch
        from research.m3_1.v2 import experiment_fingerprint
        kwargs=dict(data_freeze_sha256='a'*64,active_seed=42)
        original=experiment_fingerprint(self.config,**kwargs);read=Path.read_bytes
        with patch.object(Path,'read_bytes',lambda p:read(p)+(b'\n#synthetic report change' if p.name=='study.py' else b'')):
            self.assertEqual(original,experiment_fingerprint(self.config,**kwargs))
        with patch.object(Path,'read_bytes',lambda p:read(p)+(b'\n#synthetic runtime change' if p.name=='engine.py' else b'')):
            self.assertNotEqual(original,experiment_fingerprint(self.config,**kwargs))

    def test_forced_routes_and_noprobe_keep_answer_unverified(self):
        from research.m3_1.engine import run_sample
        from research.m3_1.v2 import SamplingPlan
        class SyntheticSampler:
            def prepare(self):pass
            def generate_chunks(self,chunks):
                return {cid:dict(text='synthetic',logprobs=[-.1]) for c in chunks for cid in c.candidate_ids}
            def telemetry(self):return dict(simulated=True)
        def cluster(strings,*args,**kwargs):return [0]*len(strings)
        for forced in (11,21):
            result=run_sample('x','q',SyntheticSampler(),cluster,None,plan=SamplingPlan('x',1),
                              fingerprint='synthetic',simulated=True,force_budget=forced)
            self.assertEqual(result['generated_candidates'],forced)
            self.assertEqual(result['answer_action'],'unverified')
            self.assertTrue(result['forced_engineering_path'])
        result=run_sample('x','q',SyntheticSampler(),cluster,None,plan=SamplingPlan('x',1),
            fingerprint='synthetic',simulated=True,probe_enabled=False,
            simple_rule=dict(risk_max=.5,support_min=.8,logprob_min=-1.))
        self.assertEqual(result['generated_candidates'],11)
        self.assertEqual(result['probes'],[])
        self.assertEqual(result['answer_action'],'unverified')


if __name__ == '__main__': unittest.main()

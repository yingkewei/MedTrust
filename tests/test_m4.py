"""Synthetic CPU contract tests. No fake model result is used for acceptance."""
import copy,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.m4.contracts import present,validate_request,validate_manifest
from research.m4.freeze import is_open,choose_group


class M4ContractTests(unittest.TestCase):
    def setUp(self):
        self.request=dict(image_base64='eA==',question=' What is visible? ',method='F21C',strict=True,seed=42,research_only=True)
        self.raw=dict(simulated=False,condition='F21C',primary_answer='SYNTHETIC_ANSWER_SECRET',candidates={'p0':{'text':'SYNTHETIC_ANSWER_SECRET'}},
            stages=[dict(SE=.2,VASE=.4,support=.8,candidate_count=21,budget_action='stop_fixed_budget',partition={'p0':0})],
            generated_candidates=21,elapsed_ms=1,nli_actual_calls=1,answer_action='refuse',calibrated_risk=.5,
            telemetry=dict(completed_generate_calls=5,peak_allocated_mib=1,generation_calls=[{'text':'SYNTHETIC_ANSWER_SECRET'}]))
    def test_strict_refusal_redacts_every_answer_and_nested_raw_trace(self):
        result=present(self.raw,True,{})
        self.assertNotIn('SYNTHETIC_ANSWER_SECRET',json.dumps(result));self.assertIsNone(result['final_answer']);self.assertEqual(result['candidates'],[])
    def test_research_candidate_never_becomes_final(self):
        result=present(self.raw,False,{})
        self.assertEqual(result['candidate_answer'],'SYNTHETIC_ANSWER_SECRET');self.assertIsNone(result['final_answer']);self.assertEqual(result['answer_status'],'unverified_candidate')
    def test_no_map_is_unverified_and_strict_refuses(self):
        self.raw['answer_action']='unverified';self.raw['calibrated_risk']=None
        self.assertEqual(present(self.raw,True,{})['answer_status'],'refused')
    def test_unavailable_signals_remain_none_not_zero(self):
        self.raw['stages']=[]
        self.assertEqual(present(self.raw,False,{})['raw_signals'],dict(SE=None,VASE=None,RadFlag=None))
    def test_nonfinite_risk_is_error(self):
        self.raw['stages'][0]['VASE']=float('nan')
        with self.assertRaises(ValueError):present(self.raw,False,{})
    def test_request_rejects_references_and_seed_drift(self):
        for fields in ({'reference_answer':'secret'},{'seed':43},{'seed':42.0},{'strict':'yes'},{'method':'V3'},{'research_only':False},{'question':''}):
            with self.assertRaises(ValueError):validate_request(dict(self.request,**fields))
        self.assertEqual(validate_request(self.request)['question'],self.request['question'])
    def test_eligibility_exact_upstream_including_whitespace_behavior(self):
        self.assertFalse(is_open('YES'));self.assertFalse(is_open('No'));self.assertTrue(is_open('yes '));self.assertTrue(is_open('mass'))
    def test_group_rep_selected_only_after_eligibility(self):
        group=dict(images=['a','b'],conservatively_quarantined=False)
        self.assertEqual(choose_group(group,{'b':[(9,{}),(3,{})]})[:2],('b',3))
        group['conservatively_quarantined']=True;self.assertIsNone(choose_group(group,{'b':[(3,{})]}))
    def test_online_manifest_rejects_labels_and_duplicate_groups(self):
        r=dict(sample_id='a',image_group='g',test_row=1,image_path='images/a.img',question='q',image_rgb_sha256='a'*64,image_bytes_sha256='b'*64)
        m=dict(schema='medtrust.m4.official_inputs.v1',split='official_test_confirmatory',frozen=True,dataset_revision='fixed',samples=[r])
        validate_manifest(m)
        for bad in (dict(m,references=[]),dict(m,samples=[dict(r,reference_answer='secret')]),dict(m,samples=[r,r])):
            with self.assertRaises(ValueError):validate_manifest(bad)

    def test_published_validation_maps_bind_without_private_data(self):
        from research.m3_1.runtime import descriptor,load_calibration,sha
        from research.m3_1.v2 import experiment_fingerprint
        context=json.loads((ROOT/'configs/m4_calibration_context.json').read_text())
        config=json.loads((ROOT/'configs/m3_1_v2.json').read_text())
        protocol=json.loads((ROOT/'configs/m4_protocol.json').read_text())
        self.assertFalse(context['official_test_labels_used'])
        self.assertEqual(context['max_error_proxy'],.2)
        for method,expected_hash in context['files'].items():
            artifact=ROOT/'configs/m4_calibration_seed42'/(method+'.json')
            self.assertEqual(sha(artifact),expected_hash)
            spec=descriptor(method,{'probe':protocol['probe_rule'],'simple':protocol['simple_rule']})
            fingerprint=experiment_fingerprint({**config,'policy':spec},data_freeze_sha256=context['legacy_data_freeze_sha256'],active_seed=42)
            for stage in (11,21):
                mapping=load_calibration(artifact,expected_fingerprint=fingerprint,
                    validation_manifest_sha=context['validation_manifest_sha256'],stop_stage=stage)
                if mapping is not None:self.assertIsNone(mapping['raw_accept_threshold'])

    def test_history_never_displays_unsealed_or_mismatched_metrics(self):
        import tempfile
        from research.m4.history import confirmation_summary
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);run=root/'outputs/m4/confirmation-r01';run.mkdir(parents=True)
            (run/'metrics.json').write_text(json.dumps(dict(status='passed',simulated=False)),encoding='utf-8')
            self.assertEqual(confirmation_summary(root)[1],[])
            (run/'review.json').write_text(json.dumps(dict(status='passed',frozen_metrics_sha256='0'*64)),encoding='utf-8')
            self.assertEqual(confirmation_summary(root)[1],[])


if __name__=='__main__':unittest.main()

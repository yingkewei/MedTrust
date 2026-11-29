import json
import math
import unittest
from dataclasses import asdict

from medtrust.schemas import Candidate, GenerationBatch, GenerationConfig, RiskSignal


class ContractTests(unittest.TestCase):
    def test_missing_risk_stays_null(self):
        signal = RiskSignal('vase', None, 'higher_is_risk', 'unavailable', 'not-run')
        self.assertIsNone(json.loads(json.dumps(asdict(signal)))['raw_score'])

    def test_available_score_requires_finite_number(self):
        for score in (None, math.nan, math.inf, True):
            with self.subTest(score=score), self.assertRaises(ValueError):
                RiskSignal('vase', score, 'higher_is_risk', 'ok', 'test')

    def test_unavailable_score_cannot_masquerade_as_zero(self):
        with self.assertRaises(ValueError):
            RiskSignal('se', 0.0, 'higher_is_risk', 'error', 'test')

    def test_score_direction_and_status_are_validated(self):
        for field in ({'direction': 'probability'}, {'status': 'unknown'}):
            values = dict(name='se', raw_score=0.2, direction='higher_is_risk', status='ok', method_version='test')
            values.update(field)
            with self.assertRaises(ValueError):
                RiskSignal(**values)

    def test_generation_config_rejects_invalid_budget_and_seed(self):
        for values in ({'num_candidates': 0}, {'num_candidates': True}, {'max_new_tokens': -1}, {'seed': -1}, {'seed': 1.5}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                GenerationConfig(**values)

    def test_sampling_requires_positive_temperature(self):
        for values in ({'temperature': 0}, {'temperature': math.nan}, {'top_p': 0}, {'top_p': 1.1}):
            with self.assertRaises(ValueError):
                GenerationConfig(**values)
        self.assertEqual(GenerationConfig(do_sample=False, temperature=0).temperature, 0)

    def test_candidate_records_explicit_simulation(self):
        candidate = Candidate('synthetic test text', 42, 1.5, simulated=True)
        self.assertTrue(asdict(candidate)['simulated'])
        for values in ({'generation_ms': -1}, {'generation_ms': math.inf}, {'text': ''}, {'token_logprobs': (math.nan,)}):
            fields = dict(text='synthetic', seed=42, generation_ms=1, simulated=True)
            fields.update(values)
            with self.assertRaises(ValueError):
                Candidate(**fields)

    def test_batch_keeps_call_count_separate_from_candidate_count(self):
        candidates = tuple(Candidate('synthetic', i, 1, simulated=True) for i in range(3))
        batch = GenerationBatch(candidates, num_model_calls=1, elapsed_ms=3, model_id='test-only', model_revision='fixture', simulated=True)
        self.assertEqual(batch.num_generated, 3)
        self.assertEqual(batch.num_model_calls, 1)

    def test_batch_json_preserves_generated_and_call_counts(self):
        batch = GenerationBatch((Candidate('synthetic', 42, 1, simulated=True),),
                                1, 1, 'test-only', 'fixture', True)
        payload = json.loads(json.dumps(batch.to_dict(), allow_nan=False))
        self.assertEqual(payload['num_generated'], 1)
        self.assertEqual(payload['num_model_calls'], 1)
        self.assertTrue(payload['simulated'])

    def test_mixed_or_unversioned_results_rejected(self):
        candidate = Candidate('synthetic', 42, 1, simulated=True)
        values = dict(candidates=(candidate,), num_model_calls=1, elapsed_ms=1, model_id='test-only', model_revision='fixture', simulated=True)
        for change in ({'simulated': False}, {'model_revision': ''}, {'num_model_calls': 0}, {'elapsed_ms': -1}, {'candidates': ()}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                GenerationBatch(**(values | change))


if __name__ == '__main__':
    unittest.main()

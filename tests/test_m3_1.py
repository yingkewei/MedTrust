"""Synthetic CPU fixtures only; no model quality/speed evidence."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src'))
from research.m3_1.v2 import (SamplingPlan, StabilityRule, compute_decision, answer_decision,
                              aligned_change, js_divergence, experiment_fingerprint)


class V2Tests(unittest.TestCase):
    def test_sampling_reuses_identical_batch5_chunks_and_primary_across_stops(self):
        plan = SamplingPlan('image', 123)
        first = plan.pending(5, 5)
        done = {k for c in first for k in c.candidate_ids}
        rest = plan.pending(10, 10, done)
        self.assertEqual(len(first), 3)
        self.assertEqual(len(rest), 2)
        self.assertEqual(set(first+rest), set(plan.pending(10, 10)))
        self.assertEqual(sum(c.count for c in first+rest), 21)
        self.assertEqual(len({c.actual_seed for c in first+rest}), 5)
        second = SamplingPlan('image', 124)
        self.assertTrue(all(a.actual_seed != b.actual_seed for a, b in zip(plan.chunks, second.chunks)))
        self.assertEqual(plan.chunks[0], SamplingPlan('image', 123, batch=1).chunks[0])
        self.assertEqual(SamplingPlan('image', 123, batch=1).chunks[11].perturbation_seeds[0],
                         plan.chunks[3].perturbation_seeds[0])

    def test_partial_chunk_and_unknown_boundary_fail(self):
        plan = SamplingPlan('image', 0)
        with self.assertRaises(ValueError): plan.pending(5, 5, ['o0'])
        with self.assertRaises(ValueError): plan.pending(2, 0)
        with self.assertRaises(ValueError): plan.pending(5, 5, ['v8'])
        with self.assertRaises(ValueError): SamplingPlan('x', 1, stages=((5, 5), (4, 10)))

    def test_v1_shape_has_different_profile_but_no_duplicate_candidates(self):
        plan = SamplingPlan('image', 42, stages=((2, 0), (5, 5), (10, 10)))
        completed = set()
        for n, m in plan.stages:
            fresh = plan.pending(n, m, completed)
            for chunk in fresh:
                self.assertFalse(completed.intersection(chunk.candidate_ids))
                completed.update(chunk.candidate_ids)
        self.assertEqual(len(completed), 21)
        self.assertNotEqual(plan.chunks, SamplingPlan('image', 42).chunks)

    def test_stop_is_independent_of_acceptance(self):
        rule = StabilityRule(.02, .02, .05, .2, .1)
        signals = {k: 0. for k in rule.__dataclass_fields__}
        self.assertEqual(compute_decision(signals, rule), 'stop_stable')
        self.assertEqual(answer_decision(.01, None, fingerprint='f', stop_stage=11)['answer_action'], 'unverified')
        artifact = dict(fingerprint='f', source_split='validation', stop_stage=11, frozen=True,
                        risk_knots=[0., 1.], error_frequencies=[.3, .8], raw_accept_threshold=None)
        self.assertEqual(answer_decision(.01, artifact, fingerprint='f', stop_stage=11)['answer_action'], 'refuse')
        self.assertEqual(compute_decision({}, rule), 'continue_missing_signal')
        self.assertEqual(compute_decision({}, None), 'continue_unfrozen_rule')
        self.assertEqual(compute_decision({}, rule, final_stage=True), 'stop_max_budget')
        with self.assertRaises(ValueError): answer_decision(.01, artifact, fingerprint='other', stop_stage=11)
        with self.assertRaises(ValueError): answer_decision(.01, artifact, fingerprint='f', stop_stage=21)
        with self.assertRaises(ValueError): StabilityRule(-.1, 0, 0, 0, 0)

    def test_alignment_invariant_to_numeric_id_permutation_and_exposes_split(self):
        previous = {'o0': [-1.], 'o1': [-1.]}
        current = {**previous, 'o2': [-1.]}
        old = {'o0': 0, 'o1': 0}
        a = aligned_change(previous, current, old, dict(o0=8, o1=8, o2=8))
        self.assertAlmostEqual(a['js'], 0.)
        self.assertEqual(a['old_pair_flips'], 0)
        b = aligned_change(previous, current, old, dict(o0=8, o1=9, o2=9))
        self.assertEqual(b['old_pair_flips'], 1)
        self.assertGreater(b['js'], 0)
        self.assertAlmostEqual(b['js'], aligned_change(previous, current, old, dict(o0=2, o1=1, o2=1))['js'])
        self.assertAlmostEqual(js_divergence({0: 1.}, {1: 1.}), __import__('math').log(2))
        with self.assertRaises(ValueError): js_divergence({0: -.1, 1: 1.1}, {0: 1.})

    def test_fingerprint_binds_seed_stage_chunk_sampler_and_policy(self):
        config = json.loads((ROOT/'configs/m3_1_v2.json').read_text())
        fp = experiment_fingerprint(config, data_freeze_sha256='a'*64)
        self.assertNotEqual(fp, experiment_fingerprint(config, data_freeze_sha256='a'*64, protocol_sha256='b'*64))
        self.assertNotEqual(experiment_fingerprint(config, data_freeze_sha256='a'*64, active_seed=42),
                            experiment_fingerprint(config, data_freeze_sha256='a'*64, active_seed=20261201))
        for key, value in [('seeds', [7]), ('auxiliary_batch_size', 1),
                           ('generation_stages', [[2, 0], [5, 5], [10, 10]]),
                           ('budget_rule', {'js_original': .02}), ('feature_probe', [3, 3])]:
            changed = copy.deepcopy(config); changed[key] = value
            self.assertNotEqual(fp, experiment_fingerprint(changed, data_freeze_sha256='a'*64))

    def test_chunk_sampler_uses_planned_seed_and_real_adapter_interface(self):
        from research.m3_1.sampler import generation_arguments
        chunk = SamplingPlan('i', 7).chunks[1]
        config, args = generation_arguments(chunk)
        self.assertEqual(config.seed, chunk.config_seed)
        self.assertEqual(config.num_candidates, 5)
        self.assertEqual(args['batch_size'], 5)
        self.assertEqual(args['sampling_key'], chunk.sampling_key)
        self.assertEqual(args['score_mode'], 'stream')

    def test_replay_unknown_nli_cannot_be_imputed(self):
        from medtrust.routing.cache import DirectedNLICache, MissingRelation
        with self.assertRaises(MissingRelation):
            DirectedNLICache('actual-revision').check_implication('a', 'b')

    def test_engine_stops_compute_but_refuses_and_never_regenerates(self):
        from research.m3_1.engine import run_sample
        from medtrust.upstream.vase import VaseSource
        if not (ROOT/'external/VASE').exists(): self.skipTest('Pinned upstream snapshot not installed')
        cluster = VaseSource(ROOT/'external/VASE').cluster_function()

        class NLI:
            def __init__(self): self.calls = 0
            def check_implication(self, a, b, **kwargs):
                self.calls += 1
                return 2 if a == b else 0

        class Sampler:
            def __init__(self): self.ids = set()
            def prepare(self): pass
            def generate_chunks(self, chunks):
                result = {}
                for chunk in chunks:
                    for cid in chunk.candidate_ids:
                        if cid in self.ids: raise AssertionError('regenerated')
                        self.ids.add(cid); result[cid] = dict(text='same answer', logprobs=[-.1])
                return result
            def telemetry(self): return dict(synthetic_fixture=True)

        artifact = dict(fingerprint='f', source_split='validation', stop_stage=11, frozen=True,
                        risk_knots=[0.], error_frequencies=[.4], raw_accept_threshold=None)
        result = run_sample('i', 'question', Sampler(), cluster, NLI(), plan=SamplingPlan('i', 1),
                            fingerprint='f', simulated=True, rule=StabilityRule(0, 0, 0, 0, 0),
                            calibrations={11: artifact})
        self.assertEqual(result['generated_candidates'], 11)
        self.assertEqual(result['answer_action'], 'refuse')
        self.assertEqual(result['stages'][0]['budget_action'], 'stop_stable')
        outcomes = []
        for cache in (False, True):
            nli = NLI()
            record = run_sample('i', 'question', Sampler(), cluster, nli, plan=SamplingPlan('i', 1),
                                fingerprint='f', simulated=True, rule=None, use_cache=cache)
            self.assertEqual(record['generated_candidates'], 21)
            self.assertEqual(record['answer_action'], 'unverified')
            outcomes.append((record, nli.calls))
        self.assertEqual(outcomes[0][0]['candidates'], outcomes[1][0]['candidates'])
        self.assertEqual(outcomes[0][0]['raw_ranking_score'], outcomes[1][0]['raw_ranking_score'])
        self.assertLess(outcomes[1][1], outcomes[0][1])
        with self.assertRaises(ValueError):
            run_sample('i', 'q', Sampler(), cluster, NLI(), plan=SamplingPlan('i', 1),
                       fingerprint='f', simulated=False)

    def test_review_form_has_safe_embedded_payload_and_never_prelabels(self):
        from research.m3_1.review import SCRIPT
        self.assertIn("'reference_quality'", SCRIPT)
        self.assertIn("human_annotations_entered_not_adjudicated", SCRIPT)
        self.assertIn("input.type === 'checkbox'", SCRIPT)

    def test_offline_signals_do_not_need_future_candidates(self):
        from research.m3_1.v2 import stability_signals
        old = dict(raw_risk=.3, VASE=.3, support=1., mean_token_logprob=-.1,
                   candidate_ids=['p0', 'o0', 'v0'], partition=dict(p0=0, o0=0, v0=0))
        now = dict(raw_risk=.3, VASE=.3, support=1., mean_token_logprob=-.1,
                   candidate_ids=['p0', 'o0', 'o1', 'v0', 'v1'], partition=dict(p0=7, o0=7, o1=7, v0=7, v1=7))
        pool = {c: dict(logprobs=[-.1]) for c in now['candidate_ids']}
        a = stability_signals(old, now, pool)
        pool['o9'] = dict(logprobs=[-999.])
        self.assertEqual(a, stability_signals(old, now, pool))
        self.assertEqual(a['js_original'], 0.)


if __name__ == '__main__': unittest.main()

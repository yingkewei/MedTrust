"""Common execution boundary for fixed and progressive experiments.

Generation and the exact upstream cluster function are injected. This module
does not load reference answers, labels, GREEN, torch, or any test annotations.
"""
from dataclasses import asdict
from time import perf_counter

from medtrust.routing.cache import DirectedNLICache
from medtrust.routing.calibration import route
from medtrust.routing.ledger import CandidateLedger, STAGES
from medtrust.routing.scoring import stage_features

CONDITIONS = ('validation', 'B0', 'B1', 'B2', 'R0', 'R1', 'R2')


def run_sample(sample_id, question, sampler, cluster, nli, *, condition,
               fingerprint, calibrations=None, seed=42, fixed_score=None):
    """Execute one image with a fresh directed cache and no repeated candidates.

    sampler.prepare() includes actual image I/O. sampler.generate(requests)
    returns a candidate-id mapping; it must retain partial work on failure.
    The caller persists exceptions and sampler telemetry rather than retrying.
    """
    if condition not in CONDITIONS:
        raise ValueError('Unknown experiment condition')
    if condition.startswith('R') and not calibrations:
        raise ValueError('Dynamic performance experiments require frozen calibration')
    if condition in ('B0', 'B1', 'B2') and fixed_score is None:
        raise ValueError('Fixed conditions require the preserved fixed.py scorer')
    budgets = ((5, 5),) if condition == 'B2' else ((10, 10),) if condition in ('B0', 'B1') else STAGES
    ledger = CandidateLedger(sample_id, seed)
    cached = condition in ('R1', 'R2')
    relation = DirectedNLICache(fingerprint, nli) if cached else nli
    stages = []
    started = perf_counter()
    sampler.prepare()
    for n, m in budgets:
        stage = STAGES.index((n, m)) + 1
        tick = perf_counter()
        requests = ledger.advance(n, m)
        completed = sampler.generate(requests)
        if set(completed) != {r.candidate_id for r in requests}:
            raise ValueError('Generator returned an incomplete or unexpected budget')
        for cid, record in completed.items():
            ledger.complete(cid, record)
        generated_at = perf_counter()
        view = ledger.view(n, m)
        texts = [question + ' ' + record['text'] for _, record in view]
        semantic_ids = cluster(texts, relation, strict_entailment=False)
        clustered_at = perf_counter()
        features = stage_features(semantic_ids,
            [r['logprobs'] for q, r in view if q.group == 'original'],
            [r['logprobs'] for q, r in view if q.group == 'perturbed'])
        fixed = None
        if condition in ('B0', 'B1', 'B2'):
            fixed = fixed_score(semantic_ids,
                [r['logprobs'] for q, r in view if q.group == 'original'],
                [r['logprobs'] for q, r in view if q.group == 'perturbed'])
            if max(abs(features[k]-fixed[k]) for k in ('SE','VASE')) > 1e-6:
                raise ValueError('Independent stage computation differs from fixed baseline')
            features.update(SE=fixed['SE'],VASE=fixed['VASE'],raw_risk=fixed['VASE'])
        calibration = (calibrations or {}).get(stage)
        if condition == 'validation':
            action = 'collect'  # All stages, regardless of risk; labels remain offline.
        elif condition.startswith('R'):
            action = route(stage, features['raw_risk'], calibration, fingerprint)
            if action == 'abstain' and condition in ('R0', 'R1'):
                action = 'answer_unchecked'
        else:
            action = 'answer_unchecked'
        calibrated = calibration.calibrated_risk(features['raw_risk']) if calibration else None
        stages.append({'stage': stage, 'new_candidates': len(requests),
            'candidate_ids': [q.candidate_id for q, _ in view],
            'semantic_ids': semantic_ids, 'features': features, 'action': action,
            'fixed_scores': fixed,
            'calibrated_risk': calibrated,
            'generation_and_perturbation_ms': (generated_at-tick)*1000,
            'nli_ms': (clustered_at-generated_at)*1000,
            'scoring_and_route_ms': (perf_counter()-clustered_at)*1000,
            'cache': relation.counts() if cached else None})
        if action in ('accept', 'abstain', 'answer_unchecked'):
            break
    elapsed = (perf_counter()-started)*1000
    final = stages[-1]
    return {'sample_id': sample_id, 'question': question, 'status': 'passed',
        'simulated': False, 'condition': condition, 'stages': stages,
        'primary_answer': ledger.results['p0']['text'],
        'final_action': final['action'], 'final_stage': final['stage'],
        'raw_risk': final['features']['raw_risk'],
        'calibrated_risk': final['calibrated_risk'],
        'accepted': final['action'] != 'abstain',
        'generated_candidates': len(ledger.results), 'elapsed_ms': elapsed,
        'candidates': [{'request': asdict(q), **ledger.results[cid]}
                       for cid, q in ledger.requests.items()]}

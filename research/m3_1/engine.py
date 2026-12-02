"""V2 two-stage orchestration. References/GREEN/labels are never loaded here."""
from time import perf_counter
from medtrust.routing.cache import DirectedNLICache
from medtrust.routing.scoring import stage_features
from research.m3_1.v2 import stability_signals, compute_decision, answer_decision
from research.m3_1.sampler import V2ChunkSampler


def run_sample(sample_id, question, sampler, cluster, nli, *, plan, fingerprint,
               simulated, mode='dynamic', rule=None, calibrations=None, use_cache=True,
               probe_enabled=True, simple_rule=None, force_budget=None, fixed_scorer=None,
               policy_fingerprint=None):
    """Experimental kernel, not a registered confirmatory GPU experiment.

    Fixed11/fixed21 and dynamic use the same plan chunks. Synthetic test doubles
    MUST set simulated=True. Missing relations/generation errors propagate;
    neither partial work nor the maximum budget implies answer acceptance.
    """
    if type(simulated) is not bool or (not simulated and not isinstance(sampler, V2ChunkSampler)):
        raise ValueError('A real result requires the real V2 adapter wrapper')
    if mode not in ('dynamic', 'fixed11', 'fixed21') or plan.stages != ((5, 5), (10, 10)):
        raise ValueError('This kernel implements the two-stage V2 profile only')
    if plan.sample_id != sample_id or not fingerprint:
        raise ValueError('Sample/experiment provenance mismatch')
    if force_budget not in (None, 11, 21) or (force_budget and mode != 'dynamic'):
        raise ValueError('Forced engineering budgets are valid only for dynamic mode')
    if not simulated and fixed_scorer is None:
        raise ValueError('Real V2 requires the preserved fixed.py numeric comparison')
    if force_budget and calibrations:
        raise ValueError('Forced engineering routes cannot claim calibrated answer decisions')
    relation = DirectedNLICache(fingerprint, nli) if use_cache else nli
    pool = {}; stages = []; probes = []
    started = perf_counter(); sampler.prepare()

    def score(n, m):
        tick = perf_counter()
        ids = ['p0']+[f'o{i}' for i in range(n)]+[f'v{i}' for i in range(m)]
        semantic = cluster([question+' '+pool[c]['text'] for c in ids], relation, strict_entailment=False)
        nli_finished = perf_counter()
        f = stage_features(semantic, [pool[c]['logprobs'] for c in ids[1:1+n]],
                           [pool[c]['logprobs'] for c in ids[1+n:]])
        fixed = None
        differences = None
        if fixed_scorer is not None:
            fixed = fixed_scorer(semantic, [pool[c]['logprobs'] for c in ids[1:1+n]],
                                 [pool[c]['logprobs'] for c in ids[1+n:]])
            differences = check_fixed_equivalence(f, fixed)
        return {**f, 'candidate_ids': ids, 'partition': dict(zip(ids, semantic)),
                'semantic_ids': semantic, 'nli_ms': (nli_finished-tick)*1000,
                'scoring_ms': (perf_counter()-nli_finished)*1000,
                'fixed_scores': fixed, 'fixed_absolute_differences': differences,
                'cache': relation.counts() if use_cache else None}

    budgets = ((10, 10),) if mode == 'fixed21' else ((5, 5),) if mode == 'fixed11' else plan.stages
    for n, m in budgets:
        tick = perf_counter()
        chunks = plan.pending(n, m, pool)
        completed = sampler.generate_chunks(chunks)
        expected = {cid for chunk in chunks for cid in chunk.candidate_ids}
        if set(completed) != expected:
            raise ValueError('Generator returned an incomplete or unexpected candidate set')
        pool.update(completed)
        generation_ms = (perf_counter()-tick)*1000
        signals = {}
        if mode == 'dynamic' and (n, m) == (5, 5) and probe_enabled:
            # This is a feature probe after generation of all eleven candidates.
            # Both NLI passes and their cache cost are part of ONLINE wall time.
            probe = score(2, 2); probes.append(probe)
            current = score(n, m)
            signals = stability_signals(probe, current, pool)
        else:
            current = score(n, m)
        if mode != 'dynamic':
            budget_action = 'stop_fixed_budget'
        elif (n, m) == (10, 10):
            budget_action = 'stop_max_budget'
        elif force_budget is not None:
            budget_action = 'stop_forced_engineering11' if force_budget == 11 else 'continue_forced_engineering21'
        elif probe_enabled:
            budget_action = compute_decision(signals, rule)
        else:
            budget_action = simple_compute_decision(current, simple_rule)
        stages.append({**current, 'candidate_count': 1+n+m, 'new_candidates': len(completed),
                       'generation_and_perturbation_ms': generation_ms,
                       'stability_signals': signals, 'budget_action': budget_action})
        if budget_action.startswith('stop'):
            break
    final = stages[-1]; count = final['candidate_count']
    decision = answer_decision(final['raw_risk'], (calibrations or {}).get(count),
                               fingerprint=policy_fingerprint or fingerprint, stop_stage=count)
    return dict(sample_id=sample_id, simulated=simulated, status='passed',
                method=mode, fingerprint=fingerprint, active_seed=plan.seed,
                primary_answer=pool['p0']['text'], candidates=pool, generated_candidates=len(pool),
                stages=stages, probes=probes, **decision, elapsed_ms=(perf_counter()-started)*1000,
                cache=relation.counts() if use_cache else None, telemetry=sampler.telemetry(),
                forced_engineering_path=force_budget is not None, probe_enabled=probe_enabled,
                policy_fingerprint=policy_fingerprint or fingerprint,
                validation_status='prototype_not_medically_validated')


def check_fixed_equivalence(features, fixed):
    import math
    differences = {k: abs(features[k]-fixed[k]) for k in ('SE', 'VASE')}
    differences['RadFlag'] = abs(features['support']-fixed['RadFlag'])
    if any(not math.isfinite(v) or v > 1e-6 for v in differences.values()):
        raise ValueError('V2 score differs from preserved fixed.py by more than 1e-6')
    return differences


def simple_compute_decision(features, rule):
    """No-probe budget rule, not an answer acceptance threshold."""
    import math
    if rule is None:
        return 'continue_unfrozen_rule'
    if set(rule) != {'risk_max', 'support_min', 'logprob_min'}:
        raise ValueError('Unexpected no-probe rule')
    if (any(not math.isfinite(x) for x in rule.values()) or not 0 <= rule['support_min'] <= 1
            or rule['risk_max'] < 0 or rule['logprob_min'] > 0):
        raise ValueError('Invalid no-probe budget thresholds')
    stop = (features['raw_risk'] <= rule['risk_max'] and features['support'] >= rule['support_min']
            and features['mean_token_logprob'] >= rule['logprob_min'])
    return 'stop_simple_budget_rule' if stop else 'continue_simple_budget_rule'

"""V2 two-stage orchestration. References/GREEN/labels are never loaded here."""
from time import perf_counter
from medtrust.routing.cache import DirectedNLICache
from medtrust.routing.scoring import stage_features
from research.m3_1.v2 import stability_signals, compute_decision, answer_decision
from research.m3_1.sampler import V2ChunkSampler


def run_sample(sample_id, question, sampler, cluster, nli, *, plan, fingerprint,
               simulated, mode='dynamic', rule=None, calibrations=None, use_cache=True):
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
        return {**f, 'candidate_ids': ids, 'partition': dict(zip(ids, semantic)),
                'semantic_ids': semantic, 'nli_ms': (nli_finished-tick)*1000,
                'scoring_ms': (perf_counter()-nli_finished)*1000,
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
        if mode == 'dynamic' and (n, m) == (5, 5):
            # This is a feature probe after generation of all eleven candidates.
            # Both NLI passes and their cache cost are part of ONLINE wall time.
            probe = score(2, 2); probes.append(probe)
            current = score(n, m)
            signals = stability_signals(probe, current, pool)
        else:
            current = score(n, m)
        budget_action = (compute_decision(signals, rule, final_stage=(n, m) == (10, 10))
                         if mode == 'dynamic' else 'stop_fixed_budget')
        stages.append({**current, 'candidate_count': 1+n+m, 'new_candidates': len(completed),
                       'generation_and_perturbation_ms': generation_ms,
                       'stability_signals': signals, 'budget_action': budget_action})
        if budget_action.startswith('stop'):
            break
    final = stages[-1]; count = final['candidate_count']
    decision = answer_decision(final['raw_risk'], (calibrations or {}).get(count),
                               fingerprint=fingerprint, stop_stage=count)
    return dict(sample_id=sample_id, simulated=simulated, status='passed',
                method=mode, fingerprint=fingerprint, active_seed=plan.seed,
                primary_answer=pool['p0']['text'], candidates=pool, generated_candidates=len(pool),
                stages=stages, probes=probes, **decision, elapsed_ms=(perf_counter()-started)*1000,
                cache=relation.counts() if use_cache else None, telemetry=sampler.telemetry(),
                validation_status='prototype_not_medically_validated')

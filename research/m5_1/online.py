"""Lightweight budget engine; no references, GREEN labels or future features."""
from time import perf_counter
from medtrust.routing.cache import DirectedNLICache
from research.m3_1.v2 import SamplingPlan
from research.m3_1.sampler import V2ChunkSampler
from research.m3_1.engine import check_fixed_equivalence
from research.m5_1.replay import score_subset,NLI_ID


def plan_for(sample_id,seed,initial):
    if initial not in (3,5,7,9,11,21):
        raise ValueError('Unsupported online profile')
    n=(initial-1)//2
    stages=((5,5),(10,10)) if initial in (11,21) else ((n,n),(5,5),(10,10))
    return SamplingPlan(sample_id,seed,stages=stages)


def run(sample_id,question,sampler,cluster,nli,*,seed,initial=5,mode='dynamic',rule=None,
        force=None,use_cache=True,fixed_scorer=None,simulated=False):
    if mode not in ('dynamic','fixed','direct') or (mode=='dynamic' and initial not in (5,7)):
        raise ValueError('Invalid method/budget')
    if type(simulated) is not bool or (not simulated and not isinstance(sampler,V2ChunkSampler)):
        raise ValueError('Real run requires the preserved real sampler')
    if not simulated and mode!='direct' and fixed_scorer is None:
        raise ValueError('Preserved fixed.py equivalence is mandatory')
    if force not in (None,'stop','continue') or (force and mode!='dynamic'):
        raise ValueError('Forced routes are engineering only')
    if rule is not None and rule.initial!=initial:
        raise ValueError('Rule/profile mismatch')
    plan=plan_for(sample_id,seed,initial)
    cache=DirectedNLICache(NLI_ID,nli) if use_cache else nli
    pool={};stages=[];started=perf_counter();sampler.prepare()
    if mode=='direct':
        pool.update(sampler.generate_chunks((plan.chunks[0],)))
    else:
        budgets=(initial,11) if mode=='dynamic' else (initial,)
        for budget in budgets:
            n=(budget-1)//2;tick=perf_counter()
            chunks=plan.pending(n,n,pool)
            new=sampler.generate_chunks(chunks)
            expected={cid for chunk in chunks for cid in chunk.candidate_ids}
            if set(new)!=expected or set(new)&set(pool):
                raise ValueError('Incomplete or regenerated candidates')
            pool.update(new)
            generation_ms=(perf_counter()-tick)*1000
            tick=perf_counter();f=score_subset(dict(question=question,candidates=pool),budget,cluster,cache)
            nli_ms=(perf_counter()-tick)*1000;tick=perf_counter()
            difference=None
            if fixed_scorer:
                ids=f['candidate_ids']
                fixed=fixed_scorer(f['semantic_ids'],[pool[c]['logprobs'] for c in ids[1:n+1]],[pool[c]['logprobs'] for c in ids[n+1:]])
                difference=check_fixed_equivalence(f,fixed)
            if mode=='fixed':action='stop_fixed'
            elif budget==11:action='stop_max_budget'
            elif force:action='stop_forced_engineering' if force=='stop' else 'continue_forced_engineering'
            elif rule is None:action='continue_missing_rule'
            else:action='stop_current_signal_rule' if rule.stop(f,seed) else 'continue_current_signal_rule'
            stages.append(dict(**f,budget_action=action,generation_and_perturbation_ms=generation_ms,
                nli_and_features_ms=nli_ms,fixed_scoring_ms=(perf_counter()-tick)*1000,
                fixed_absolute_differences=difference,cache=cache.counts() if use_cache else None))
            if action.startswith('stop'):break
    elapsed=(perf_counter()-started)*1000
    return dict(status='passed',simulated=simulated,sample_id=sample_id,seed=seed,mode=mode,initial=initial,
        candidates=pool,stages=stages,primary_answer=pool['p0']['text'],generated_candidates=len(pool),
        elapsed_ms=elapsed,telemetry=sampler.telemetry(),cache=cache.counts() if use_cache else None,
        raw_risk=stages[-1]['raw_risk'] if stages else None,answer_action='unverified',
        calibrated_risk=None,acceptance_threshold=None,forced_engineering=force is not None,
        validation_status='research_only; compute stop never implies answer acceptance')

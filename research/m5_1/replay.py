"""Exact subset replay of existing real candidates. Replay is not GPU timing."""
import argparse
from collections import Counter
import math
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.m5_1 import audit
from research.m5_1.audit import read, write, sha, SEEDS
from medtrust.routing.cache import DirectedNLICache, MissingRelation
from medtrust.routing.scoring import stage_features
from medtrust.upstream.vase import VaseSource
from research.m3_1.analyze import metrics, ranks, correlation
from research.m3_1.v2 import weighted_distribution, js_divergence, stability_signals

BUDGETS = tuple(range(3, 22, 2))
NLI_ID = '2b65bccdedcead4bc685988bcc30153d4922a789:float32:'+VaseSource.commit


def candidate_ids(budget):
    if budget not in BUDGETS:
        raise ValueError('Symmetric budget 3..21 required')
    n = (budget-1)//2
    return ['p0']+[f'o{i}' for i in range(n)]+[f'v{i}' for i in range(n)]


def score_subset(record, budget, cluster, relation):
    ids = candidate_ids(budget)
    n = (budget-1)//2
    pool = record['candidates']
    semantic = cluster([record['question']+' '+pool[c]['text'] for c in ids], relation, strict_entailment=False)
    f = stage_features(semantic, [pool[c]['logprobs'] for c in ids[1:n+1]], [pool[c]['logprobs'] for c in ids[n+1:]])
    partition = dict(zip(ids, semantic))
    orig = weighted_distribution({c:pool[c]['logprobs'] for c in ids[1:n+1]}, partition)
    pert = weighted_distribution({c:pool[c]['logprobs'] for c in ids[n+1:]}, partition)
    f.update(budget=budget, candidate_ids=ids, partition=partition, semantic_ids=semantic,
             n_clusters=len(set(semantic)), original_distribution=orig, perturbed_distribution=pert,
             group_js=js_divergence(orig, pert),
             original_pair_disagreement=(1-sum(v*(v-1) for v in Counter(semantic[1:n+1]).values())/(n*(n-1))) if n>1 else None,
             primary_effective_length=len(pool['p0']['logprobs']),
             primary_mean_token_logprob=st.mean(pool['p0']['logprobs']),
             primary_support_weight=orig.get(semantic[0],0),
             perturbed_mean_logprob=st.mean(st.mean(pool[c]['logprobs']) for c in ids[n+1:]),
             all_mean_effective_length=st.mean(len(pool[c]['logprobs']) for c in ids[1:]),
             all_mean_token_logprob=st.mean(st.mean(pool[c]['logprobs']) for c in ids[1:]))
    return f


def describe(values):
    values = [x for x in values if x is not None]
    if not values:
        return None
    ordered = sorted(values)
    return dict(mean=st.mean(values), median=st.median(values), min=min(values), max=max(values),
                sd=st.stdev(values) if len(values)>1 else 0,
                p10=ordered[int((len(values)-1)*.1)], p90=ordered[int((len(values)-1)*.9)])


def ranking(rows, aug=None, key='raw_risk'):
    data = [{**r, 'raw_risk':r[key]} for r in rows]
    result = metrics(data)
    counts = Counter(r[key] for r in rows)
    result['tied_image_fraction'] = sum(v for v in counts.values() if v>1)/len(rows)
    result['tied_pair_fraction'] = sum(v*(v-1)/2 for v in counts.values())/(len(rows)*(len(rows)-1)/2) if len(rows)>1 else 0
    result['unique_scores_rounded_12dp'] = len({round(r[key],12) for r in rows})
    result['aug_green'] = None
    if aug is not None:
        values = [r[key] for r in rows]
        lo, hi = min(values), max(values)
        result['aug_green'] = float(aug([(v-lo)/(hi-lo+1e-8) for v in values],[r['green_score'] for r in rows]))
    return result


def pair_quality(row, other):
    if row['error_proxy'] == other['error_proxy']:
        raise ValueError('Opposite-class pair required')
    diff = (row['raw_risk']-other['raw_risk'])*(1 if row['error_proxy'] else -1)
    return 1. if diff>0 else .5 if diff==0 else 0.


def analyze_transitions(rows, pools):
    transitions = []
    for cohort in ('development','validation'):
        for seed in SEEDS:
            cohort_rows = [r for r in rows if r['cohort']==cohort and r['seed']==seed]
            if len(cohort_rows) != (200 if cohort=='development' else 300):
                continue  # Partial subsets cannot support paired cohort conclusions.
            by = {(r['sample_id'],r['budget']):r for r in cohort_rows}
            for sid in sorted({r['sample_id'] for r in cohort_rows}):
                for low in BUDGETS:
                    for high in sorted({11,21,low+2}):
                        if high<=low or (sid,low) not in by or (sid,high) not in by:
                            continue
                        a,b = by[sid,low],by[sid,high]
                        opposite = [r['sample_id'] for r in cohort_rows if r['budget']==low and r['error_proxy']!=a['error_proxy']]
                        quality_a = [pair_quality(a,by[o,low]) for o in opposite]
                        quality_b = [pair_quality(b,by[o,high]) for o in opposite]
                        delta = st.mean(y-x for x,y in zip(quality_a,quality_b)) if opposite else None
                        # Current high partition is a retrospective diagnostic only.
                        signals = stability_signals(a,b,pools[cohort,seed,sid])
                        added = set(b['candidate_ids'])-set(a['candidate_ids'])
                        old_in_high = {b['partition'][c] for c in a['candidate_ids']}
                        novelty = {b['partition'][c] for c in added}-old_in_high
                        low_peers = [r for r in cohort_rows if r['budget']==low]
                        high_peers = [r for r in cohort_rows if r['budget']==high]
                        def percentile(row, peers):
                            return (sum(x['raw_risk']<row['raw_risk'] for x in peers)+.5*sum(x['raw_risk']==row['raw_risk'] for x in peers))/len(peers)
                        transitions.append(dict(cohort=cohort,seed=seed,sample_id=sid,low=low,high=high,
                            error_proxy=a['error_proxy'],pair_quality_delta=delta,
                            pair_gains=sum(y>x for x,y in zip(quality_a,quality_b)),
                            pair_losses=sum(y<x for x,y in zip(quality_a,quality_b)),
                            new_clusters_in_high_partition=len(novelty),cluster_count_delta=b['n_clusters']-a['n_clusters'],
                            risk_delta=b['raw_risk']-a['raw_risk'],
                            rank_percentile_delta=percentile(b,high_peers)-percentile(a,low_peers),**signals))
    return transitions


def summarize(rows, transitions, aug):
    out = {}
    for cohort in ('development','validation'):
        out[cohort] = {}
        for seed in SEEDS:
            subset = [r for r in rows if r['cohort']==cohort and r['seed']==seed]
            budgets = {}
            for budget in BUDGETS:
                selected = [r for r in subset if r['budget']==budget]
                if len(selected) != (20 if cohort=='development' else 30):
                    continue
                budgets[str(budget)] = dict(ranking=ranking(selected,aug), se_ranking=ranking(selected,aug,'SE'),
                    distributions={key:describe([r[key] for r in selected]) for key in
                    ('VASE','SE','n_clusters','support','primary_support_weight','mean_token_logprob','mean_effective_length','group_js','primary_effective_length')},
                    cluster_histogram=dict(Counter(r['n_clusters'] for r in selected)))
            trans = {}
            for low,high in sorted({(t['low'],t['high']) for t in transitions}):
                selected = [t for t in transitions if t['cohort']==cohort and t['seed']==seed and t['low']==low and t['high']==high]
                if not selected:
                    continue
                a = [r for r in subset if r['budget']==low]; b = [r for r in subset if r['budget']==high]
                trans[f'{low}_to_{high}'] = dict(n=len(selected),
                    spearman=correlation(ranks([r['raw_risk'] for r in a]),ranks([r['raw_risk'] for r in b])) if len(a)==len(b) else None,
                    drift=describe([abs(t['risk_delta']) for t in selected]),
                    improved_images=sum(t['pair_quality_delta']>1e-12 for t in selected),
                    worsened_images=sum(t['pair_quality_delta']<-1e-12 for t in selected),
                    unchanged_pair_quality=sum(abs(t['pair_quality_delta'])<=1e-12 for t in selected),
                    new_cluster_images=sum(t['new_clusters_in_high_partition']>0 for t in selected),
                    no_new_clusters_no_old_pair_flips=sum(t['new_clusters_in_high_partition']==0 and t['all_old_pair_flips']==0 for t in selected),
                    total_pair_gains=sum(t['pair_gains'] for t in selected),total_pair_losses=sum(t['pair_losses'] for t in selected))
            out[cohort][str(seed)] = dict(budgets=budgets,transitions=trans)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-root',type=Path,default=audit.STUDY)
    p.add_argument('--upstream',type=Path,default=ROOT/'external/VASE')
    p.add_argument('--out',type=Path,default=audit.OUT)
    p.add_argument('--supplement',type=Path)
    p.add_argument('--nli-model',type=Path)
    p.add_argument('--nli-device',default='cuda:0')
    args=p.parse_args();audit.STUDY=args.study_root
    cohorts, labels=audit.load_inputs()
    source=VaseSource(args.upstream);cluster=source.cluster_function()
    oracle=None
    if args.nli_model:
        from medtrust.models.nli import DebertaNLI
        oracle=DebertaNLI(args.nli_model,upstream=source,device=args.nli_device)
    cache=DirectedNLICache(NLI_ID,oracle)
    for seeds in cohorts.values():
        for records in seeds.values():
            for record in records:
                for call in record['nli_calls']:
                    cache.add_hashes(call['text1_sha256'],call['text2_sha256'],call['label'])
    if args.supplement:
        supplement=read(args.supplement)
        if supplement['fingerprint']!=NLI_ID or supplement['simulated'] is not False:
            raise ValueError('Wrong supplemental model identity')
        for call in supplement['relations']:
            cache.add_hashes(call['text1_sha256'],call['text2_sha256'],call['label'])
    rows=[];missing=[];pools={};checked=0;maxdiff=0
    class Relation:
        def check_implication(self,first,second,*a,**kw):
            try:
                return cache.check_implication(first,second,*a,**kw)
            except MissingRelation:
                missing.append(dict(text1=first,text2=second))
                raise
    relation=Relation()
    for cohort,seeds in cohorts.items():
        for seed,records in seeds.items():
            for record in records:
                sid=record['sample_id'];pools[cohort,seed,sid]=record['candidates']
                for budget in BUDGETS:
                    try:
                        f=score_subset(record,budget,cluster,relation)
                    except MissingRelation:
                        continue
                    label=labels[cohort,seed,sid]
                    f.update(cohort=cohort,seed=seed,sample_id=sid,error_proxy=label['error_proxy'],green_score=label['green_score'])
                    rows.append(f)
                    saved=next((s for s in record['stages']+record.get('probes',[]) if s['candidate_ids']==f['candidate_ids']),None)
                    if saved:
                        if saved['semantic_ids']!=f['semantic_ids']:
                            raise ValueError('Saved semantic checkpoint mismatch')
                        checked+=1;maxdiff=max(maxdiff,abs(saved['raw_risk']-f['raw_risk']))
            print(cohort,seed,'subset rows',len(rows),'missing prefixes',len(missing),flush=True)
    if oracle:
        write(args.out/'supplemental-nli.json',dict(simulated=False,fingerprint=NLI_ID,relations=oracle.calls,runtime=oracle.runtime))
    write(args.out/'subset-rows-private.json',rows)
    write(args.out/'missing-relations-private.json',missing)
    aug=None
    try:
        aug=source.metrics()['compute_aug']
    except ModuleNotFoundError:
        pass
    transitions=analyze_transitions(rows,pools)
    write(args.out/'transitions-private.json',transitions)
    report=dict(schema='medtrust.m5.1.sensitivity.v1',simulated=False,
        status='complete' if len(rows)==1500 and aug is not None else 'incomplete',
        missing_prefixes=len(missing),subset_rows=len(rows),independent_images=50,
        zero_new_generation=True,new_nli_forward_calls=cache.forward_calls,
        saved_checkpoint_comparisons=checked,maximum_saved_risk_difference=maxdiff,cache=cache.counts(),
        source=dict(upstream=VaseSource.commit,labels_sha256=sha(args.study_root/'green-r01/labels.json')),
        original_AUG_available=aug is not None,cohorts=summarize(rows,transitions,aug),
        limitations=['Offline subsets come from batch5 chunks, not newly generated small batches.',
            'Three seeds reuse 50 images, not 150 independent images.',
            'Validation30 repeatedly used; GREEN is an error proxy; official117 excluded.',
            'No actual GPU speed inferred from candidate reduction.'])
    write(args.out/'sensitivity.json',report)
    print('STATUS',report['status'],'ROWS',len(rows),'MISSING',len(missing),'NEW_NLI',cache.forward_calls)
    if report['status']!='complete':raise SystemExit(2)


if __name__=='__main__':
    main()

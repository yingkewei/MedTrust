"""Image-clustered paired uncertainty and repeated-seed stability, CPU only."""
from collections import Counter
import math
from pathlib import Path
import random
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.m5_1.audit import read,write,SEEDS
from research.m5_1.replay import BUDGETS,describe
from research.m3_1.analyze import ranks,correlation


def compact_metrics(rows):
    groups={}
    for risk,error in rows:groups.setdefault(risk,[]).append(error)
    positive=sum(e for _,e in rows);negative=len(rows)-positive
    lower_negative=0;correct=0.;errors=seen=0;curve=[]
    for score,values in sorted(groups.items()):
        p=sum(values);n=len(values)-p
        correct+=p*(lower_negative+.5*n);lower_negative+=n
        for j in range(1,len(values)+1):curve.append((errors+j*p/len(values))/(seen+j))
        errors+=p;seen+=len(values)
    tp=total=0;ap=0
    for score,values in sorted(groups.items(),reverse=True):
        p=sum(values);tp+=p;total+=len(values)
        if positive:ap+=(p/positive)*tp/total
    return dict(auroc=correct/(positive*negative) if positive and negative else None,
                ap=ap if positive and negative else None,aurc=st.mean(curve))


def interval(values):
    values=sorted(v for v in values if v is not None)
    return [values[int(.025*(len(values)-1))],values[int(.975*(len(values)-1))]] if values else None


def main():
    base=ROOT/'outputs/m5_1';rows=read(base/'retrieved/offline-r01/subset-rows-private.json')
    transitions=read(base/'retrieved/offline-r01/transitions-private.json')
    report=dict(schema='medtrust.m5.1.uncertainty.v1',bootstrap_replicates=1000,bootstrap_seed=20261203,
        unit='image; all three seeds retained together for each resampled image',
        caution='Exploratory paired bootstrap; reused data and rule/multiple-budget search not corrected. No statistical equivalence claim.',cohorts={})
    for cohort in ('development','validation'):
        selected=[r for r in rows if r['cohort']==cohort]
        by={(r['seed'],r['sample_id'],r['budget']):r for r in selected}
        ids=sorted({r['sample_id'] for r in selected});draws=[];rng=random.Random(20261203)
        for _ in range(1000):draws.append([rng.choice(ids) for _ in ids])
        budget_results={}
        for budget in BUDGETS:
            seed_values=[compact_metrics([(by[seed,sid,budget]['raw_risk'],by[seed,sid,budget]['error_proxy']) for sid in ids]) for seed in SEEDS]
            diffs={k:[] for k in ('auroc','ap','aurc')}
            for sample in draws:
                per_seed=[]
                for seed in SEEDS:
                    m=compact_metrics([(by[seed,sid,budget]['raw_risk'],by[seed,sid,budget]['error_proxy']) for sid in sample])
                    ref=compact_metrics([(by[seed,sid,11]['raw_risk'],by[seed,sid,11]['error_proxy']) for sid in sample])
                    if m['auroc'] is not None and ref['auroc'] is not None:
                        per_seed.append({k:m[k]-ref[k] for k in diffs})
                if len(per_seed)==3:
                    for key in diffs:diffs[key].append(st.mean(v[key] for v in per_seed))
            seed_correlations=[]
            for i,a in enumerate(SEEDS):
                for b in SEEDS[i+1:]:
                    seed_correlations.append(correlation(ranks([by[a,sid,budget]['raw_risk'] for sid in ids]),ranks([by[b,sid,budget]['raw_risk'] for sid in ids])))
            budget_results[str(budget)]=dict(seed_metric_mean_sd={k:dict(mean=st.mean(v[k] for v in seed_values),sd=st.stdev(v[k] for v in seed_values)) for k in diffs},
                paired_mean_delta_vs_F11_95_image_cluster_bootstrap={k:interval(v) for k,v in diffs.items()},
                between_seed_rank_correlations=seed_correlations,
                per_image_between_seed_risk_sd=describe([st.stdev(by[s,sid,budget]['raw_risk'] for s in SEEDS) for sid in ids]))
        stable={}
        lookup={(t['seed'],t['sample_id'],t['low']):t for t in transitions if t['cohort']==cohort and t['high']==11}
        for seed in SEEDS:
            minima=[]
            for sid in ids:
                low=next((b for b in (3,5,7,9) if all(abs(lookup[seed,sid,k]['risk_delta'])<=1e-12 and lookup[seed,sid,k]['all_old_pair_flips']==0 for k in (3,5,7,9) if k>=b)),11)
                minima.append(low)
            stable[str(seed)]=dict(Counter(minima))
        report['cohorts'][cohort]=dict(budgets=budget_results,retrospective_minimum_exact_F11_stable_budget=stable,
            minimum_budget_definition='Earliest odd budget with unchanged raw risk within1e-12 and no old-pair clustering flips for every remaining prefix through11; retrospective only, not correctness or a deployable stopping rule.')
    write(base/'uncertainty.json',report)
    print('IMAGE_CLUSTERED_UNCERTAINTY_COMPLETE')


if __name__=='__main__':main()

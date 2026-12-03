"""Development-only simple rule selection and held-out routing diagnostics.

Future-candidate pair improvements are OFFLINE targets, never router inputs.
Cross-budget ranking uses development-only CDF harmonization, not raw mixing.
"""
import argparse
from bisect import bisect_left, bisect_right
from dataclasses import asdict,dataclass
import hashlib
import itertools
import math
from pathlib import Path
import random
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.m5_1.audit import read,write,sha,SEEDS
from research.m5_1.replay import ranking,describe
from research.m3_1.analyze import ranks,correlation
from medtrust.routing.calibration import fit_cutoff


@dataclass(frozen=True)
class BudgetRule:
    initial: int
    signal: str
    direction: str
    quantile: float
    thresholds: dict

    def __post_init__(self):
        if self.initial not in (5,7) or self.direction not in ('le','ge') or not 0<=self.quantile<=1:
            raise ValueError('Invalid current-budget rule')
        if set(self.thresholds)!={str(s) for s in SEEDS} or any(not math.isfinite(v) for v in self.thresholds.values()):
            raise ValueError('Finite development thresholds for all declared seeds required')

    def stop(self, current, seed):
        if current['budget']!=self.initial or self.initial not in (5,7):
            raise ValueError('Rule/current-budget mismatch')
        if self.signal not in ('raw_risk','support','group_js','mean_token_logprob','mean_effective_length','n_clusters','SE'):
            raise ValueError('Unknown current-only signal')
        value=current[self.signal]
        if value is None or not math.isfinite(value):
            return False
        threshold=self.thresholds[str(seed)]
        return value<=threshold if self.direction=='le' else value>=threshold if self.direction=='ge' else False


def cdf_knots(rows, budget):
    return sorted(r['raw_risk'] for r in rows if r['budget']==budget)


def harmonize(value,knots):
    if not knots:
        raise ValueError('Missing development CDF')
    # Mid-rank at ties; monotone interpolation-free empirical map, not probability.
    return (bisect_left(knots,value)+bisect_right(knots,value))/(2*len(knots))


def routed(records, rule, seed, maps, stop_ids=None):
    by={(r['sample_id'],r['budget']):r for r in records}
    result=[]
    for sid in sorted({r['sample_id'] for r in records}):
        current=by[sid,rule.initial]
        stop=rule.stop(current,seed) if stop_ids is None else sid in stop_ids
        count=rule.initial if stop else 11
        row=by[sid,count]
        result.append({**row,'unharmonized_raw_risk':row['raw_risk'],'raw_risk':harmonize(row['raw_risk'],maps[count]),'stop_budget':count})
    return result


def rule_grid(dev):
    grid=[]
    for initial,signal,direction,q in itertools.product((5,7),
            ('raw_risk','support','group_js','mean_token_logprob','mean_effective_length','n_clusters','SE'),
            ('le','ge'),(.25,.5,.75)):
        thresholds={}
        for seed in SEEDS:
            values=sorted(r[signal] for r in dev if r['seed']==seed and r['budget']==initial)
            thresholds[str(seed)]=values[int((len(values)-1)*q)]
        grid.append(BudgetRule(initial,signal,direction,q,thresholds))
    return grid


def summary(rows):
    return dict(ranking=ranking(rows),mean_candidates=st.mean(r['stop_budget'] for r in rows),
                stops=sum(r['stop_budget']<11 for r in rows),n=len(rows),
                raw_strata={str(b):ranking([dict(r,raw_risk=r['unharmonized_raw_risk']) for r in rows if r['stop_budget']==b]) for b in sorted({r['stop_budget'] for r in rows})})


def deltas(a,b):
    return {k:a[k]-b[k] for k in ('auroc','auprc_average_precision','aurc_tie_expected')}


def calibrate_validation(rows,seed,policy_id,aug=None):
    """PAV fits full validation AND disjoint-image cross-fitting, clearly separate."""
    if (not rows or any(r.get('cohort',r.get('split'))!='validation' or r['seed']!=seed for r in rows)
            or len({r['sample_id'] for r in rows})!=len(rows)):
        raise ValueError('Calibration requires unique validation images in a single seed')
    def fit(train):
        maps={}
        for budget in sorted({r['stop_budget'] for r in rows}):
            subset=[dict(risk=r['unharmonized_raw_risk'],error=r['error_proxy']) for r in train if r['stop_budget']==budget]
            if subset:
                maps[budget]=fit_cutoff(subset,stage=1 if budget<11 else 2,fingerprint=policy_id,source_split='validation',max_error=.2)
        return maps
    maps=fit(rows)
    fitted=[dict(r,raw_risk=maps[r['stop_budget']].calibrated_risk(r['unharmonized_raw_risk'])) for r in rows]
    ids=sorted(r['sample_id'] for r in rows)
    # Same image has the same fold across seeds; no repeated-seed leakage.
    folds={sid:i%5 for i,sid in enumerate(sorted(ids,key=lambda s:hashlib.sha256(('m51:'+s).encode()).hexdigest()))}
    cross=[]
    for fold in range(5):
        train=[r for r in rows if folds[r['sample_id']]!=fold]
        maps_fold=fit(train)
        for row in rows:
            if folds[row['sample_id']]!=fold or row['stop_budget'] not in maps_fold:
                continue
            cross.append(dict(row,raw_risk=maps_fold[row['stop_budget']].calibrated_risk(row['unharmonized_raw_risk'])))
    artifacts={str(k):dict(risk_knots=list(v.risk_knots),error_frequencies=list(v.error_frequencies),
        threshold=v.threshold,n_accepted=v.n_accepted,source_split='validation',seed=seed) for k,v in maps.items()}
    return dict(fit_in_sample_ranking=ranking(fitted,aug),crossfit_ranking=ranking(cross,aug) if len(cross)==len(rows) else None,
        crossfit_complete_images=len(cross),actual_coverage=0. if all(v.threshold is None for v in maps.values()) else None,
        accepted_error_rate=None,calibration=artifacts,
        caution='Crossfit folds use different maps and tiny training sets; descriptive repeated-validation diagnostics, not independent confirmation.')


def random_control(records,rule,seed,maps,stop_count,repeats=200):
    rng=random.Random(20261203+seed+rule.initial)
    ids=sorted({r['sample_id'] for r in records});results=[]
    for _ in range(repeats):
        selected=set(rng.sample(ids,stop_count))
        results.append(ranking(routed(records,rule,seed,maps,selected)))
    return {key:describe([m[key] for m in results]) for key in ('auroc','auprc_average_precision','aurc_tie_expected')}


def adjacent_fixed_control(records,maps,total_candidates,repeats=200):
    """Label-blind mixture of adjacent odd fixed budgets, exact total candidates."""
    ids=sorted({r['sample_id'] for r in records});n=len(ids);mean=total_candidates/n
    low=max(b for b in maps if b<=mean);high=min(b for b in maps if b>=mean)
    number_high=0 if high==low else round((total_candidates-n*low)/(high-low))
    if n*low+number_high*(high-low)!=total_candidates:
        raise ValueError('No exact adjacent-budget allocation')
    by={(r['sample_id'],r['budget']):r for r in records};rng=random.Random(20261203)
    results=[]
    for _ in range(repeats):
        high_ids=set(rng.sample(ids,number_high));chosen=[]
        for sid in ids:
            budget=high if sid in high_ids else low;row=by[sid,budget]
            chosen.append(dict(row,raw_risk=harmonize(row['raw_risk'],maps[budget])))
        results.append(ranking(chosen))
    return dict(low=low,high=high,n_high=number_high,total_candidates=total_candidates,
                metrics={key:describe([m[key] for m in results]) for key in ('auroc','auprc_average_precision','aurc_tie_expected')},
                interpretation='Exact candidate-budget match only; actual GPU latency and batch shape not matched.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'outputs/m5_1/retrieved/offline-r01')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/m5_1/routing-r01')
    a=p.parse_args();rows=read(a.input/'subset-rows-private.json');trans=read(a.input/'transitions-private.json')
    if len(rows)!=1500:
        raise ValueError('Complete replay required before rule selection')
    dev=[r for r in rows if r['cohort']=='development']
    rules=rule_grid(dev);grid=[]
    maps={seed:{b:cdf_knots([r for r in dev if r['seed']==seed],b) for b in (3,5,7,9,11)} for seed in SEEDS}
    for rule in rules:
        seeds={};passed=True
        for seed in SEEDS:
            data=[r for r in dev if r['seed']==seed]
            dynamic=summary(routed(data,rule,seed,maps[seed]))
            ref=ranking([r for r in data if r['budget']==11])
            change=deltas(dynamic['ranking'],ref)
            # Explicit exploratory screen, fixed before validation is evaluated.
            valid=(dynamic['mean_candidates']<=8.8 and change['auroc']>=-.03 and
                   change['auprc_average_precision']>=-.03 and change['aurc_tie_expected']<=.03)
            passed &= valid
            seeds[str(seed)]=dict(**dynamic,delta_vs_raw_F11=change,passes_screen=valid)
        grid.append(dict(rule=asdict(rule),development=seeds,passes_all_seeds=passed))
    chosen=[]
    for budget in (5,7):
        valid=[g for g in grid if g['rule']['initial']==budget and g['passes_all_seeds']]
        if valid:
            chosen.append(min(valid,key=lambda g:(st.mean(v['mean_candidates'] for v in g['development'].values()),
                    -st.mean(v['ranking']['auroc'] for v in g['development'].values()),str(g['rule']))))
    # Preserve the selection before opening validation rows for evaluation.
    write(a.out/'selection.json',dict(selection_source='development20, all three seeds',
        screen=dict(max_mean_candidates=8.8,max_AUROC_loss=.03,max_AP_loss=.03,max_AURC_increase=.03),
        selected=[g['rule'] for g in chosen],passing_rules=sum(g['passes_all_seeds'] for g in grid),
        calibration_maps={str(seed):{str(b):v for b,v in m.items()} for seed,m in maps.items()},
        status='exploratory_not_confirmatory',input_sha256=sha(a.input/'subset-rows-private.json')))
    evaluation=[]
    for item in chosen:
        rule=BudgetRule(**item['rule']);validation={}
        for seed in SEEDS:
            data=[r for r in rows if r['cohort']=='validation' and r['seed']==seed]
            dynamic_rows=routed(data,rule,seed,maps[seed]);dynamic=summary(dynamic_rows)
            fixed={str(b):ranking([r for r in data if r['budget']==b]) for b in (3,5,7,9,11)}
            random_stats=random_control(data,rule,seed,maps[seed],dynamic['stops'])
            validation[str(seed)]=dict(dynamic=dynamic,raw_fixed=fixed,random_same_budget=random_stats,
                adjacent_fixed_same_mean_budget=adjacent_fixed_control(data,maps[seed],sum(r['stop_budget'] for r in dynamic_rows)),
                delta_vs_F11=deltas(dynamic['ranking'],fixed['11']),
                pav=calibrate_validation(dynamic_rows,seed,str(item['rule'])))
        evaluation.append(dict(rule=item['rule'],development=item['development'],validation=validation))
    signals={}
    for cohort in ('development','validation'):
        signals[cohort]={}
        for budget in (5,7,9):
            by={(r['seed'],r['sample_id']):r for r in rows if r['cohort']==cohort and r['budget']==budget}
            selected=[t for t in trans if t['cohort']==cohort and t['low']==budget and t['high']==11]
            outcome=[t['pair_quality_delta'] for t in selected]
            signals[cohort][str(budget)]={key:dict(spearman_pair_gain=correlation(ranks([by[t['seed'],t['sample_id']][key] for t in selected]),ranks(outcome))) for key in
                ('VASE','SE','support','group_js','mean_token_logprob','mean_effective_length','n_clusters','primary_mean_token_logprob')}
    report=dict(schema='medtrust.m5.1.routing.v1',simulated=False,selection_data='development20 only; three repeated seeds',
        candidate_rule_count=len(grid),passing_rules=sum(g['passes_all_seeds'] for g in grid),selected=evaluation,
        signals=signals,grid=grid,
        harmonization='Seed-specific per-budget midrank CDF fitted to development risk only; not error probability. Raw cross-budget scores never mixed.',
        selection_limits='Exploratory screening margins, not evidence of statistical noninferiority. Future independent margins must be frozen before new data.',
        online_decision='Run pilot only for selected current-signal rules; fixed low budgets remain mandatory controls.' if chosen else 'No dynamic rule passes the development screen; do not expand dynamic online experiments.')
    write(a.out/'routing.json',report)
    print('RULES',len(grid),'PASSING',report['passing_rules'],'SELECTED',len(chosen))
    for item in evaluation:
        print(item['rule'])
        for seed,value in item['validation'].items():
            print(seed,'mean budget',value['dynamic']['mean_candidates'],'delta',value['delta_vs_F11'])


if __name__=='__main__':main()

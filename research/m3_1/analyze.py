"""Recompute original clustering from saved candidates. No model forward calls.

Published internal40 are retrospective diagnostics ONLY. Rule grid evaluates
development/validation only. No offline timing is reported as GPU latency.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import statistics as st
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from medtrust.routing.cache import DirectedNLICache, MissingRelation
from medtrust.routing.calibration import StageCalibration, wilson_upper
from medtrust.routing.evaluation import evaluate_risks
from medtrust.routing.scoring import stage_features
from medtrust.upstream.vase import VaseSource
from research.m3_1.v2 import stability_signals, compute_decision, StabilityRule

EVIDENCE = ROOT/'outputs/m3/phase2_final/bundle/outputs/m3/phase2_20261201'
DEV = ROOT/'outputs/m2/gpu_run_20261130/retrieved/outputs/m2/gpu_run_20261130'
BUDGETS = {'3': (2, 0), 'probe5': (2, 2), '11': (5, 5), '21': (10, 10)}


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
def avg(values): return st.mean(values) if values else None


def ranks(values):
    return [sum(v < x for v in values)+(sum(v == x for v in values)-1)/2 for x in values]


def correlation(x, y):
    if len(x) < 3: return None
    a, b = avg(x), avg(y)
    denominator = math.sqrt(sum((v-a)**2 for v in x)*sum((v-b)**2 for v in y))
    return sum((u-a)*(v-b) for u, v in zip(x, y))/denominator if denominator else None


def metrics(rows, key='raw_risk'):
    valid = [r for r in rows if r.get(key) is not None]
    if not valid: return None
    records = [dict(sample_id=r['sample_id'], risk=r[key], error=r['error_proxy']) for r in valid]
    result = evaluate_risks(records, [])
    groups = [[r for r in records if r['risk'] == score] for score in sorted({r['risk'] for r in records})]
    result['unique_scores'] = len(groups)
    result['largest_tie'] = max(map(len, groups))
    result['cross_class_tied_pairs'] = sum(sum(r['error'] for r in g)*sum(not r['error'] for r in g) for g in groups)
    # Expected RCC under uniform random ordering WITHIN each score tie.
    cumulative = seen = 0; curve = []
    for group in groups:
        errors = sum(r['error'] for r in group)
        for j in range(1, len(group)+1):
            curve.append((cumulative+j*errors/len(group))/(seen+j))
        seen += len(group); cumulative += errors
    result['aurc_tie_expected'] = avg(curve)
    result['risk_coverage_tie_expected'] = curve
    result.pop('coverage'); result.pop('accepted_error_rate')  # rankings are not acceptance decisions
    return result


def candidates(record):
    if 'candidates' in record:
        return {r['request']['candidate_id']: r for r in record['candidates']}
    out = {}
    for group, prefix in [('primary', 'p'), ('original', 'o'), ('perturbed', 'v')]:
        items = [(t, lp) for ch in record['generation'][group]['chunks']
                 for t, lp in zip(ch['texts'], ch['token_logprobs'], strict=True)]
        out.update({f'{prefix}{i}': dict(text=t, logprobs=lp) for i, (t, lp) in enumerate(items)})
    return out


def ids_for(n, m): return ['p0']+[f'o{i}' for i in range(n)]+[f'v{i}' for i in range(m)]


def transition(old, current, pool):
    return {**stability_signals(old, current, pool), 'sample_id': old['sample_id'],
            'error_proxy': old['error_proxy'], 'cluster_count_delta': current['n_clusters']-old['n_clusters'],
            'signed_risk_delta': current['raw_risk']-old['raw_risk'] if old['VASE'] is not None else None}


def replay(records, labels, cluster, *, supplemental=None):
    cache = DirectedNLICache('2b65bccdedcead4bc685988bcc30153d4922a789:float32:'+VaseSource.commit)
    for record in records:
        assert record['status'] == 'passed' and record['simulated'] is False
        for call in record.get('nli_calls', record.get('nli', {}).get('calls', [])):
            cache.add_hashes(call['text1_sha256'], call['text2_sha256'], call['label'])
    if supplemental:
        assert supplemental['simulated'] is False and supplemental['fingerprint'] == cache.fingerprint
        for call in supplemental['relations']:
            cache.add_hashes(call['text1_sha256'], call['text2_sha256'], call['label'])
    rows = []; transitions = {k: [] for k in ('3_to_11', '11_to_21', 'probe5_to_11')}; missing = []
    checked_stages = 0; maximum_difference = 0.
    for record in records:
        pool = candidates(record); by_budget = {}
        for budget, (n, m) in BUDGETS.items():
            cids = ids_for(n, m)
            try:
                # Exact upstream subset clustering; never use full-run IDs as input.
                semantic = cluster([record['question']+' '+pool[c]['text'] for c in cids], cache,
                                   strict_entailment=False)
            except MissingRelation as error:
                missing.append(dict(sample_id=record['sample_id'], budget=budget, first_missing=list(error.args[0])))
                continue
            f = stage_features(semantic, [pool[c]['logprobs'] for c in cids[1:1+n]],
                               [pool[c]['logprobs'] for c in cids[1+n:]])
            f.update(sample_id=record['sample_id'], error_proxy=labels[record['sample_id']], budget=budget,
                     candidate_ids=cids, partition=dict(zip(cids, semantic)), n_clusters=len(set(semantic)),
                     primary_effective_length=len(pool['p0']['logprobs']),
                     primary_mean_token_logprob=avg(pool['p0']['logprobs']))
            by_budget[budget] = f; rows.append(f)
            oldstage = next((s for s in record.get('stages', []) if s['candidate_ids'] == cids), None)
            if oldstage:
                assert semantic == oldstage['semantic_ids']
                maximum_difference = max(maximum_difference, abs(f['raw_risk']-oldstage['features']['raw_risk']))
                checked_stages += 1
            elif budget == '21' and 'semantic_ids' in record:
                assert semantic == record['semantic_ids']
                maximum_difference = max(maximum_difference, abs(f['raw_risk']-record['scores']['VASE']))
        for a, b in [('3', '11'), ('11', '21'), ('probe5', '11')]:
            if a in by_budget and b in by_budget:
                transitions[f'{a}_to_{b}'].append(transition(by_budget[a], by_budget[b], pool))
    return rows, transitions, missing, dict(cache=cache.counts(), checked_saved_stages=checked_stages,
                                          maximum_saved_risk_difference=maximum_difference)


def summarize(rows, transitions, missing, equivalence):
    result = {'budgets': {}, 'transitions': {}, 'missing_prefixes': len(missing), 'equivalence': equivalence}
    for budget in BUDGETS:
        selected = [r for r in rows if r['budget'] == budget]
        features = {}
        for key in ['SE', 'normalized_SE', 'VASE', 'support', 'mean_token_logprob', 'mean_effective_length',
                    'primary_mean_token_logprob', 'primary_effective_length', 'n_clusters']:
            valid = [r for r in selected if r[key] is not None]
            features[key] = dict(spearman_error=correlation(ranks([r[key] for r in valid]),
                                                          ranks([r['error_proxy'] for r in valid])),
                                 mean_correct=avg([r[key] for r in valid if not r['error_proxy']]),
                                 mean_error=avg([r[key] for r in valid if r['error_proxy']]))
        signals = [{**r, 'lack_of_support': 1-r['support'], 'negative_logprob': -r['mean_token_logprob']}
                   for r in selected]
        result['budgets'][budget] = dict(n=len(selected), ranking=metrics(selected), features=features,
            single_signal_rankings={key: metrics(signals, key) for key in
                                   ('SE', 'lack_of_support', 'negative_logprob', 'mean_effective_length')})
    for name, values in transitions.items():
        fields = {}
        for key in ['js_original', 'js_perturbed', 'absolute_risk_delta', 'signed_risk_delta', 'support_delta', 'logprob_delta',
                    'cluster_count_delta', 'all_old_pair_flips']:
            valid = [r for r in values if r.get(key) is not None]
            fields[key] = dict(mean=avg([r[key] for r in valid]),
                               median=st.median([r[key] for r in valid]) if valid else None,
                               max=max([r[key] for r in valid], default=None),
                               spearman_error=correlation(ranks([r[key] for r in valid]),
                                                         ranks([r['error_proxy'] for r in valid])))
        result['transitions'][name] = dict(n=len(values), fields=fields,
            cases_with_old_pair_changes=sum(r['all_old_pair_flips'] > 0 for r in values),
            risk_increased=sum(r.get('signed_risk_delta') is not None and r['signed_risk_delta'] > 1e-12 for r in values),
            risk_decreased=sum(r.get('signed_risk_delta') is not None and r['signed_risk_delta'] < -1e-12 for r in values))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-output', type=Path, default=ROOT/'docs/m3_1_analysis.json')
    parser.add_argument('--private-output', type=Path, default=ROOT/'outputs/m3_1/analysis-private.json')
    args = parser.parse_args()
    source = VaseSource(ROOT/'external/VASE'); cluster = source.cluster_function()
    datasets = {'development': (DEV/'baseline', DEV/'green.json'),
                'validation': (EVIDENCE/'validation/collection', EVIDENCE/'validation-green.json'),
                'reported_internal40_retrospective': (EVIDENCE/'R1/collection', EVIDENCE/'internal-test-green.json')}
    public = dict(schema='medtrust.m3.1.offline_diagnosis.v1', simulated=False,
                  provenance='saved real M2/M3 candidates; zero new model forward calls',
                  source_commit='0a409f654ab83215f027a0efb526558896010448',
                  online_latency='NOT measured by replay; historical timing reported separately', cohorts={})
    private = {}; raw = {}; stored = {}
    for name, (directory, greenpath) in datasets.items():
        records = [read(p) for p in sorted(directory.glob('train-*.json'))]
        assert len(records) == {'development': 20, 'validation': 30, 'reported_internal40_retrospective': 40}[name]
        labels = {r['sample_id']: int(r['green_score'] < 1.) for r in read(greenpath)['results']}
        supplemental = read(ROOT/'outputs/m3/retrieved/outputs/m3/supplemental-nli.json') if name == 'development' else None
        rows, transitions, missing, equivalence = replay(records, labels, cluster, supplemental=supplemental)
        raw[name] = rows; stored[name] = records
        private[name] = dict(rows=rows, transitions=transitions, missing=missing)
        public['cohorts'][name] = summarize(rows, transitions, missing, equivalence)
        print(name, 'replayed', len(rows), 'prefixes; missing', len(missing), flush=True)
    artifact = read(EVIDENCE/'calibration.json')
    public['wilson'] = dict(target=artifact['max_error_proxy'], z=1.959963984540054,
                            required_zero_error_count=next(n for n in range(1, 1000) if wilson_upper(0, n) <= .2),
                            validation_proxy_correct=12, oracle_best_upper=wilson_upper(0, 12), stages={})
    public['pav'] = {}
    for stage, budget in [(1, '3'), (2, '11'), (3, '21')]:
        selected = [r for r in raw['validation'] if r['budget'] == budget]
        prefixes = []
        for threshold in sorted({r['raw_risk'] for r in selected}):
            group = [r for r in selected if r['raw_risk'] <= threshold]
            if len(group) < artifact['min_accepted']: continue
            errors = sum(r['error_proxy'] for r in group)
            prefixes.append(dict(n=len(group), errors=errors, empirical=errors/len(group), upper=wilson_upper(errors, len(group))))
        public['wilson']['stages'][str(stage)] = dict(min_empirical_prefix=min(prefixes, key=lambda r:r['empirical']),
            min_upper_prefix=min(prefixes, key=lambda r:r['upper']), threshold=artifact['stages'][str(stage)]['threshold'])
        calibration = StageCalibration(**artifact['stages'][str(stage)])
        for cohort in ('validation', 'reported_internal40_retrospective'):
            subset = [{**r, 'pav': calibration.calibrated_risk(r['raw_risk'])} for r in raw[cohort] if r['budget'] == budget]
            public['pav'].setdefault(cohort, {})[str(stage)] = dict(raw=metrics(subset), calibrated=metrics(subset, 'pav'))
            pairs = [(a, b) for a in subset if a['error_proxy'] for b in subset if not b['error_proxy']]
            public['pav'][cohort][str(stage)]['pair_changes'] = dict(
                raw_correct_order_new_tie=sum(a['raw_risk'] > b['raw_risk'] and a['pav'] == b['pav'] for a, b in pairs),
                raw_wrong_order_new_tie=sum(a['raw_risk'] < b['raw_risk'] and a['pav'] == b['pav'] for a, b in pairs),
                strict_reversals=sum((a['raw_risk']-b['raw_risk'])*(a['pav']-b['pav']) < 0 for a, b in pairs))
    # Exploratory grid uses ONLY development/validation and saved batch1 draws.
    # Results estimate candidate budgets, NOT online acceleration or acceptance.
    public['exploratory_budget_grid'] = []
    for js, delta, support in itertools.product((0., .02, .05), (0., .05, .1), (0., .2)):
        rule = StabilityRule(js, js, delta, support, .1)
        row = dict(js_limit=js, risk_delta_limit=delta, support_delta_limit=support, cohorts={})
        for name in ('development', 'validation'):
            transitions = private[name]['transitions']['probe5_to_11']
            stopped = [r for r in transitions if compute_decision(r, rule) == 'stop_stable']
            selected_ids = {r['sample_id'] for r in stopped}
            full = {r['sample_id']: r for r in raw[name] if r['budget'] == '21'}
            mid = {r['sample_id']: r for r in raw[name] if r['budget'] == '11'}
            total = len(stored[name])
            later = {r['sample_id']: r for r in private[name]['transitions']['11_to_21']}
            changes = [abs(mid[s]['raw_risk']-full[s]['raw_risk']) for s in selected_ids]
            row['cohorts'][name] = dict(eligible=len(transitions), stop_count=len(stopped), total=total,
                stopped_error_proxy_count=sum(r['error_proxy'] for r in stopped),
                estimated_mean_candidates=21-10*len(stopped)/total,
                mean_absolute_full_risk_delta=avg(changes), max_absolute_full_risk_delta=max(changes, default=None),
                later_old_partition_changed=sum(later[s]['all_old_pair_flips'] > 0 for s in selected_ids),
                later_support_changed=sum(later[s]['support_delta'] > 1e-12 for s in selected_ids),
                changed_old_partition_count=sum(r['all_old_pair_flips'] > 0 for r in stopped))
        public['exploratory_budget_grid'].append(row)
    public['grid_selection'] = 'none; incomplete probe relations and batch1→batch5 distribution change require validation'
    costs = {}
    for condition in ('B0', 'B1', 'B2', 'R0', 'R1', 'R2'):
        records = [read(p) for p in sorted((EVIDENCE/condition/'collection').glob('train-*.json'))]
        costs[condition] = dict(n=len(records), mean_online_s=avg([r['elapsed_ms']/1000 for r in records]),
            mean_generation_s=avg([r['telemetry']['generation_ms']/1000 for r in records]),
            mean_nli_s=avg([sum(s['nli_ms'] for s in r['stages'])/1000 for r in records]),
            mean_perturbation_s=avg([r['telemetry']['perturbation_ms']/1000 for r in records]),
            total_generate_calls=sum(r['telemetry']['completed_generate_calls'] for r in records),
            total_nli_forwards=sum(r['nli_actual_calls'] for r in records),
            total_candidates=sum(r['generated_candidates'] for r in records),
            stages={str(i): dict(n=sum(any(s['stage'] == i for s in r['stages']) for r in records),
                generation_and_perturbation_s=avg([s['generation_and_perturbation_ms']/1000 for r in records for s in r['stages'] if s['stage'] == i]),
                nli_s=avg([s['nli_ms']/1000 for r in records for s in r['stages'] if s['stage'] == i])) for i in (1, 2, 3)})
    public['historical_online_cost'] = costs
    public['limitations'] = ['GREEN is a report-comparison proxy, not medical truth',
        'all old internal40 labels are reported; excluded from new rule selection',
        'probe5 missing relations fail closed, not imputed',
        'development20, validation and internal saved candidates all use batch1 Stream; V2 batch5 still changes the draw profile',
        'same saved prefixes do not establish two-stage batch5 candidate or runtime equivalence',
        'PAV validation ranking is in-sample; ties use sample-id order AND tie-expected diagnostics',
        'Wilson after threshold search is pointwise, not a simultaneous coverage guarantee']
    write(args.public_output, public); write(args.private_output, private)
    print('WROTE', args.public_output.name, 'zero new model calls')


if __name__ == '__main__': main()

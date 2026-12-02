"""Aggregate real saved development/validation evidence without exposing cases.

No GPU inference, rule refitting, test labels, or replay-as-latency claims.
"""
import argparse
import json
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[2]
if '--source-root' in sys.argv:
    ROOT = Path(sys.argv[sys.argv.index('--source-root')+1]).resolve()
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.m3_1.study import features, read, route
from research.m3_1.v2 import answer_decision, stability_signals
from medtrust.routing.evaluation import evaluate_risks


def tied_curve(rows):
    """Expected error count for a uniform permutation within each score tie."""
    groups = []
    expected = []
    before_n = before_e = 0
    for score in sorted({r['risk'] for r in rows}):
        group = [r for r in rows if r['risk'] == score]
        n = len(group)
        errors = sum(r['error'] for r in group)
        for k in range(1, n+1):
            expected.append(dict(coverage=(before_n+k)/len(rows),
                                 risk=(before_e+k*errors/n)/(before_n+k)))
        before_n += n
        before_e += errors
        groups.append(dict(n=before_n, errors=before_e, coverage=before_n/len(rows),
                           error_rate=before_e/before_n, tie_size=n))
    boundaries = {}
    for target in (.25, .5, .75, 1.):
        lower = [g for g in groups if g['coverage'] <= target]
        upper = [g for g in groups if g['coverage'] >= target]
        # Interpolate expected error count, not error rate; no label tie-picking.
        wanted = target*len(rows)
        before_n = before_e = 0
        for group in groups:
            if wanted <= group['n']:
                mean = (group['errors']-before_e)/(group['n']-before_n)
                expected_error_rate = (before_e+(wanted-before_n)*mean)/wanted
                break
            before_n, before_e = group['n'], group['errors']
        boundaries[str(target)] = dict(lower=lower[-1] if lower else
            dict(n=0, errors=0, coverage=0., error_rate=None, tie_size=0),
            upper=upper[0], expected_random_tie_error_rate=expected_error_rate)
    return dict(unique_scores=len(groups), largest_tie=max(g['tie_size'] for g in groups),
                expected_tie_aurc=st.mean(r['risk'] for r in expected),
                expected_tie_rcc=expected, complete_group_boundaries=boundaries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('study-root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--source-root', type=Path)
    a = p.parse_args()
    root = a.study_root
    study = read(root/'study-r02-labeled/study.json')
    selected = read(root/'study-r02-labeled/selected-rules.json')['selected']
    labels = {(r['cohort'], r['seed'], r['sample_id']): r for r in
              read(root/'green-r01/labels.json')['results']}
    policies = [dict(name='F11C', kind='fixed11'), dict(name='F21C', kind='fixed21'),
                selected['probe'], selected['simple']]
    report = dict(status='passed', simulated=False, independent_test=False,
        interpretation='Development-selected rules; validation reused for calibration. GREEN is a proxy.',
        selection=study['selection'], seeds=[42, 20261201, 20261202],
        risk_target=.2, cohorts={}, methods={}, stage_change={})
    for cohort, count in [('development', 20), ('validation', 30)]:
        records = {}
        for seed in report['seeds']:
            rows = [read(x) for x in sorted((root/('collection-'+cohort)/f'seed-{seed}'/'D2C_FORCE21').glob('train-*.json'))]
            assert len(rows) == count and all(r['status'] == 'passed' for r in rows)
            records[seed] = rows
            changes = [stability_signals(r['stages'][0], r['stages'][1], r['candidates']) for r in rows]
            report['stage_change'].setdefault(cohort, {})[str(seed)] = dict(
                n=count, mean_abs_risk_delta=st.mean(c['absolute_risk_delta'] for c in changes),
                max_abs_risk_delta=max(c['absolute_risk_delta'] for c in changes),
                mean_js_original=st.mean(c['js_original'] for c in changes),
                mean_js_perturbed=st.mean(c['js_perturbed'] for c in changes),
                mean_support_delta=st.mean(c['support_delta'] for c in changes),
                mean_logprob_delta=st.mean(c['logprob_delta'] for c in changes),
                images_with_old_cluster_pair_flips=sum(c['all_old_pair_flips'] > 0 for c in changes))
        byimage = {}
        for seed, rows in records.items():
            for r in rows:
                byimage.setdefault(r['sample_id'], set()).add(labels[(cohort, seed, r['sample_id'])]['error_proxy'])
        report['cohorts'][cohort] = dict(independent_images=count, generated_seed_records=count*3,
            errors_by_seed={str(seed): sum(labels[(cohort, seed, r['sample_id'])]['error_proxy'] for r in rows)
                            for seed, rows in records.items()},
            images_with_cross_seed_proxy_label_change=sum(len(v) > 1 for v in byimage.values()),
            note='Answers can change across seeds; label changes alone do not prove evaluator errors.')
        for policy in policies:
            if policy is None:
                continue
            name = policy['name']
            for seed, rows in records.items():
                cal = read(root/'study-r02-labeled/calibration'/name/f'seed-{seed}.json')
                raw = {11: [], 21: []}
                calibrated = []
                original_fixed = []
                for r in rows:
                    count_, stage = route(r, policy)
                    item = dict(risk=stage['raw_risk'], error=labels[(cohort, seed, r['sample_id'])]['error_proxy'])
                    raw[count_].append(item)
                    original_fixed.append(dict(item, sample_id=r['sample_id'], risk=stage['fixed_scores']['VASE']))
                    mapping = cal['stages'].get(str(count_))
                    decision = answer_decision(item['risk'], mapping, fingerprint=cal['fingerprint'], stop_stage=count_)
                    assert decision['answer_action'] != 'accept'
                    if decision['calibrated_risk'] is not None:
                        calibrated.append(dict(item, risk=decision['calibrated_risk']))
                source = study['metrics'][name][cohort][str(seed)]
                budget = next((x['cohorts'][cohort][str(seed)] for x in study['grid']
                               if x['policy']['name'] == name), None)
                summary = dict(
                    budget=budget,
                    calibrated_metrics=source['calibrated_ranking'],
                    raw_single_budget_metrics=source['raw_single_budget_ranking'],
                    original_fixed_py_float32_single_budget_metrics=evaluate_risks(original_fixed, []) if policy['kind'].startswith('fixed') else None,
                    original_fixed_py_float32_ties=tied_curve(original_fixed) if policy['kind'].startswith('fixed') else None,
                    raw_by_stop=source['uncalibrated_ranking_by_stop'],
                    calibrated_ties=tied_curve(calibrated) if len(calibrated) == len(rows) else None,
                    raw_ties_by_stop={str(k): tied_curve(v) if v else None for k, v in raw.items()},
                    thresholds=source['calibration_thresholds'], acceptance_coverage=0., accepted_error_rate=None)
                report['methods'].setdefault(name, {}).setdefault(cohort, {})[str(seed)] = summary
    # Single-seed calibration has only12 proxy-correct validation images, even
    # before splitting into stopping strata. Pooling three seeds is forbidden.
    report['calibration_feasibility'] = dict(proxy_correct_per_validation_seed=12,
        zero_error_images_required_for_pointwise_wilson_target=16,
        all_thresholds_none=True, no_target_relaxation=True,
        note='Wilson diagnostic after rule/cutoff selection is not a uniform or clinical guarantee.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='passed', cohorts=report['cohorts'])))


if __name__ == '__main__':
    main()

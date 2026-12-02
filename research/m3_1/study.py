"""Saved real dev/validation analysis; replay budget is NOT online latency.

Select only on development evidence, fit stopping-path calibration on validation.
No old internal40 or official-test input is admitted by this script.
"""
import argparse
import itertools
import json
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[2]
if '--source-root' in sys.argv:ROOT=Path(sys.argv[sys.argv.index('--source-root')+1]).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.m3_1.v2 import StabilityRule,stability_signals,compute_decision
from research.m3_1.engine import simple_compute_decision
from research.m3_1.runtime import descriptor,execution_identity,write_json,sha
from research.m3_1.calibration import fit_policy
from medtrust.routing.evaluation import evaluate_risks
from medtrust.routing.calibration import StageCalibration


def read(path):return json.loads(Path(path).read_text())


def rules_grid():
    out=[]
    for js,delta,support in itertools.product((0.,.02,.05),(0.,.05,.1),(0.,.2)):
        out.append(dict(name=f'probe_js{js}_d{delta}_s{support}',kind='probe',
            rule=dict(js_original=js,js_perturbed=js,absolute_risk_delta=delta,support_delta=support,
                      logprob_delta=.1,max_pair_flip_fraction=0.)))
    for risk,support in itertools.product((0.,.2,.5,1.),(.8,1.)):
        out.append(dict(name=f'simple_r{risk}_s{support}',kind='simple',
                        rule=dict(risk_max=risk,support_min=support,logprob_min=-1.)))
    return out


def features(record):
    mid,full=record['stages']
    probe=record['probes'][0]
    signals=stability_signals(probe,mid,record['candidates'])
    return mid,full,signals


def route(record,policy):
    mid,full,signals=features(record)
    if policy['kind']=='probe':stop=compute_decision(signals,StabilityRule(**policy['rule']))=='stop_stable'
    elif policy['kind']=='simple':stop=simple_compute_decision(mid,policy['rule'])=='stop_simple_budget_rule'
    else:stop=policy['kind']=='fixed11'
    return (11,mid) if stop else (21,full)


def budget_summary(records,policy,labels):
    stopped=[];distances=[];errors=[]
    for r in records:
        count,f=route(r,policy)
        if count==11:
            stopped.append(r['sample_id']);distances.append(abs(f['raw_risk']-r['stages'][-1]['raw_risk']))
            key=(r['seed'],r['sample_id'])
            if key in labels:errors.append(labels[key]['error_proxy'])
    return dict(n=len(records),stop_count=len(stopped),estimated_mean_candidates=21-10*len(stopped)/len(records),
                mean_absolute_full_risk_delta=st.mean(distances) if distances else None,
                max_absolute_full_risk_delta=max(distances,default=None),stopped_error_proxy_count=sum(errors) if errors else None,
                stopped_labeled_count=len(errors),latency='not_measured_by_saved_candidate_replay')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path)
    for name in ('study-root','freeze','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--labels',type=Path)
    p.add_argument('--upstream',type=Path)
    a=p.parse_args();config=read(ROOT/'configs/m3_1_v2.json');freeze=read(a.freeze)
    cohorts={};labels={}
    if a.labels:
        labeldata=read(a.labels)
        if labeldata['status']!='passed':raise ValueError('Complete real GREEN labels required')
        for name in ('development','validation'):
            labels[name]={(r['seed'],r['sample_id']):r for r in labeldata['results'] if r['cohort']==name}
    else:labels={n:{} for n in ('development','validation')}
    for name,count in [('development',20),('validation',30)]:
        root=a.study_root/('collection-'+name);run=read(root/'run.json')
        if run['status']!='passed':raise ValueError('Real collection not complete')
        cohorts[name]={}
        for seed in config['seeds']:
            rows=[read(p) for p in sorted((root/f'seed-{seed}/D2C_FORCE21').glob('train-*.json'))]
            if len(rows)!=count or any(r['status']!='passed' or r['simulated'] is not False for r in rows):raise ValueError('Incomplete cohort')
            cohorts[name][seed]=rows
    policies=rules_grid();grid=[]
    for policy in policies:
        item=dict(policy=policy,cohorts={})
        for name,seeds in cohorts.items():
            item['cohorts'][name]={str(seed):budget_summary(rows,policy,labels[name]) for seed,rows in seeds.items()}
        grid.append(item)
    # Unlabelled teacher-fidelity screen registered for exploratory rule selection.
    # This does not change the 0.2 answer error target or establish medical truth.
    selected={};selection=[]
    for kind in ('probe','simple'):
        candidates=[]
        for item in grid:
            if item['policy']['kind']!=kind:continue
            metrics=list(item['cohorts']['development'].values())
            valid=all(m['stop_count']>=3 and m['max_absolute_full_risk_delta']<=.1 and
                      m['mean_absolute_full_risk_delta']<=.05 for m in metrics)
            if valid:candidates.append(item)
        if candidates:
            winner=min(candidates,key=lambda x:(st.mean(m['estimated_mean_candidates'] for m in x['cohorts']['development'].values()),x['policy']['name']))
            selected[kind]=winner['policy']
        else:selected[kind]=None
        selection.append(dict(kind=kind,passing_rules=len(candidates),selected=selected[kind]))
    report=dict(schema='medtrust.m3.1.dev_validation_study.v1',simulated=False,
        analysis_script_sha256=sha(Path(__file__)),
        collection_source_zip_sha256=sha(a.study_root/'source-r01.zip'),
        fitting_source_zip_sha256=sha(ROOT.with_suffix('.zip')) if ROOT.with_suffix('.zip').exists() else None,
        selection_data='development20 only, all three predeclared seeds; no internal40/official-test labels',
        selection_screen='at least3 stops/20 in each seed; mean absolute VASE teacher drift<=.05 and max<=.1',
        screen_interpretation='exploratory budget-fidelity constraint, not a clinical error-rate guarantee',
        online_latency='not inferred from replay; actual pilot/online reruns reported separately',
        labels_available=bool(a.labels),grid=grid,selection=selection,metrics={})
    controls=[dict(name='pilot_probe_exploratory',kind='probe',rule=dict(js_original=.02,js_perturbed=.02,
                   absolute_risk_delta=.05,support_delta=0.,logprob_delta=.1,max_pair_flip_fraction=0.)),
              dict(name='pilot_simple_exploratory',kind='simple',rule=dict(risk_max=.5,support_min=.8,logprob_min=-1.))]
    evaluation=[dict(name='F11C',kind='fixed11'),dict(name='F21C',kind='fixed21')]+controls+[x for x in selected.values() if x]
    report['exploratory_controls']='Original pilot probe/simple controls are evaluated even if selection screen rejects them; not promoted as effective rules'
    aug=None
    if a.labels:
        from medtrust.upstream.vase import VaseSource
        aug=VaseSource(a.upstream or ROOT/'external/VASE').metrics()['compute_aug']

    def evaluate(rows,accepted):
        if not rows:return None
        result=evaluate_risks(rows,accepted)
        values=[r['risk'] for r in rows];lo,hi=min(values),max(values)
        result['aug_green']=float(aug([(v-lo)/(hi-lo+1e-8) for v in values],[r['green_score'] for r in rows]))
        result['unique_scores']=len(set(values))
        result['matched_coverage_group_boundaries']={}
        groups=[]
        for cutoff in sorted(set(values)):
            subset=[r for r in rows if r['risk']<=cutoff]
            groups.append(dict(coverage=len(subset)/len(rows),errors=sum(r['error'] for r in subset),
                               n=len(subset),error_rate=sum(r['error'] for r in subset)/len(subset)))
        for target in (.25,.5,.75,1.):
            lower=[g for g in groups if g['coverage']<=target];upper=[g for g in groups if g['coverage']>=target]
            result['matched_coverage_group_boundaries'][str(target)]=dict(
                lower=lower[-1] if lower else dict(coverage=0.,n=0,errors=0,error_rate=None),
                upper=upper[0] if upper else None,latency='separate_real_online_measurement_required')
        return result
    for policy in evaluation:
        method='F11C' if policy['kind']=='fixed11' else 'F21C' if policy['kind']=='fixed21' else 'D2C' if policy['kind']=='probe' else 'D2NC'
        rulefile={'probe':policy.get('rule')} if policy['kind']=='probe' else {'simple':policy.get('rule')} if policy['kind']=='simple' else {}
        spec=descriptor(method,rulefile)
        for seed in config['seeds']:
            _,identity=execution_identity(config,freeze_sha=sha(a.freeze),manifest_sha=freeze['manifests']['validation'],
                split='validation',seed=seed,descriptor=spec,sample_ids=[r['sample_id'] for r in cohorts['validation'][seed]],role='development_validation_research')
            fp=identity['policy_fingerprint']
            if not a.labels:continue
            rows=[]
            for r in cohorts['validation'][seed]:
                count,f=route(r,policy);label=labels['validation'][(seed,r['sample_id'])]
                rows.append(dict(sample_id=r['sample_id'],seed=seed,split='validation',stop_count=count,
                                 raw_risk=f['raw_risk'],error=label['error_proxy']))
            import inspect
            extra={'labels_sha256':sha(a.labels)} if 'labels_sha256' in inspect.signature(fit_policy).parameters else {}
            cal=fit_policy(rows,policy_fingerprint=fp,validation_manifest_sha256=freeze['manifests']['validation'],**extra)
            write_json(a.output_dir/'calibration'/policy['name']/f'seed-{seed}.json',cal)
            for name,seeds in cohorts.items():
                calibrated=[];raw=[];accepted=[];strata={11:[],21:[]}
                for r in seeds[seed]:
                    count,f=route(r,policy);label=labels[name][(seed,r['sample_id'])];stage=cal['stages'].get(str(count))
                    item=dict(sample_id=r['sample_id'],risk=f['raw_risk'],error=label['error_proxy'],green_score=label['green_score'])
                    raw.append(item);strata[count].append(item)
                    if stage is None:continue
                    mapping=StageCalibration(stage=1 if count==11 else 2,threshold=stage['raw_accept_threshold'],fingerprint=fp,
                        n_accepted=stage['n_accepted'],error_upper_bound=stage['error_upper_bound'],
                        risk_knots=tuple(stage['risk_knots']),error_frequencies=tuple(stage['error_frequencies']))
                    calibrated.append({**item,'risk':mapping.calibrated_risk(item['risk'])})
                    if mapping.threshold is not None and item['risk']<=mapping.threshold:accepted.append(item['sample_id'])
                result=dict(uncalibrated_ranking_by_stop={str(k):evaluate(v,[]) for k,v in strata.items()},
                    calibrated_ranking=evaluate(calibrated,accepted) if len(calibrated)==len(raw) else None,
                    raw_single_budget_ranking=evaluate(raw,accepted) if policy['kind'].startswith('fixed') else None,
                    interpretation='validation fitting/selection data, not independent test' if name=='validation' else 'development data used in rule selection',
                    decision_measurement='offline application of validation-frozen map; original online records remain unverified',
                    calibration_thresholds={k:v['raw_accept_threshold'] if v else None for k,v in cal['stages'].items()})
                report['metrics'].setdefault(policy['name'],{}).setdefault(name,{})[str(seed)]=result
    write_json(a.output_dir/'study.json',report)
    write_json(a.output_dir/'selected-rules.json',dict(status='development_selected_not_confirmatory',selected=selected))
    print(json.dumps(dict(selection=selection,labels_available=bool(a.labels))))


if __name__=='__main__':main()

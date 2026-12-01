"""Report real M3 comparisons; refuse to attach labels to different answers."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from medtrust.routing.evaluation import evaluate_risks


def signature(record):
    return hashlib.sha256((record['question']+'\0'+record['primary_answer']).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-dir',type=Path,required=True)
    p.add_argument('--green',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    from medtrust.upstream.vase import VaseSource
    aug=VaseSource(Path('external/VASE')).metrics()['compute_aug']
    green=json.loads(a.green.read_text())
    if green['simulated'] is not False: raise ValueError('No simulated experiment labels')
    labels={r['sample_id']:r for r in green['results']}
    report={'simulated':False,'scope':'frozen internal image-disjoint test; patient independence not established',
        'green_sha256':hashlib.sha256(a.green.read_bytes()).hexdigest(),'conditions':{},
        'green_parse_warnings':[r['sample_id'] for r in labels.values() if r['status']!='passed']}
    saved={}
    for condition in ('B0','B1','B2','R0','R1','R2'):
        folder=a.runs_dir/condition/'collection'
        run=json.loads((folder/'run.json').read_text())
        if run['status']!='passed' or run['split']!='internal_test': raise ValueError('Incomplete true test collection')
        predictions={r['sample_id']:r for r in [json.loads(f.read_text()) for f in sorted(folder.glob('train-*.json'))]}
        if set(predictions)!=set(labels): raise ValueError('Unequal evaluated image sets')
        rows=[]; accepted=[]; costs=[]
        for sid,pred in predictions.items():
            g=labels[sid]
            if (pred['status']!='passed' or pred['simulated'] is not False or g['green_score'] is None or
                    g['question_answer_sha256']!=signature(pred)):
                raise ValueError('Missing GREEN or different answer; run additional offline GREEN')
            risk=pred['calibrated_risk'] if condition.startswith('R') else pred['raw_risk']
            if risk is None: raise ValueError('Cross-stage dynamic risks require frozen calibration')
            rows.append({'sample_id':sid,'risk':risk,'error':int(g['green_score']<1.0),'green':g['green_score']})
            if pred['accepted']: accepted.append(sid)
            costs.append(pred)
        metric=evaluate_risks(rows,accepted)
        raw=np.array([r['risk'] for r in rows]); scaled=(raw-raw.min())/(raw.max()-raw.min()+1e-8)
        metric['aug_official_101_points']=float(aug(scaled,np.array([r['green'] for r in rows])))
        # A diagnostic can separate isotonic tie effects from candidate-budget
        # effects, but only when every answer actually uses the same budget.
        if len({r['final_stage'] for r in costs})==1:
            raw_rows=[{'sample_id':sid,'risk':pred['raw_risk'],'error':int(labels[sid]['green_score']<1.0)}
                for sid,pred in predictions.items()]
            diagnostic=evaluate_risks(raw_rows,accepted)
            metric['single_stage_raw_diagnostic']={k:diagnostic[k] for k in
                ('auroc','auprc_average_precision','aurc_discrete_mean')}
        else:
            metric['single_stage_raw_diagnostic']=None
        metric.update(green_mean=statistics.mean(r['green'] for r in rows),
            generated_candidates=sum(r['generated_candidates'] for r in costs),
            generated_effective_tokens=sum(len(c['logprobs']) for r in costs for c in r['candidates']),
            generate_attempts=sum(r['telemetry']['generate_attempts'] for r in costs),
            nli_actual_calls=sum(r['nli_actual_calls'] for r in costs),
            real_latency_mean_ms=statistics.mean(r['elapsed_ms'] for r in costs),
            real_latency_median_ms=statistics.median(r['elapsed_ms'] for r in costs),
            real_latency_total_ms=sum(r['elapsed_ms'] for r in costs),
            generation_total_ms=sum(r['telemetry']['generation_ms'] for r in costs),
            perturbation_total_ms=sum(r['telemetry']['perturbation_ms'] for r in costs),
            image_prepare_total_ms=sum(r['telemetry']['prepare_ms'] for r in costs),
            nli_stage_total_ms=sum(s['nli_ms'] for r in costs for s in r['stages']),
            nli_forward_total_ms=sum(c['elapsed_ms'] for r in costs for c in r['nli_calls']),
            scoring_and_route_total_ms=sum(s['scoring_and_route_ms'] for r in costs for s in r['stages']),
            medgemma_peak_allocated_mib=max(r['telemetry']['peak_allocated_mib'] for r in costs),
            medgemma_peak_reserved_mib=max(r['telemetry']['peak_reserved_mib'] for r in costs),
            nli_peak_allocated_mib=max(c['peak_allocated_mib'] for r in costs for c in r['nli_calls']),
            nli_peak_reserved_mib=max(c['peak_reserved_mib'] for r in costs for c in r['nli_calls']),
            model_loading_and_warmup=[{k:s[k] for k in ('medgemma','nli','warmup_ms','selected_gpus')} for s in run['shards']],
            warmup_generated_candidates=sum(s['warmup_candidates'] for s in run['shards']),
            warmup_nli_forwards=sum(s['warmup_nli_forwards'] for s in run['shards']),
            worker_loop_total_ms_including_audit_writes=sum(s['measured_loop_ms'] for s in run['shards']),
            failures=0,answer_label_reuse='Verified identical question+primary-answer SHA256 for every condition',
            stage_counts={str(s):sum(r['final_stage']==s for r in costs) for s in (1,2,3)})
        report['conditions'][condition]=metric; saved[condition]=predictions
    for sid,r0 in saved['R0'].items():
        r1=saved['R1'][sid]
        for key in ('candidates','raw_risk','calibrated_risk','final_action','final_stage'):
            if r0[key]!=r1[key]: raise ValueError('Cached and uncached strategies differ: '+key)
        if [s['semantic_ids'] for s in r0['stages']]!=[s['semantic_ids'] for s in r1['stages']]:
            raise ValueError('Cache changed original clustering')
    report['R0_R1_equivalence']='All candidates, IDs, scores and routing actions match exactly'
    report['paired_measured_speed_ratio']={f'{x}/{y}':report['conditions'][x]['real_latency_total_ms']/report['conditions'][y]['real_latency_total_ms']
        for x,y in (('B0','B1'),('B0','R0'),('R0','R1'),('R1','R2'))}
    report['limitations']=['Single seed; small internal test; GREEN is an imperfect error proxy',
        'Paired per-image GPU assignment; concurrent workers and co-resident idle allocations disclosed',
        'Empirical validation calibration has no clinical risk guarantee']
    report['latency_boundary']='Image load through scoring/routing; excludes model load, warmup and audit JSON serialization/writes; worker-loop totals include audit writes'
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in report.items() if k!='conditions'}))


if __name__=='__main__': main()

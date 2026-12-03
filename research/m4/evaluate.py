"""Frozen independent confirmation metrics; no policy fitting or tuning here."""
import argparse,json,statistics as st,sys,hashlib
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[2];sys.path[:0]=[str(SOURCE),str(SOURCE/'src')]
from medtrust.routing.evaluation import evaluate_risks
from medtrust.routing.calibration import StageCalibration
from medtrust.upstream.vase import VaseSource
from research.m3_1.report_study import tied_curve
from research.m3_1.verify_online import compare_all_selected,paired_cost
from research.m3_1.runtime import write_json,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run=json.loads((a.run/'run.json').read_text());freeze=json.loads((a.run/'freeze.json').read_text());labels=json.loads((a.run/'green.json').read_text())
    assert run['status']=='passed' and labels['status']=='passed' and labels['freeze_sha256']==sha(a.run/'freeze.json')
    dataset={r['sample_id']:r for r in labels['results']};ids=sorted(dataset);methods=freeze['methods']
    records={m:{sid:json.loads((a.run/m/(sid+'.json')).read_text()) for sid in ids} for m in methods}
    checks=0;max_lp=max_fixed=0.;masked=0
    for sid in ids:
        full=records['F21C'][sid]
        for method in methods:
            r=records[method][sid]
            assert hashlib.sha256((r['question']+'\0'+r['primary_answer']).encode()).hexdigest()==dataset[sid]['question_answer_sha256']
            for cid,c in r['candidates'].items():
                reference=full['candidates'][cid];assert c['token_ids']==reference['token_ids']
                assert c['actual_seed']==reference['actual_seed'] and c['image_sha256']==reference['image_sha256']
                difference=max([abs(x-y) for x,y in zip(c['logprobs'],reference['logprobs'])],default=0.)
                assert difference<=1e-6;max_lp=max(max_lp,difference);_,nulls=compare_all_selected(c,reference);masked+=nulls;checks+=1
            if method!='DIRECT':
                baseline=records['F11C'][sid] if r['generated_candidates']==11 else full
                assert r['stages'][-1]['semantic_ids']==baseline['stages'][-1]['semantic_ids']
                assert abs(r['raw_ranking_score']-baseline['raw_ranking_score'])<=1e-9
                for stage in r['stages']+r['probes']:max_fixed=max(max_fixed,max(stage['fixed_absolute_differences'].values()))
    assert max_fixed<=1e-6
    aug=VaseSource(a.root/'external/VASE').metrics()['compute_aug']
    def metrics(rows,accepted):
        if not rows:return None
        result=evaluate_risks(rows,accepted);values=[r['risk'] for r in rows];lo,hi=min(values),max(values)
        result['aug_green']=float(aug([(x-lo)/(hi-lo+1e-8) for x in values],[r['green_score'] for r in rows]))
        result['tie_analysis']=tied_curve(rows);return result
    report=dict(status='passed',simulated=False,protocol='independent conservative official-test image groups',
        images=len(ids),seed=42,error_proxy_count=sum(r['error_proxy'] for r in dataset.values()),patient_independence='unknown',
        freeze_sha256=sha(a.run/'freeze.json'),GREEN_sha256=sha(a.run/'green.json'),no_test_tuning=True,
        equivalence=dict(candidate_record_checks=checks,max_effective_logprob_difference=max_lp,max_fixed_score_difference=max_fixed,null_special_slots_matched=masked),
        methods={},paired_latency_vs_F21C={},human_review='0/12, no medical truth claim')
    times={}
    for method in methods:
        rows=[records[method][sid] for sid in ids];elapsed=[r['elapsed_ms']/1000 for r in rows];times[method]=elapsed
        raw=[];cal=[];accepted=[];strata={11:[],21:[]}
        for sid,r in zip(ids,rows):
            label=dataset[sid];item=dict(sample_id=sid,error=label['error_proxy'],green_score=label['green_score'])
            if method=='DIRECT':raw.append(dict(item,risk=-st.mean(r['candidates']['p0']['logprobs'])))
            else:
                raw.append(dict(item,risk=r['raw_ranking_score']));strata[r['generated_candidates']].append(raw[-1])
                if r['calibrated_risk'] is not None:cal.append(dict(item,risk=r['calibrated_risk']))
                if r['answer_action']=='accept':accepted.append(sid)
        n=len(rows)
        report['methods'][method]=dict(n=n,failures=0,mean_e2e_s=st.mean(elapsed),median_e2e_s=st.median(elapsed),
            candidates=sum(r['generated_candidates'] for r in rows),generation_calls=sum(r['telemetry']['completed_generate_calls'] for r in rows),
            nli_forwards=sum(r['nli_actual_calls'] for r in rows),stopped_at11=sum(r['generated_candidates']==11 for r in rows),
            medgemma_peak_mib=max(r['telemetry']['peak_allocated_mib'] for r in rows),nli_peak_mib=max([r['nli_peak_allocated_mib'] for r in rows if r['nli_peak_allocated_mib'] is not None],default=None),
            mean_generation_s=st.mean(r['telemetry']['generation_ms']/1000 for r in rows),
            mean_perturbation_s=st.mean(r['telemetry']['perturbation_ms']/1000 for r in rows),
            mean_probe_nli_s=st.mean(sum(s['nli_ms'] for s in r['probes'])/1000 for r in rows),
            mean_total_nli_s=st.mean(sum(s['nli_ms'] for s in r['stages']+r['probes'])/1000 for r in rows),
            calibrated=metrics(cal,accepted) if len(cal)==n else None,
            raw_single_budget=metrics(raw,accepted) if method in ('F11C','F21C') else None,
            raw_by_stop={str(k):metrics(v,[]) for k,v in strata.items()},
            actual_accepted=len(accepted),actual_coverage=len(accepted)/n,strict_refusal_rate=1-len(accepted)/n,
            accepted_error_rate=sum(dataset[sid]['error_proxy'] for sid in accepted)/len(accepted) if accepted else None,
            direct_token_confidence_secondary=metrics(raw,[]) if method=='DIRECT' else None,
            direct_primary_risk_metrics=None if method=='DIRECT' else 'see calibrated/raw fields')
    # SE is the full fixed21 signal ablation, not another online generation.
    semap=json.loads((a.run/'se-validation-map.json').read_text())['mapping'];mapping=StageCalibration(**semap)
    se_raw=[];se_cal=[];accepted=[]
    for sid in ids:
        risk=records['F21C'][sid]['stages'][-1]['fixed_scores']['SE'];item=dict(sample_id=sid,error=dataset[sid]['error_proxy'],green_score=dataset[sid]['green_score'])
        se_raw.append(dict(item,risk=risk));se_cal.append(dict(item,risk=mapping.calibrated_risk(risk)))
        if mapping.threshold is not None and risk<=mapping.threshold:accepted.append(sid)
    report['methods']['SE']=dict(source='F21C same run score ablation; shared costs, not a standalone SE timing',
        raw=metrics(se_raw,accepted),calibrated=metrics(se_cal,accepted),actual_coverage=len(accepted)/len(ids),strict_refusal_rate=1-len(accepted)/len(ids),
        accepted_error_rate=sum(dataset[s]['error_proxy'] for s in accepted)/len(accepted) if accepted else None,
        shared_cost_reference='F21C',mean_e2e_s=report['methods']['F21C']['mean_e2e_s'])
    for m in methods:
        if m!='F21C':report['paired_latency_vs_F21C'][m]=paired_cost(times['F21C'],times[m])
    report['limitations']=['GREEN text proxy, not medical truth','patient independence unknown','only one confirmatory seed online','no retraining or test-driven rule changes','zero acceptance is not demonstrated reliability benefit']
    write_json(a.output,report);print(json.dumps(dict(status='passed',images=len(ids),error_proxy_count=report['error_proxy_count'],equivalence=report['equivalence'])))


if __name__=='__main__':main()

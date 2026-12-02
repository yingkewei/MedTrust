"""Verify real online validation against preserved full-candidate collections."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[2]
if '--source-root' in sys.argv:ROOT=Path(sys.argv[sys.argv.index('--source-root')+1]).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from medtrust.routing.evaluation import evaluate_risks
from research.m3_1.v2 import answer_decision


def read(p):return json.loads(Path(p).read_text())
def compare_all_selected(candidate,reference):
    a,b=candidate['selected_all_token_logprobs'],reference['selected_all_token_logprobs']
    assert len(a)==len(b)==len(candidate['token_ids'])==len(reference['token_ids'])
    differences=[];masked=0
    for index,(x,y) in enumerate(zip(a,b)):
        if x is None or y is None:
            # The preserved M2 adapter serializes nonfinite processed scores
            # (e.g. forced EOS/padding after an ended sequence) as JSON null.
            assert x is None and y is None
            assert candidate['token_ids'][index] in candidate['special_token_ids']
            assert reference['token_ids'][index] in reference['special_token_ids']
            masked+=1
        else:
            differences.append(abs(x-y))
    return max(differences,default=0.),masked
def quantile(values,q):
    values=sorted(values);position=(len(values)-1)*q;i=int(position)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(position-i)


def paired_cost(base,other):
    rng=random.Random(20261202);n=len(base);differences=[];ratios=[]
    for _ in range(2000):
        indices=[rng.randrange(n) for _ in range(n)]
        a=st.mean(base[i] for i in indices);b=st.mean(other[i] for i in indices)
        differences.append(a-b);ratios.append(a/b)
    return dict(mean_saved_s=st.mean(base)-st.mean(other),ratio_of_means=st.mean(base)/st.mean(other),
        paired_bootstrap95_saved_s=[quantile(differences,.025),quantile(differences,.975)],
        paired_bootstrap95_ratio=[quantile(ratios,.025),quantile(ratios,.975)],replicates=2000,
        unit='image',seed=20261202,interpretation='shared-GPU validation timing, not an isolated causal trial')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run-dir','reference-dir','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-root',type=Path);p.add_argument('--labels',type=Path)
    p.add_argument('--calibration-dir',type=Path);p.add_argument('--policy-map',type=Path)
    a=p.parse_args();run=read(a.run_dir/'run.json')
    assert run['status']=='passed' and run['failures']==0 and run['split']=='validation' and run['seeds']==[42]
    ids=run['selected_ids'];assert len(ids)==30
    methods={name:{r['sample_id']:r for r in [read(p) for p in (a.run_dir/'seed-42'/name).glob('train-*.json')]} for name in run['methods']}
    assert all(set(rows)==set(ids) for rows in methods.values())
    reference={r['sample_id']:r for r in [read(p) for p in (a.reference_dir/'seed-42'/'D2C_FORCE21').glob('train-*.json')]}
    max_lp=max_all_lp=max_score=max_reference_score=0.;candidate_checks=masked_special_checks=0
    for sid in ids:
        full=methods['F21C'][sid]
        for name,rows in [('source_r01_full',reference),*methods.items()]:
            r=rows[sid];assert r['status']=='passed' and r['simulated'] is False
            assert r['primary_answer']==full['primary_answer']
            for cid,c in r['candidates'].items():
                other=full['candidates'][cid]
                assert c['token_ids']==other['token_ids'],(sid,name,cid,'token drift')
                for key in ('actual_seed','config_seed','sampling_key','perturbation_seed','image_sha256','special_token_ids','text'):
                    assert c[key]==other[key],(sid,name,cid,key)
                assert len(c['logprobs'])==len(other['logprobs'])
                difference=max([abs(x-y) for x,y in zip(c['logprobs'],other['logprobs'])],default=0.)
                assert difference<=1e-6;max_lp=max(max_lp,difference);candidate_checks+=1
                all_difference,masked=compare_all_selected(c,other)
                assert all_difference<=1e-6;max_all_lp=max(max_all_lp,all_difference)
                masked_special_checks+=masked
            baseline=methods['F11C'][sid] if r['generated_candidates']==11 else full
            assert r['stages'][-1]['semantic_ids']==baseline['stages'][-1]['semantic_ids']
            difference=abs(r['raw_ranking_score']-baseline['raw_ranking_score']);assert difference<=1e-9
            max_score=max(max_score,difference)
            for stage in r['stages']+r['probes']:
                ref_difference=max(stage['fixed_absolute_differences'].values())
                assert ref_difference<=1e-6;max_reference_score=max(max_reference_score,ref_difference)
    labels={}
    if a.labels:
        data=read(a.labels);assert data['status']=='passed'
        labels={r['sample_id']:r for r in data['results'] if r['cohort']=='validation' and r['seed']==42}
        assert set(labels)==set(ids)
    policy_map=read(a.policy_map).get('evaluated_policies',{}) if a.policy_map else {}
    costs={};metrics={};times={}
    for name,byid in methods.items():
        rows=[byid[sid] for sid in ids];elapsed=[r['elapsed_ms']/1000 for r in rows];times[name]=elapsed
        costs[name]=dict(n=30,mean_e2e_s=st.mean(elapsed),median_e2e_s=st.median(elapsed),p90_e2e_s=quantile(elapsed,.9),
            candidates=sum(r['generated_candidates'] for r in rows),stopped_at11=sum(r['generated_candidates']==11 for r in rows),
            generation_calls=sum(r['telemetry']['completed_generate_calls'] for r in rows),
            nli_forwards=sum(r['nli_actual_calls'] for r in rows),
            mean_generation_s=st.mean(r['telemetry']['generation_ms']/1000 for r in rows),
            mean_perturbation_s=st.mean(r['telemetry']['perturbation_ms']/1000 for r in rows),
            mean_probe_nli_s=st.mean(sum(s['nli_ms'] for s in r['probes'])/1000 for r in rows),
            mean_total_nli_s=st.mean(sum(s['nli_ms'] for s in r['probes']+r['stages'])/1000 for r in rows),
            medgemma_peak_allocated_mib=max(r['telemetry']['peak_allocated_mib'] for r in rows),
            medgemma_peak_reserved_mib=max(r['telemetry']['peak_reserved_mib'] for r in rows),
            nli_peak_allocated_mib=max(r['nli_peak_allocated_mib'] for r in rows),
            nli_peak_reserved_mib=max(r['nli_peak_reserved_mib'] for r in rows),
            actual_answer_status={status:sum(r['answer_action']==status for r in rows) for status in ('accept','refuse','unverified')},
            effective_non_special_tokens=sum(len(c['logprobs']) for r in rows for c in r['candidates'].values()),
            token_slots_including_padding=sum(len(c['token_ids']) for r in rows for c in r['candidates'].values()),
            autoregressive_steps_across_chunks=sum(len(call['generation']['chunks'][0]['token_ids'][0])
                for r in rows for call in r['telemetry']['generation_calls']))
        costs[name]['by_actual_budget']={}
        for budget in (11,21):
            subset=[r for r in rows if r['generated_candidates']==budget]
            if not subset:continue
            costs[name]['by_actual_budget'][str(budget)]=dict(n=len(subset),
                mean_e2e_s=st.mean(r['elapsed_ms']/1000 for r in subset),
                mean_F21C_same_images_s=st.mean(methods['F21C'][r['sample_id']]['elapsed_ms']/1000 for r in subset),
                nli_forwards=sum(r['nli_actual_calls'] for r in subset))
        if not labels:continue
        raw=[];f32=[];calibrated=[];accepted=[];posthoc={x:0 for x in ('accept','refuse','unverified')}
        strata={11:[],21:[]}
        cal=None
        if a.calibration_dir:
            cal=read(a.calibration_dir/policy_map.get(name,name)/'seed-42.json')
        for r in rows:
            sid=r['sample_id'];label=labels[sid]
            assert label['question_answer_sha256']==hashlib.sha256((r['question']+'\0'+r['primary_answer']).encode()).hexdigest()
            item=dict(sample_id=sid,risk=r['raw_ranking_score'],error=label['error_proxy'],green_score=label['green_score'])
            raw.append(item);strata[r['generated_candidates']].append(item)
            f32.append({**item,'risk':r['stages'][-1]['fixed_scores']['VASE']})
            if cal:
                assert cal['fingerprint']==r['policy_fingerprint']
                stage=cal['stages'].get(str(r['generated_candidates']))
                decision=answer_decision(item['risk'],stage,fingerprint=r['policy_fingerprint'],stop_stage=r['generated_candidates'])
                posthoc[decision['answer_action']]+=1
                if decision['calibrated_risk'] is not None:calibrated.append({**item,'risk':decision['calibrated_risk']})
                if decision['answer_action']=='accept':accepted.append(sid)
        metrics[name]=dict(raw_by_stop={str(k):evaluate_risks(v,[]) if v else None for k,v in strata.items()},
            raw_single_budget=evaluate_risks(raw,[]) if name.startswith('F') else None,
            original_fixed_py_float32_single_budget=evaluate_risks(f32,[]) if name.startswith('F') else None,
            calibrated=evaluate_risks(calibrated,accepted) if len(calibrated)==30 else None,
            posthoc_calibration_status=posthoc if cal else None,
            interpretation='GREEN proxy, validation calibration/research data; not independent confirmatory evaluation')
    comparisons={name:paired_cost(times['F21C'],values) for name,values in times.items() if name!='F21C'}
    report=dict(status='passed',simulated=False,images=30,online_case_runs=run['completed'],seed=42,
        candidate_record_checks=candidate_checks,max_logprob_difference=max_lp,max_risk_difference=max_score,
        max_all_selected_token_logprob_difference=max_all_lp,
        matched_null_special_token_slots=masked_special_checks,
        max_original_fixed_py_difference=max_reference_score,
        actual_tokens_match_across_methods_and_source_versions=True,source_version_comparison='r02 online versus r01 full collection',
        costs=costs,paired_cost_vs_F21C=comparisons,metrics=metrics,
        actual_decisions='Preserved online status; calibration application below is separately labelled posthoc',
        independent_test=False,medical_ground_truth=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
    print(json.dumps(dict(status='passed',costs=costs,comparisons=comparisons)))


if __name__=='__main__':main()

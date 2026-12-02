"""Validate REAL pilot evidence. Forced paths never become efficacy results."""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
if '--source-root' in sys.argv:
    ROOT=Path(sys.argv[sys.argv.index('--source-root')+1]).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.m3_1.v2 import SamplingPlan
from research.m3_1.runtime import write_json


def verify(directory):
    run=json.loads((directory/'run.json').read_text());assert run['status']=='passed' and run['failures']==0
    assert run['role']=='engineering_pilot' and len(run['selected_ids'])==6 and run['seeds']==[42]
    records={}
    for method in run['methods']:
        records[method]={r['sample_id']:r for r in [json.loads(p.read_text()) for p in (directory/'seed-42'/method).glob('train-*.json')]}
        assert set(records[method])==set(run['selected_ids'])
    max_probability_difference=max_risk_difference=max_reference_difference=0.;comparisons=0
    for sid in run['selected_ids']:
        full=records['F21C'][sid]
        for name, cases in records.items():
            r=cases[sid]
            assert r['status']=='passed' and r['simulated'] is False and r['answer_action']=='unverified'
            assert r['generated_candidates']==len(r['candidates'])
            if name in ('F11C','D2C_FORCE11'):assert r['generated_candidates']==11
            if name in ('F21','F21C','D2C_FORCE21'):assert r['generated_candidates']==21
            if name=='D2NC':assert not r['probes'] and r['probe_enabled'] is False
            plan=SamplingPlan(sid,42)
            expected_seeds={cid:c.actual_seed for c in plan.chunks for cid in c.candidate_ids}
            for cid,candidate in r['candidates'].items():
                other=full['candidates'][cid]
                assert candidate['actual_seed']==expected_seeds[cid]
                assert candidate['token_ids']==other['token_ids'],(sid,name,cid,'token mismatch')
                assert candidate['image_sha256']==other['image_sha256']
                assert candidate['perturbation_seed']==other['perturbation_seed']
                assert candidate['text']==other['text']
                assert len(candidate['logprobs'])==len(other['logprobs'])
                delta=max([abs(a-b) for a,b in zip(candidate['logprobs'],other['logprobs'])],default=0.)
                assert delta<=1e-6,(sid,name,cid,'LogProb mismatch',delta)
                max_probability_difference=max(max_probability_difference,delta);comparisons+=1
            reference=records['F11C'][sid] if r['generated_candidates']==11 else full
            assert r['stages'][-1]['semantic_ids']==reference['stages'][-1]['semantic_ids']
            delta=abs(r['raw_ranking_score']-reference['raw_ranking_score'])
            assert delta<=1e-9;max_risk_difference=max(max_risk_difference,delta)
            for stage in r['stages']+r['probes']:
                maximum=max(stage['fixed_absolute_differences'].values())
                assert maximum<=1e-6;max_reference_difference=max(max_reference_difference,maximum)
            expected_calls=3 if r['generated_candidates']==11 else 5
            assert r['telemetry']['completed_generate_calls']==expected_calls
            emitted=[cid for call in r['telemetry']['generation_calls'] for cid in call['candidate_ids']]
            assert len(set(emitted))==len(emitted)==r['generated_candidates']
    costs={}
    for name,cases in records.items():
        rows=list(cases.values())
        costs[name]=dict(n=6,interpretation='engineering_path_only' if 'FORCE' in name else 'exploratory_dev_only',
            stopped_at11=sum(r['generated_candidates']==11 for r in rows),
            mean_e2e_s=statistics.mean(r['elapsed_ms']/1000 for r in rows),
            median_e2e_s=statistics.median(r['elapsed_ms']/1000 for r in rows),
            candidates=sum(r['generated_candidates'] for r in rows),
            generation_calls=sum(r['telemetry']['completed_generate_calls'] for r in rows),
            nli_forwards=sum(r['nli_actual_calls'] for r in rows),
            mean_generation_s=statistics.mean(r['telemetry']['generation_ms']/1000 for r in rows),
            mean_perturbation_s=statistics.mean(r['telemetry']['perturbation_ms']/1000 for r in rows),
            mean_probe_nli_s=statistics.mean(sum(p['nli_ms'] for p in r['probes'])/1000 for r in rows),
            mean_total_nli_s=statistics.mean(sum(p['nli_ms'] for p in r['probes']+r['stages'])/1000 for r in rows),
            medgemma_peak_allocated_mib=max(r['telemetry']['peak_allocated_mib'] for r in rows),
            medgemma_peak_reserved_mib=max(r['telemetry']['peak_reserved_mib'] for r in rows),
            nli_peak_allocated_mib=max(r['nli_peak_allocated_mib'] for r in rows),
            nli_peak_reserved_mib=max(r['nli_peak_reserved_mib'] for r in rows))
    return dict(status='passed',simulated=False,images=6,conditions=len(records),case_runs=run['completed'],
        candidate_comparisons=comparisons,actual_token_ids_match=True,image_and_perturbation_states_match=True,
        semantic_ids_match=True,max_logprob_difference=max_probability_difference,max_risk_difference=max_risk_difference,
        max_fixed_py_score_difference=max_reference_difference,costs=costs,
        answer_acceptance='all_unverified',algorithm_efficacy='not_established_by_engineering_pilot',
        warmup_candidates=run['warmup_candidates'],warmup_generate_calls=run['warmup_generate_calls'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-root',type=Path)
    a=p.parse_args();report=verify(a.run_dir);write_json(a.output,report)
    print(json.dumps(report))


if __name__=='__main__':main()

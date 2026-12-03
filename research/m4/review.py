"""Additional integrity and service-latency accounting, without policy fitting.

The frozen confirmation/evaluator remain unchanged. This adds checks and makes
explicit that their historical mean_e2e_s field measures the inference core.
Only aggregate data are written to the public report.
"""
import argparse
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

SOURCE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(SOURCE),str(SOURCE/'src')]
from research.m3_1.verify_online import compare_all_selected,paired_cost,quantile
from research.m3_1.runtime import sha,write_json


def review(run):
    metrics=json.loads((run/'metrics.json').read_text())
    state=json.loads((run/'run.json').read_text())
    freeze=json.loads((run/'freeze.json').read_text())
    assert metrics['status']==state['status']=='passed'
    assert metrics['simulated'] is False and state['failures']==0
    methods=freeze['methods'];records={}
    for method in methods:
        records[method]={p.stem:json.loads(p.read_text()) for p in sorted((run/method).glob('*.json'))}
    ids=sorted(records['F21C']);assert len(ids)==metrics['images']==117
    assert state['completed']==len(ids)*len(methods)==585
    assert all(sorted(rows)==ids for rows in records.values())
    checks=0;all_lp=0.;nulls=0
    for sid in ids:
        full=records['F21C'][sid]
        for method in methods:
            record=records[method][sid]
            assert record['status']=='passed' and record['simulated'] is False
            assert record['primary_answer']==full['primary_answer']
            assert record['seed']==42 and record['condition']==method
            assert len(record['candidates'])==record['generated_candidates']
            for cid,c in record['candidates'].items():
                other=full['candidates'][cid]
                for key in ('token_ids','actual_seed','config_seed','sampling_key','perturbation_seed','image_sha256','special_token_ids','text'):
                    assert c[key]==other[key],(sid,method,cid,key)
                assert len(c['logprobs'])==len(other['logprobs'])
                assert max((abs(x-y) for x,y in zip(c['logprobs'],other['logprobs'])),default=0.)<=1e-6
                difference,masked=compare_all_selected(c,other)
                assert difference<=1e-6
                all_lp=max(all_lp,difference);nulls+=masked;checks+=1
            assert record['request_wall_ms']>=record['elapsed_ms']
    result=dict(schema='medtrust.m4.confirmation_review.v1',status='passed',simulated=False,
        frozen_metrics_sha256=sha(run/'metrics.json'),freeze_sha256=sha(run/'freeze.json'),
        images=117,seed=42,actual_online_requests=585,
        integrity=dict(candidate_comparisons=checks,max_all_selected_logprob_difference=all_lp,matched_special_null_slots=nulls,
            shared_primary_answers_verified=True,token_ids_seeds_perturbations_verified=True),
        timing_definition=dict(inference_core='elapsed_ms: preparation, generation, perturbation, NLI, routing and scoring',
            service_wall='request_wall_ms: reference-free driver request through HTTP completion; includes admission waits',
            excludes='model load reported separately; GREEN offline; no offline replay timing used'),
        methods={},paired_service_wall_vs_F21C={},limitations=metrics['limitations'])
    wall={}
    for method in methods:
        rows=[records[method][sid] for sid in ids]
        values=[r['request_wall_ms']/1000 for r in rows];wall[method]=values
        result['methods'][method]=dict(n=len(rows),mean_inference_core_s=st.mean(r['elapsed_ms']/1000 for r in rows),
            mean_service_wall_s=st.mean(values),median_service_wall_s=st.median(values),p90_service_wall_s=quantile(values,.9),
            admission_busy_replies=sum(r['admission_busy_replies'] for r in rows),
            policy_actions={name:sum(r['answer_action']==name for r in rows) for name in ('accept','refuse','unverified')},
            actual_acceptance=metrics['methods'][method]['actual_coverage'],
            strict_UI_refusal_fraction=1-metrics['methods'][method]['actual_coverage'],
            direct_policy_note='Direct action is unverified; strict UI would hide it. Not a learned refusal policy.' if method=='DIRECT' else None)
    for method in methods:
        if method!='F21C':
            comparison=paired_cost(wall['F21C'],wall[method])
            comparison['interpretation']='Shared-GPU official-test request timing; not an isolated causal trial.'
            result['paired_service_wall_vs_F21C'][method]=comparison
    # Seal raw evidence by hash without exporting case content or identifiers.
    inventory={str(p.relative_to(run)):sha(p) for p in sorted(run.rglob('*.json')) if p.name not in ('review.json','evidence-inventory.json')}
    result['evidence_files']=len(inventory)
    result['evidence_inventory_sha256']=hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest()
    return result,inventory


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result,inventory=review(args.run)
    write_json(args.run/'evidence-inventory.json',inventory);write_json(args.output,result)
    print(json.dumps(dict(status=result['status'],images=result['images'],checks=result['integrity'])))

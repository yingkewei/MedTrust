"""Isolated official GREEN evaluation after frozen online test inference."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[2];sys.path[:0]=[str(SOURCE),str(SOURCE/'src')]
from research.m3_1.runtime import configure_v2_runtime,write_json,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--references',type=Path,required=True)
    a=p.parse_args();configure_v2_runtime(a.root)
    freeze=json.loads((a.run/'freeze.json').read_text());run=json.loads((a.run/'run.json').read_text())
    assert freeze['status']=='frozen_before_test_inference_and_GREEN' and run['status']=='passed' and not (a.run/'green.json').exists()
    references=json.loads(a.references.read_text())['references'];methods=freeze['methods']
    for ref in references:
        records=[json.loads((a.run/m/(ref['sample_id']+'.json')).read_text()) for m in methods]
        assert all(r['status']=='passed' and not r['simulated'] and r['question']==ref['question'] for r in records)
        # Exact primary Token identity permits a SINGLE shared GREEN input.
        primary=records[0]['candidates']['p0']
        assert all(r['candidates']['p0']['token_ids']==primary['token_ids'] and r['primary_answer']==records[0]['primary_answer'] for r in records)
    import torch
    from green_score import GREEN
    from medtrust.models.artifacts import verify_local_snapshot
    if torch.cuda.device_count()!=1 or '4070 Ti SUPER' not in torch.cuda.get_device_name(0) or torch.cuda.mem_get_info(0)[0]<15360*2**20:raise RuntimeError('Need a free approved4070 for original GREEN FP16')
    model=a.root/'models_cache/GREEN-RadLlama2-7b-832389d56bbd'
    if not model.exists():
        matches=[x for x in (a.root/'models_cache').iterdir() if x.is_dir() and '832389' in x.name];assert len(matches)==1;model=matches[0]
    revision='832389d56bbd45a36bbd61dfa4f0be76e99f1dad';verify_local_snapshot(model,'StanfordAIMI/GREEN-RadLlama2-7b',revision)
    tick=time.perf_counter();scorer=GREEN(model_name=str(model),output_dir=str(a.run/'green-private'),compute_summary_stats=False);scorer.batch_size=1
    load_s=time.perf_counter()-tick;results=[];torch.cuda.reset_peak_memory_stats()
    for ref in references:
        record=json.loads((a.run/'F21C'/(ref['sample_id']+'.json')).read_text());tick=time.perf_counter()
        _,_,scores,_,_=scorer([ref['question']+' '+ref['reference_answer']],[ref['question']+' '+record['primary_answer']])
        torch.cuda.synchronize();value=float(scores[0]);analysis=scorer.completions[0]
        assert 0<=value<=1 and all('['+s+']:' in analysis for s in ('Clinically Significant Errors','Matched Findings'))
        results.append(dict(sample_id=ref['sample_id'],green_score=value,error_proxy=int(value<1),green_analysis=analysis,
            question_answer_sha256=hashlib.sha256((ref['question']+'\0'+record['primary_answer']).encode()).hexdigest(),elapsed_s=time.perf_counter()-tick))
        write_json(a.run/'green.progress.json',dict(status='running',completed=len(results),results=results))
        print('GREEN_REAL',len(results),flush=True)
    write_json(a.run/'green.json',dict(status='passed',simulated=False,revision=revision,freeze_sha256=sha(a.run/'freeze.json'),references_sha256=sha(a.references),
        model_calls=len(results),load_s=load_s,results=results,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        original_precision='float16',limitation='Report-text proxy applied to VQA, not medical truth'))


if __name__=='__main__':main()

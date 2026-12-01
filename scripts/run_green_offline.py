"""Offline GREEN only: references never enter the online generation runner."""
import argparse,hashlib,json,os,sys,traceback
from pathlib import Path
from time import perf_counter
os.environ['HF_ENDPOINT']='https://huggingface.co'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--references',type=Path,required=True)
    p.add_argument('--baseline-dir',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--min-free-mib',type=int,default=15360)
    p.add_argument('--context',choices=('development','validation','internal_test'),default='development')
    p.add_argument('--observe-batches',action='store_true')
    a=p.parse_args()
    from medtrust.runtime_paths import configure_runtime
    configure_runtime(Path(__file__).resolve().parents[1])
    report={'status':'error','simulated':False,'test_type':'real_green_offline_'+a.context,
            'model_id':'StanfordAIMI/GREEN-RadLlama2-7b','revision':'832389d56bbd45a36bbd61dfa4f0be76e99f1dad'}
    try:
        import torch
        from green_score import GREEN
        from medtrust.models.artifacts import verify_local_snapshot
        if torch.cuda.device_count()!=1: raise ValueError('Expose exactly one explicitly selected idle GREEN GPU')
        os.environ['LOCAL_RANK']='0'
        torch.cuda.set_device(0)
        if a.min_free_mib<14294: raise ValueError('GREEN preflight below measured M2 peak plus 256 MiB margin')
        if torch.cuda.mem_get_info(0)[0]<a.min_free_mib*2**20: raise ValueError('GREEN FP16 needs a sufficiently free 16GB GPU')
        verify_local_snapshot(a.model_dir,report['model_id'],report['revision'])
        source=json.loads(a.references.read_text(encoding='utf-8'))
        refs,hyps,ids=[],[],[]
        prediction_signatures={}
        missing=[]
        for r in source['references']:
            path=a.baseline_dir/(r['sample_id']+'.json')
            prediction=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
            if prediction is None or prediction.get('status')!='passed':
                missing.append(r['sample_id'])
                continue
            if prediction['question']!=r['question']: raise ValueError('Reference/prediction question mismatch')
            ids.append(r['sample_id'])
            refs.append(r['question']+' '+r['reference_answer'])
            hyps.append(r['question']+' '+prediction['primary_answer'])
            prediction_signatures[r['sample_id']]=hashlib.sha256((r['question']+'\0'+prediction['primary_answer']).encode()).hexdigest()
        if not ids: raise ValueError('No real baseline predictions are available for GREEN')
        torch.cuda.reset_peak_memory_stats()
        started=perf_counter()
        scorer=GREEN(model_name=str(a.model_dir),output_dir=str(a.output.parent),compute_summary_stats=False)
        scorer.batch_size=1
        torch.cuda.synchronize()
        load_ms=(perf_counter()-started)*1000
        load_peak=torch.cuda.max_memory_allocated()/2**20
        report.update(load_ms=load_ms,load_peak_allocated_mib=load_peak)
        batch_calls=[]
        if a.observe_batches:
            original_response=scorer.get_response
            def observed_response(batch):
                index=sum(c.get('completed',0) for c in batch_calls)
                call={'sample_ids':ids[index:index+len(batch['prompt'])],'status':'error','completed':0}
                t=perf_counter()
                try:
                    responses=original_response(batch)
                    torch.cuda.synchronize()
                    call.update(status='passed',completed=len(responses),responses=responses)
                    return responses
                except Exception as error:
                    call.update(error_type=type(error).__name__,error=str(error))
                    raise
                finally:
                    call.update(elapsed_ms=(perf_counter()-t)*1000,
                        cumulative_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        cumulative_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                    batch_calls.append(call)
                    partial=a.output.with_suffix('.progress.tmp')
                    partial.write_text(json.dumps({'simulated':False,'revision':report['revision'],
                        'batch_calls':batch_calls},indent=2),encoding='utf-8')
                    partial.replace(a.output.with_suffix('.progress.json'))
            scorer.get_response=observed_response
        torch.cuda.reset_peak_memory_stats()
        started=perf_counter()
        _,_,scores,_,df=scorer(refs,hyps)
        torch.cuda.synchronize()
        elapsed_ms=(perf_counter()-started)*1000
        rows=[]
        for sample_id,score,analysis in zip(ids,scores,scorer.completions):
            valid=score is not None and __import__('math').isfinite(float(score)) and 0<=float(score)<=1
            structured=all(('['+category+']:') in analysis for category in ('Clinically Significant Errors','Matched Findings'))
            rows.append({'sample_id':sample_id,'green_score':float(score) if valid else None,
                         'question_answer_sha256':prediction_signatures[sample_id],
                         'status':('passed' if structured else 'parse_warning') if valid else 'parse_error',
                         'parser_structure':'recognized' if structured else 'missing_required_sections',
                         'green_analysis':analysis})
        report.update(status='passed' if all(r['status']=='passed' for r in rows) and not missing else 'completed_with_errors',
                      dataset_revision=source['dataset_revision'],requested=len(source['references']),
                      references_sha256=hashlib.sha256(a.references.read_bytes()).hexdigest(),
                      min_free_mib=a.min_free_mib,
                      evaluated=len(ids),missing_predictions=missing,results=rows,batch_size=1,
                      dtype='float16',max_length=2048,summary_stats=False,load_ms=load_ms,
                      load_peak_allocated_mib=load_peak,elapsed_ms=elapsed_ms,
                      num_model_calls=len(ids),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      batch_calls=batch_calls,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      limitation='Radiology-report proxy applied to short VQA; not clinical ground truth')
    except Exception as error:
        report.update(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        if 'batch_calls' in locals():
            report.update(batch_calls=batch_calls,num_model_calls_attempted=len(batch_calls),
                num_model_calls_completed=sum(c['status']=='passed' for c in batch_calls))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','simulated','test_type')}))
    return 0 if report['status']=='passed' else 1


if __name__=='__main__': raise SystemExit(main())

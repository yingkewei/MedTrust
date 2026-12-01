"""Real fixed VASE 1+10+10 development baseline. Explicit GPUs required; no fallback."""
import argparse,hashlib,json,os,sys,traceback
from pathlib import Path
from time import perf_counter
os.environ['HF_ENDPOINT']='https://huggingface.co'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def write_json(path,data):
    partial=path.with_suffix('.tmp')
    partial.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    partial.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--medgemma-dir',type=Path,required=True)
    p.add_argument('--nli-dir',type=Path,required=True)
    p.add_argument('--upstream',type=Path,default=Path('external/VASE'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--batch-size',type=int,choices=[1,2,5,10],default=1)
    p.add_argument('--score-mode',choices=['stream','full'],default='stream')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    from medtrust.runtime_paths import configure_runtime
    configure_runtime(Path(__file__).resolve().parents[1])
    from PIL import Image
    import torch
    from medtrust.data.development import load_development_manifest
    from medtrust.models.medgemma import MedGemmaModel
    from medtrust.models.nli import DebertaNLI
    from medtrust.randomness import derive_seed
    from medtrust.schemas import GenerationConfig
    from medtrust.scoring.fixed import score_candidates,validate_budget
    from medtrust.upstream.vase import VaseSource
    from medtrust.provenance import source_fingerprint
    development=load_development_manifest(a.manifest)
    validate_budget(1,10,10)
    if torch.cuda.device_count()!=2: raise ValueError('Expose exactly two explicitly selected GPUs for MedGemma and NLI')
    if torch.cuda.mem_get_info(0)[0]<12*2**30: raise ValueError('MedGemma GPU is not sufficiently free')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    source=VaseSource(a.upstream)
    lib=source.algorithms()
    adapter=MedGemmaModel(a.medgemma_dir,revision='290cda5eeccbee130f987c4ad74a59ae6f196408',device='cuda:0',profile='vase')
    nli=DebertaNLI(a.nli_dir,upstream=source,device='cuda:1')
    run={'status':'running','simulated':False,'test_type':'real_fixed_vase_development',
         'selected_gpus':os.environ.get('CUDA_VISIBLE_DEVICES'),
         'seed':a.seed,'batch_size':a.batch_size,'score_mode':a.score_mode,'budget':[1,10,10],
         'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'implementation_sha256':source_fingerprint(),
         'upstream_commit':source.commit,'medgemma':adapter.runtime_info,'nli':nli.runtime,
         'requested':len(development['samples']),'completed':0,'failures':0}
    config_fingerprint=hashlib.sha256(json.dumps({k:run[k] for k in ('seed','batch_size','score_mode','manifest_sha256','script_sha256','implementation_sha256','upstream_commit')},sort_keys=True).encode()).hexdigest()
    run['configuration_sha256']=config_fingerprint
    if (a.output_dir/'run.json').exists():
        previous=json.loads((a.output_dir/'run.json').read_text(encoding='utf-8'))
        if not a.resume or previous.get('configuration_sha256')!=config_fingerprint:
            raise ValueError('Resume requires identical frozen inputs, implementation and parameters')
    write_json(a.output_dir/'run.json',run)
    for sample in development['samples']:
        target=a.output_dir/(sample['sample_id']+'.json')
        if target.exists():
            prior=json.loads(target.read_text(encoding='utf-8'))
            if not a.resume or prior.get('configuration_sha256')!=config_fingerprint:
                raise ValueError('Existing output must be resumed with exactly the same frozen configuration')
            if prior['status']=='passed':
                run['completed']+=1
                continue
            # Failed cases are kept and retried only on explicit --resume.
            index=1
            while target.with_suffix(f'.error-{index}.json').exists(): index+=1
            target.rename(target.with_suffix(f'.error-{index}.json'))
        result={'sample_id':sample['sample_id'],'status':'error','simulated':False,
                'configuration_sha256':config_fingerprint,'question':sample['question']}
        started=perf_counter()
        first_nli=len(nli.calls)
        try:
            with Image.open(a.manifest.parent/sample['image_path']) as img: original=img.convert('RGB')
            t=perf_counter()
            image=lib['img_trans_ori'](original)
            with torch.random.fork_rng(devices=[]):
                perturb_seed=derive_seed(a.seed,sample['sample_id']+':perturbations')
                torch.random.default_generator.manual_seed(perturb_seed)
                perturbed=[lib['img_trans_noi'](image) for _ in range(10)]
            result['image_perturbation']={'elapsed_ms':(perf_counter()-t)*1000,'num_perturbations':10,'seed':perturb_seed,'device':'cpu'}
            groups={}
            result['generation']=groups
            for group,images,temp in [('primary',[image],0.1),('original',[image]*10,1.0),('perturbed',perturbed,1.0)]:
                config=GenerationConfig(seed=a.seed,num_candidates=len(images),max_new_tokens=200,do_sample=True,temperature=temp,top_p=0.9)
                try:
                    groups[group]=adapter.generate_candidates(images,sample['question'],config,upstream=source,
                        sampling_key=sample['sample_id']+':'+group,batch_size=1 if group=='primary' else a.batch_size,score_mode=a.score_mode)
                except Exception as error:
                    if hasattr(error,'partial_result'): groups[group]=error.partial_result
                    raise
            def flatten(name,key): return [v for c in groups[name]['chunks'] for v in c[key]]
            texts=flatten('primary','texts')+flatten('original','texts')+flatten('perturbed','texts')
            t=perf_counter()
            semantic_ids=lib['get_semantic_ids']([sample['question']+' '+x for x in texts],nli,strict_entailment=False)
            result['nli']={'elapsed_ms':(perf_counter()-t)*1000,'num_forward_calls':len(nli.calls)-first_nli,'calls':nli.calls[first_nli:]}
            t=perf_counter()
            scores=score_candidates(semantic_ids,[torch.tensor(x) for x in flatten('original','token_logprobs')],
                                    [torch.tensor(x) for x in flatten('perturbed','token_logprobs')],lib)
            result.update(status='passed',primary_answer=texts[0],semantic_ids=semantic_ids,scores=scores,
                          score_computation={'elapsed_ms':(perf_counter()-t)*1000,'device':'cpu','num_model_calls':0})
            run['completed']+=1
        except Exception as error:
            result.update(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
            run['failures']+=1
        result['elapsed_ms']=(perf_counter()-started)*1000
        write_json(target,result)
        write_json(a.output_dir/'run.json',run)
        print(json.dumps({'sample_id':sample['sample_id'],'status':result['status']}),flush=True)
    run['status']='passed' if not run['failures'] else 'completed_with_errors'
    write_json(a.output_dir/'run.json',run)
    return 0 if not run['failures'] else 1


if __name__=='__main__': raise SystemExit(main())

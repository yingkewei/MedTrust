"""Real progressive technical check; no fitted calibration, no claimed speedup."""
import argparse,hashlib,json,sys,time,os,importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--medgemma-dir',type=Path,required=True)
    p.add_argument('--nli-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=2)
    a=p.parse_args()
    from medtrust.runtime_paths import configure_runtime
    from medtrust.provenance import source_fingerprint
    from dataclasses import asdict
    configure_runtime(Path(__file__).resolve().parents[1])
    import torch
    from PIL import Image
    from medtrust.data.development import load_development_manifest
    from medtrust.models.medgemma import MedGemmaModel
    from medtrust.models.nli import DebertaNLI
    from medtrust.routing.ledger import CandidateLedger,STAGES
    from medtrust.routing.cache import DirectedNLICache
    from medtrust.routing.scoring import stage_features
    from medtrust.routing.calibration import route
    from medtrust.scoring.fixed import score_candidates
    from medtrust.schemas import GenerationConfig
    from medtrust.upstream.vase import VaseSource
    if torch.cuda.device_count()!=2 or torch.cuda.mem_get_info(0)[0]<10*2**30 or torch.cuda.mem_get_info(1)[0]<5*2**30:
        raise ValueError('Need two compute-idle GPUs with enough free memory for batch1 BF16/FP32')
    source=VaseSource(Path('external/VASE')); lib=source.algorithms(); cluster=source.cluster_function()
    model=MedGemmaModel(a.medgemma_dir,revision='290cda5eeccbee130f987c4ad74a59ae6f196408',profile='vase')
    nli=DebertaNLI(a.nli_dir,upstream=source,device='cuda:1')
    manifest=load_development_manifest(a.manifest)
    if not 1<=a.count<=20: raise ValueError('Technical check limited to known development images')
    report={'status':'running','simulated':False,'test_type':'real_ra_vase_progressive_technical_check',
            'calibration':'not_fitted_fail_closed','formal_performance_claim':False,'samples':[],
            'medgemma':model.runtime_info,'nli':nli.runtime,'source_fingerprint':source_fingerprint(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'selected_gpus':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'perturbation_versions':{k:importlib.metadata.version(k) for k in ('torchvision','Pillow')}}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for sample in manifest['samples'][:a.count]:
        started=time.perf_counter()
        with Image.open(a.manifest.parent/sample['image_path']) as img: image=lib['img_trans_ori'](img.convert('RGB'))
        ledger=CandidateLedger(sample['sample_id']); cache=DirectedNLICache('locked_nli_fp32',nli)
        result={'sample_id':sample['sample_id'],'stages':[],'generated':0}
        stage_calls_start=len(nli.calls)
        for stage,(n,m) in enumerate(STAGES,1):
            stage_start=time.perf_counter(); first_call=len(nli.calls)
            new=ledger.advance(n,m)
            for request in new:
                candidate_image=image
                if request.group=='perturbed':
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(request.perturbation_seed)
                        candidate_image=lib['img_trans_noi'](image)
                config=GenerationConfig(seed=request.seed,num_candidates=1,max_new_tokens=200,do_sample=True,
                                        temperature=.1 if request.group=='primary' else 1.0,top_p=.9)
                generation=model.generate_candidates([candidate_image],sample['question'],config,upstream=source,
                            sampling_key=sample['sample_id']+':'+request.candidate_id,batch_size=1,score_mode='stream')
                chunk=generation['chunks'][0]
                record={'text':chunk['texts'][0],'logprobs':chunk['token_logprobs'][0],
                        'image_sha256':hashlib.sha256(candidate_image.tobytes()).hexdigest(),
                        'generation':generation,'planned_seed':request.seed,'perturbation_seed':request.perturbation_seed}
                ledger.complete(request.candidate_id,record); result['generated']+=1
            view=ledger.view(n,m)
            texts=[sample['question']+' '+r['text'] for _,r in view]
            generation_done=time.perf_counter()
            ids=cluster(texts,cache,strict_entailment=False)
            nli_done=time.perf_counter()
            original=[r['logprobs'] for q,r in view if q.group=='original']
            perturbed=[r['logprobs'] for q,r in view if q.group=='perturbed']
            features=stage_features(ids,original,perturbed)
            action=route(stage,features['raw_risk'],None,'no_calibration')
            result['stages'].append({'stage':stage,'n_original':n,'n_perturbed':m,'new_candidates':len(new),
                       'candidate_ids':[q.candidate_id for q,_ in view],'texts':texts,'semantic_ids':ids,
                       'features':features,'action':action,'cache':cache.counts(),
                       'stage_ms':(time.perf_counter()-stage_start)*1000,
                       'image_and_generation_ms':(generation_done-stage_start)*1000,
                       'nli_ms':(nli_done-generation_done)*1000,'nli_actual_calls':len(nli.calls)-first_call,
                       'scoring_and_route_ms':(time.perf_counter()-nli_done)*1000,
                       'original_logprobs':original,'perturbed_logprobs':perturbed})
        result['real_end_to_end_ms_excluding_loading_and_verification']=(time.perf_counter()-started)*1000
        result['actual_nli_calls']=len(nli.calls)-stage_calls_start
        result['actual_nli_call_records']=list(nli.calls[stage_calls_start:])
        result['candidates']=[{'request':asdict(request),'record':ledger.results[cid]} for cid,request in ledger.requests.items()]
        result['medgemma_peak_allocated_mib']=max(r['generation']['peak_allocated_mib'] for r in ledger.results.values())
        result['nli_peak_allocated_mib']=max(r['peak_allocated_mib'] for r in result['actual_nli_call_records'])
        before=len(nli.calls); max_error=0.0
        for s in result['stages']:
            direct=cluster(s['texts'],nli,strict_entailment=False)
            assert direct==s['semantic_ids']
            if s['n_perturbed']:
                fixed=score_candidates(direct,[torch.tensor(x) for x in s['original_logprobs']],
                    [torch.tensor(x) for x in s['perturbed_logprobs']],lib)
                for k in ('SE','VASE'): max_error=max(max_error,abs(fixed[k]-s['features'][k]))
        assert max_error<1e-6 and result['generated']==21
        result.update(status='passed',verification_nli_calls=len(nli.calls)-before,
                      max_fixed_score_error=max_error,final_action=result['stages'][-1]['action'])
        report['samples'].append(result)
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps({k:result[k] for k in ('sample_id','status','generated','actual_nli_calls','verification_nli_calls','final_action')}),flush=True)
    report['status']='passed'
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__': main()

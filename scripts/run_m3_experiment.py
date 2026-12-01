"""Real frozen-partition M3 experiment; no references or GREEN are loaded."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import traceback
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def write(path, data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','freeze','medgemma-dir','nli-dir','output-dir','warmup-manifest'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--condition',choices=('validation','B0','B1','B2','R0','R1','R2'),required=True)
    p.add_argument('--split',choices=('validation','internal_test'),required=True)
    p.add_argument('--calibration',type=Path)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    a=p.parse_args()
    from medtrust.runtime_paths import configure_runtime
    configure_runtime(Path(__file__).resolve().parents[1])
    import torch
    from medtrust.data.partitions import load_partition
    from medtrust.data.development import load_development_manifest
    from medtrust.models.medgemma import MedGemmaModel
    from medtrust.models.nli import DebertaNLI
    from medtrust.models.progressive import VisualCandidateSampler
    from medtrust.routing.calibration import StageCalibration
    from medtrust.routing.experiment import run_sample
    from medtrust.routing.ledger import CandidateLedger
    from medtrust.upstream.vase import VaseSource
    from medtrust.provenance import source_fingerprint
    from medtrust.scoring.fixed import score_candidates
    manifest=load_partition(a.manifest,a.split)
    freeze=json.loads(a.freeze.read_text())
    mh=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    if mh!=freeze['manifests'][a.split] or freeze['status']!='frozen': raise ValueError('Frozen partition mismatch')
    if a.condition=='validation' and a.split!='validation': raise ValueError('Calibration collection cannot use test')
    if not 0<=a.shard<a.shards: raise ValueError('Invalid shard')
    if torch.cuda.device_count()!=2: raise ValueError('Expose two explicitly selected GPUs')
    if torch.cuda.mem_get_info(0)[0]<10*2**30 or torch.cuda.mem_get_info(1)[0]<5*2**30: raise ValueError('Insufficient GPU memory')
    gpu_resource_before_loading=subprocess.check_output(['nvidia-smi',
        '--id='+os.environ['CUDA_VISIBLE_DEVICES'],
        '--query-gpu=name,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    source=VaseSource(Path('external/VASE'))
    identity={'source':source_fingerprint(),'freeze_sha256':hashlib.sha256(a.freeze.read_bytes()).hexdigest(),
        'seed':42,'temperatures':[.1,1.0],'top_p':.9,'max_new_tokens':200,'score_mode':'stream',
        'medgemma':'290cda5eeccbee130f987c4ad74a59ae6f196408','nli':'2b65bccdedcead4bc685988bcc30153d4922a789',
        'dtype':['bfloat16','float32'],'upstream':source.commit}
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    calibrations={}
    if a.calibration:
        artifact=json.loads(a.calibration.read_text())
        if artifact['fingerprint']!=fingerprint or artifact['source_split']!='validation' or artifact['validation_manifest_sha256']!=freeze['manifests']['validation']:
            raise ValueError('Calibration provenance mismatch')
        calibrations={int(k):StageCalibration(**v) for k,v in artifact['stages'].items()}
        if set(calibrations)!={1,2,3}: raise ValueError('Missing stage calibration')
    if a.condition.startswith('R') and not calibrations: raise ValueError('Missing frozen validation calibration')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    if (a.output_dir/'run.json').exists(): raise ValueError('Use a new output directory; automatic retries disabled')
    adapter=MedGemmaModel(a.medgemma_dir,revision=identity['medgemma'],profile='vase')
    nli=DebertaNLI(a.nli_dir,upstream=source,device='cuda:1')
    library=source.algorithms()
    def fixed_score(ids, original, perturbed):
        return score_candidates(ids,[torch.tensor(x) for x in original],
            [torch.tensor(x) for x in perturbed],library)
    warmup=load_development_manifest(a.warmup_manifest)['samples'][0]
    sampler=VisualCandidateSampler(adapter,source,a.warmup_manifest.parent/warmup['image_path'],
        warmup['question'],'warmup-development-only')
    t=perf_counter(); sampler.prepare(); sampler.generate(CandidateLedger('warmup-development-only').advance(2,0))
    nli.check_implication('This is a warmup sentence.','This is a warmup sentence.')
    warmup_ms=(perf_counter()-t)*1000
    run={'status':'running','simulated':False,'condition':a.condition,'split':a.split,'shard':a.shard,'shards':a.shards,
        'fingerprint':fingerprint,'identity':identity,'manifest_sha256':mh,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'calibration_sha256':hashlib.sha256(a.calibration.read_bytes()).hexdigest() if a.calibration else None,
        'selected_gpus':os.environ.get('CUDA_VISIBLE_DEVICES'),'medgemma':adapter.runtime_info,'nli':nli.runtime,
        'gpu_resource_before_loading':gpu_resource_before_loading,
        'warmup_ms':warmup_ms,'warmup_candidates':3,'warmup_nli_forwards':1,'completed':0,'failures':0}
    write(a.output_dir/'run.json',run)
    started=perf_counter()
    for i,sample in enumerate(manifest['samples']):
        if i%a.shards!=a.shard: continue
        sampler=VisualCandidateSampler(adapter,source,a.manifest.parent/sample['image_path'],sample['question'],
            sample['sample_id'],batch_size=5 if a.condition=='B1' else 1)
        first=len(nli.calls); sample_start=perf_counter()
        try:
            result=run_sample(sample['sample_id'],sample['question'],sampler,source.cluster_function(),nli,
                condition=a.condition,fingerprint=fingerprint,calibrations=calibrations,fixed_score=fixed_score)
            run['completed']+=1
        except Exception as error:
            result={'status':'error','simulated':False,'sample_id':sample['sample_id'],'question':sample['question'],
                'error_type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc(),
                'elapsed_ms':(perf_counter()-sample_start)*1000}
            run['failures']+=1
        result.update(fingerprint=fingerprint,telemetry=sampler.telemetry(),
            nli_calls=nli.calls[first:],nli_actual_calls=len(nli.calls)-first)
        write(a.output_dir/(sample['sample_id']+'.json'),result)
        write(a.output_dir/'run.json',run)
        print(json.dumps({k:result.get(k) for k in ('sample_id','status','elapsed_ms','final_stage','generated_candidates','nli_actual_calls')}),flush=True)
    run.update(status='passed' if not run['failures'] else 'completed_with_errors',measured_loop_ms=(perf_counter()-started)*1000)
    write(a.output_dir/'run.json',run)
    return int(bool(run['failures']))


if __name__=='__main__': raise SystemExit(main())

"""Real low-budget pilot/online research. Never reads GREEN or references."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from time import perf_counter

SOURCE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(SOURCE),str(SOURCE/'src')]
from research.m5_1.audit import read,write,sha,SEEDS
from research.m5_1.online import run,plan_for
from research.m5_1.routing import BudgetRule
from research.m3_1.runtime import configure_v2_runtime,validate_gpu_selectors,inside,LOCKS


def specifications(pilot=False):
    methods={
        'DIRECT':dict(mode='direct',initial=11),
        'F5':dict(mode='fixed',initial=5),
        'F7':dict(mode='fixed',initial=7),
        'F9':dict(mode='fixed',initial=9),
        'F11_BATCH5':dict(mode='fixed',initial=11),
        'F11_MATCH23':dict(mode='fixed',initial=5,full_fixed=True),
        'LITE5':dict(mode='dynamic',initial=5),
    }
    if pilot:
        methods.update(F3=dict(mode='fixed',initial=3),
            FORCE5=dict(mode='dynamic',initial=5,force='stop'),
            FORCE11=dict(mode='dynamic',initial=5,force='continue'),
            LITE5_NOCACHE=dict(mode='dynamic',initial=5,use_cache=False))
    return methods


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('project-root','policy','output-dir'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--split',choices=('development','validation'),required=True)
    p.add_argument('--seed',action='append',type=int,required=True)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--method',action='append')
    p.add_argument('--limit',type=int)
    a=p.parse_args();root=a.project_root.resolve()
    deployment=dict(line.split('=',1) for line in (root/'configs/deployment.local.env').read_text().splitlines() if line.strip() and not line.startswith('#'))
    allowed=Path(deployment['MEDTRUST_ALLOWED_ROOT']).resolve()
    for path in (root,SOURCE,a.policy,a.output_dir):inside(path,allowed)
    if a.output_dir.exists():raise ValueError('New run directory required; do not overwrite failed runs')
    if a.pilot and (a.split!='development' or a.limit!=6):raise ValueError('Pilot must use first six development images')
    if any(seed not in SEEDS for seed in a.seed):raise ValueError('Seed outside declared protocol')
    validate_gpu_selectors(os.environ.get('CUDA_VISIBLE_DEVICES'))
    configure_v2_runtime(root)
    from medtrust.provenance import source_fingerprint
    from medtrust.data.partitions import load_partition
    from medtrust.models.medgemma import MedGemmaModel
    from medtrust.models.nli import DebertaNLI
    from medtrust.upstream.vase import VaseSource
    from medtrust.scoring.fixed import score_candidates
    from research.m3_1.sampler import V2ChunkSampler
    import torch
    assert source_fingerprint()=='2cd0f7e52a3c08641fff4f61d0e77f50ba9bd08002bf4d74b695340c5915f311'
    if torch.cuda.device_count()!=2:raise ValueError('Exactly two selected GPUs required')
    devices=[]
    for i,minimum in enumerate((10240,5120)):
        name=torch.cuda.get_device_name(i);free=torch.cuda.mem_get_info(i)[0]/2**20
        if '4070 Ti SUPER' not in name or free<minimum:raise ValueError('Insufficient selected4070 GPU capacity')
        x=torch.ones((32,32),dtype=torch.bfloat16,device=f'cuda:{i}');y=x@x
        torch.cuda.synchronize(i)
        if not bool((y==32).all()):raise ValueError('Actual GPU arithmetic failed')
        devices.append(dict(name=name,logical=i,free_before_mib=free));del x,y
    packages={k:importlib.metadata.version(k) for k in ('torch','transformers','numpy','Pillow','scikit-learn')}
    if packages['torch'].split('+')[0]!='2.6.0' or packages['transformers']!='4.53.3':raise ValueError('Runtime version drift')
    manifest_path=root/'data/m3_frozen_20261201'/a.split/'manifest.json'
    freeze_path=manifest_path.parents[1]/'freeze.json'
    freeze=read(freeze_path)
    if sha(manifest_path)!=freeze['manifests'][a.split] or sha(freeze_path)!='5d4e352956826bf1fb8c33b1e951d9e8efd3e620b4acc542a0d7ba07ebc5d0fc':
        raise ValueError('Frozen data binding mismatch')
    manifest=load_partition(manifest_path,a.split)
    samples=manifest['samples'][:a.limit] if a.limit else manifest['samples']
    policy=read(a.policy);ruledata=next(r for r in policy['selected'] if r['initial']==5)
    rule=BudgetRule(**ruledata)
    specs=specifications(a.pilot)
    if a.method:
        if any(n not in specs for n in a.method):raise ValueError('Unknown method')
        specs={n:specs[n] for n in a.method}
    protocol=dict(schema='medtrust.m5.1.online_freeze.v1',source_sha256=sha(SOURCE/'source-manifest.json'),
        source_files=read(SOURCE/'source-manifest.json'),policy_sha256=sha(a.policy),policy=policy,
        input_manifest_sha256=sha(manifest_path),data_freeze_sha256=sha(freeze_path),split=a.split,
        seeds=a.seed,methods=specs,models=LOCKS,packages=packages,devices=devices,
        timing='prepare through final scoring/routing, including fixed.py check; exclude model load/warmup/audit/GREEN/HTTP',
        interpretation='engineering pilot; forced routes not algorithm evidence' if a.pilot else 'reused development/validation research, not independent confirmation',
        exploratory_success=dict(mean_candidate_reduction=.2,mean_real_latency_reduction=.2,max_AUROC_loss=.03,max_AP_loss=.03,max_AURC_increase=.03),
        decision='No accept threshold supplied; all candidates unverified. Frozen offline development-CDF applied only in separate offline evaluation.')
    write(a.output_dir/'freeze.json',protocol)
    source=VaseSource(root/'external/VASE');lib=source.algorithms()
    adapter=MedGemmaModel(root/'models_cache/medgemma-4b-it-290cda5eeccb',revision=LOCKS['medgemma'],profile='vase')
    nli=DebertaNLI(root/'models_cache/deberta-v2-xlarge-mnli-2b65bccdedce',upstream=source,device='cuda:1')
    def fixed(ids,original,perturbed):
        return score_candidates(ids,[torch.tensor(x) for x in original],[torch.tensor(x) for x in perturbed],lib)
    warm=V2ChunkSampler(adapter,source,manifest_path.parent/samples[0]['image_path'],samples[0]['question'],'m51-warmup')
    tick=perf_counter();warm.prepare();warm.generate_chunks(plan_for('m51-warmup',42,11).pending(5,5));nli.check_implication('Warmup sentence.','Warmup sentence.')
    runstate=dict(status='running',simulated=False,completed=0,failures=0,split=a.split,seeds=a.seed,methods=list(specs),
        n_images=len(samples),warmup_ms=(perf_counter()-tick)*1000,model_runtime=adapter.runtime_info,nli_runtime=nli.runtime,
        freeze_sha256=sha(a.output_dir/'freeze.json'),gpu_ids=os.environ['CUDA_VISIBLE_DEVICES'])
    write(a.output_dir/'run.json',runstate)
    for seed in a.seed:
        for index,sample in enumerate(samples):
            order=list(specs);offset=(index+a.seed.index(seed))%len(order);order=order[offset:]+order[:offset]
            for name in order:
                spec=dict(specs[name]);full_fixed=spec.pop('full_fixed',False)
                sampler=V2ChunkSampler(adapter,source,manifest_path.parent/sample['image_path'],sample['question'],sample['sample_id'])
                before=len(nli.calls)
                try:
                    if full_fixed:
                        # Same 2+3 chunk plan, one final 11-candidate clustering only.
                        result=run_matched_fixed(sample,sampler,source.cluster_function(),nli,seed,fixed)
                    else:
                        result=run(sample['sample_id'],sample['question'],sampler,source.cluster_function(),nli,
                            seed=seed,rule=rule if spec['mode']=='dynamic' else None,fixed_scorer=fixed,**spec)
                    runstate['completed']+=1
                except Exception as error:
                    result=dict(status='error',simulated=False,sample_id=sample['sample_id'],seed=seed,
                        error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),telemetry=sampler.telemetry())
                    runstate['failures']+=1
                calls=nli.calls[before:]
                result.update(method=name,split=a.split,nli_calls=calls,nli_actual_calls=len(calls),
                    nli_peak_allocated_mib=max((c['peak_allocated_mib'] for c in calls),default=None),
                    nli_peak_reserved_mib=max((c['peak_reserved_mib'] for c in calls),default=None),
                    image_bytes_sha256=sample['image_bytes_sha256'])
                write(a.output_dir/f'seed-{seed}'/name/(sample['sample_id']+'.json'),result)
                write(a.output_dir/'run.json',runstate)
                print(json.dumps({k:result.get(k) for k in ('method','seed','sample_id','status','generated_candidates','elapsed_ms','nli_actual_calls')}),flush=True)
    runstate['status']='passed' if runstate['failures']==0 else 'failed'
    write(a.output_dir/'run.json',runstate)
    return int(runstate['failures']>0)


def run_matched_fixed(sample,sampler,cluster,nli,seed,fixed):
    """Fixed11 with 2+3 chunking; no preliminary NLI/route pass."""
    from medtrust.routing.cache import DirectedNLICache
    from research.m5_1.replay import score_subset,NLI_ID
    from research.m3_1.engine import check_fixed_equivalence
    tick=perf_counter();sampler.prepare();g=perf_counter()
    pool=sampler.generate_chunks(plan_for(sample['sample_id'],seed,5).pending(5,5))
    gen=(perf_counter()-g)*1000;cache=DirectedNLICache(NLI_ID,nli);s=perf_counter()
    f=score_subset(dict(question=sample['question'],candidates=pool),11,cluster,cache)
    nli_ms=(perf_counter()-s)*1000;s=perf_counter();ids=f['candidate_ids']
    diff=check_fixed_equivalence(f,fixed(f['semantic_ids'],[pool[c]['logprobs'] for c in ids[1:6]],[pool[c]['logprobs'] for c in ids[6:]]))
    f.update(generation_and_perturbation_ms=gen,nli_and_features_ms=nli_ms,fixed_scoring_ms=(perf_counter()-s)*1000,
             fixed_absolute_differences=diff,budget_action='stop_fixed',cache=cache.counts())
    return dict(status='passed',simulated=False,sample_id=sample['sample_id'],seed=seed,candidates=pool,stages=[f],
        generated_candidates=11,elapsed_ms=(perf_counter()-tick)*1000,telemetry=sampler.telemetry(),cache=cache.counts(),
        primary_answer=pool['p0']['text'],answer_action='unverified',raw_risk=f['raw_risk'],forced_engineering=False)


if __name__=='__main__':raise SystemExit(main())

"""Real V2 dev/validation CLI. No test/reference/GREEN reading or downloads."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from time import perf_counter

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE), str(SOURCE/'src')]
from research.m3_1.runtime import (LOCKS, METHODS, descriptor, execution_identity, inside,
                                   load_calibration, sha, validate_config, write_json,
                                   configure_v2_runtime,validate_gpu_selectors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('project-root','manifest','freeze','expected-freeze-sha','output-dir'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--config', type=Path, default=SOURCE/'configs/m3_1_v2.json')
    p.add_argument('--split', choices=('development','validation'), required=True)
    p.add_argument('--role', choices=('engineering_pilot','development_validation_research'), required=True)
    p.add_argument('--method', choices=METHODS, action='append', required=True)
    p.add_argument('--seed', type=int, action='append', required=True)
    p.add_argument('--rule-file', type=Path)
    p.add_argument('--calibration', type=Path)
    p.add_argument('--limit', type=int)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--min-med-free-mib', type=int, default=10240)
    p.add_argument('--min-nli-free-mib', type=int, default=5120)
    a = p.parse_args()
    root = Path(a.project_root).resolve()
    environment = dict(line.split('=',1) for line in (root/'configs/deployment.local.env').read_text().splitlines()
                       if line.strip() and not line.startswith('#'))
    allowed = Path(environment['MEDTRUST_ALLOWED_ROOT']).resolve()
    for path in (root, SOURCE, a.manifest, a.freeze, a.output_dir, a.config): inside(path, allowed)
    output = Path(a.output_dir).resolve()
    if output.exists(): raise ValueError('Use a new run directory; automatic overwrite/retry is forbidden')
    config = json.loads(a.config.read_text()); validate_config(config)
    if sha(a.freeze) != a.expected_freeze_sha: raise ValueError('Frozen dataset SHA mismatch')
    freeze = json.loads(Path(a.freeze).read_text())
    if freeze.get('status') != 'frozen' or sha(a.manifest) != freeze['manifests'][a.split]:
        raise ValueError('Partition/freeze binding mismatch')
    if not 0 <= a.shard < a.shards or any(s not in config['seeds'] for s in a.seed):
        raise ValueError('Shard or predeclared seed mismatch')
    if a.role == 'engineering_pilot' and (a.split != 'development' or a.limit != 6 or a.seed != [42]):
        raise ValueError('Engineering pilot is the first6 development images and seed42')
    validate_gpu_selectors(os.environ.get('CUDA_VISIBLE_DEVICES'))
    runtime_caches=configure_v2_runtime(root)
    from medtrust.data.partitions import load_partition
    from medtrust.provenance import source_fingerprint
    from medtrust.upstream.vase import VaseSource
    from medtrust.models.medgemma import MedGemmaModel
    from medtrust.models.nli import DebertaNLI
    from medtrust.scoring.fixed import score_candidates
    from research.m3_1.v2 import SamplingPlan, StabilityRule
    from research.m3_1.sampler import V2ChunkSampler
    from research.m3_1.engine import run_sample
    if source_fingerprint() != '2cd0f7e52a3c08641fff4f61d0e77f50ba9bd08002bf4d74b695340c5915f311':
        raise ValueError('Preserved M3 V1 source fingerprint changed')
    manifest = load_partition(Path(a.manifest), a.split)
    selected = manifest['samples'][:a.limit] if a.limit is not None else manifest['samples']
    if a.limit is not None and not 1 <= a.limit <= len(manifest['samples']): raise ValueError('Invalid limit')
    selected = [s for i,s in enumerate(selected) if i % a.shards == a.shard]
    if not selected: raise ValueError('Empty shard')
    rules = json.loads(a.rule_file.read_text()) if a.rule_file else {}
    methods = {m: descriptor(m, rules) for m in a.method}
    source = VaseSource(root/'external/VASE')
    import torch
    if torch.cuda.device_count() != 2: raise ValueError('Expose exactly the selected MedGemma/NLI GPU pair')
    devices = []
    for i, minimum in enumerate((a.min_med_free_mib, a.min_nli_free_mib)):
        name = torch.cuda.get_device_name(i); free = torch.cuda.mem_get_info(i)[0]/2**20
        if '4070 Ti SUPER' not in name or free < minimum:
            raise ValueError(f'GPU logical{i}: {name}, free{free:.1f}MiB; required4070TiSUPER and at least{minimum}MiB')
        with torch.cuda.device(i):
            tick = perf_counter()
            x = torch.ones((32,32), dtype=torch.bfloat16, device=f'cuda:{i}'); y = x@x
            torch.cuda.synchronize(i)
            if not bool((y == 32).all()): raise ValueError('Actual CUDA BF16 matrix result incorrect')
            devices.append(dict(logical_device=i,name=name,free_before_mib=free,bf16_matmul_ms=(perf_counter()-tick)*1000))
            del x,y
    packages = {n: importlib.metadata.version(n) for n in ('torch','transformers','numpy','Pillow','scikit-learn')}
    if packages['torch'].split('+')[0] != '2.6.0' or packages['transformers'] != '4.53.3':
        raise ValueError('Unvalidated torch/Transformers version')
    adapter = MedGemmaModel(root/'models_cache/medgemma-4b-it-290cda5eeccb', revision=LOCKS['medgemma'], profile='vase')
    nli = DebertaNLI(root/'models_cache/deberta-v2-xlarge-mnli-2b65bccdedce', upstream=source, device='cuda:1')
    library = source.algorithms()
    def fixed_score(ids, original, perturbed):
        return score_candidates(ids, [torch.tensor(x) for x in original], [torch.tensor(x) for x in perturbed], library)
    identities = {}
    for seed in a.seed:
        for name, spec in methods.items():
            identities[f'{seed}:{name}'] = execution_identity(config, freeze_sha=sha(a.freeze),
                manifest_sha=sha(a.manifest), split=a.split, seed=seed, descriptor=spec,
                sample_ids=[s['sample_id'] for s in selected], role=a.role,
                calibration_sha=sha(a.calibration) if a.calibration else None)
    # Warm the same shape used in real runs, never include it in sample metrics.
    sample = selected[0]
    warm = V2ChunkSampler(adapter, source, Path(a.manifest).parent/sample['image_path'], sample['question'], 'warmup')
    tick = perf_counter(); warm.prepare()
    warm.generate_chunks(SamplingPlan('warmup',42).pending(5,5))
    nli.check_implication('Warmup sentence.', 'Warmup sentence.')
    warm_ms = (perf_counter()-tick)*1000
    first_online_nli = len(nli.calls)
    run = dict(status='running',simulated=False,role=a.role,split=a.split,selected_ids=[s['sample_id'] for s in selected],
        seeds=a.seed,methods=methods,identities=identities,config=config,config_sha256=sha(a.config),
        freeze_sha256=sha(a.freeze),manifest_sha256=sha(a.manifest),devices=devices,packages=packages,
        selected_gpu_ids=os.environ.get('CUDA_VISIBLE_DEVICES'),runtime_caches=runtime_caches,
        medgemma=adapter.runtime_info,nli=nli.runtime,
        warmup_ms=warm_ms,warmup_candidates=11,warmup_generate_calls=3,warmup_nli_forwards=1,
        completed=0,failures=0,per_case_audit=[])
    write_json(output/'run.json', run)
    for seed in a.seed:
        for index, sample in enumerate(selected):
            ordered = list(methods)
            ordered = ordered[index % len(ordered):]+ordered[:index % len(ordered)]
            for name in ordered:
                spec = methods[name]; fp, execution = identities[f'{seed}:{name}']
                sampler = V2ChunkSampler(adapter,source,Path(a.manifest).parent/sample['image_path'],sample['question'],sample['sample_id'])
                before = len(nli.calls); started = perf_counter()
                try:
                    if torch.cuda.mem_get_info(0)[0] < 2*2**30 or torch.cuda.mem_get_info(1)[0] < 1*2**30:
                        raise ValueError('Insufficient free runtime memory; existing processes are not stopped')
                    calibrations = None
                    if a.calibration:
                        calibrations = {n:load_calibration(a.calibration,expected_fingerprint=execution['policy_fingerprint'],
                            validation_manifest_sha=freeze['manifests']['validation'],stop_stage=n) for n in (11,21)}
                    result = run_sample(sample['sample_id'],sample['question'],sampler,source.cluster_function(),nli,
                        plan=SamplingPlan(sample['sample_id'],seed),fingerprint=fp,simulated=False,
                        mode=spec['mode'],rule=StabilityRule(**spec['probe_rule']) if spec['probe_rule'] else None,
                        simple_rule=spec['simple_rule'],probe_enabled=spec['probe_enabled'],
                        force_budget=spec['force_budget'],use_cache=spec['use_cache'],
                        calibrations=calibrations,fixed_scorer=fixed_score,
                        policy_fingerprint=execution['policy_fingerprint'])
                    run['completed'] += 1
                except Exception as error:
                    result = dict(status='error',simulated=False,sample_id=sample['sample_id'],method=name,
                                  error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),
                                  elapsed_ms=(perf_counter()-started)*1000,telemetry=sampler.telemetry())
                    run['failures'] += 1
                calls = nli.calls[before:]
                result.update(condition=name,seed=seed,fingerprint=fp,nli_calls=calls,nli_actual_calls=len(calls),
                              role=a.role,question=sample['question'],image_bytes_sha256=sample['image_bytes_sha256'],
                              nli_peak_allocated_mib=max([c['peak_allocated_mib'] for c in calls],default=None),
                              nli_peak_reserved_mib=max([c['peak_reserved_mib'] for c in calls],default=None))
                write_json(output/f'seed-{seed}'/name/(sample['sample_id']+'.json'), result)
                run['per_case_audit'].append(dict(seed=seed,condition=name,sample_id=sample['sample_id'],
                                                  wall_with_audit_ms=(perf_counter()-started)*1000))
                write_json(output/'run.json', run)
                print(json.dumps({k:result.get(k) for k in ('condition','seed','sample_id','status','generated_candidates','elapsed_ms','nli_actual_calls','answer_action')}),flush=True)
    run.update(status='passed' if not run['failures'] else 'failed',online_nli_forwards=len(nli.calls)-first_online_nli)
    write_json(output/'run.json',run)
    return int(run['failures'] > 0)


if __name__ == '__main__': raise SystemExit(main())

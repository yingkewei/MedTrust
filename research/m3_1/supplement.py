"""Complete historical prefix NLI by actual forwards; never read labels/GREEN."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('project-root', 'nli-dir', 'evidence-root', 'development-root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    root = a.project_root.resolve()
    sys.path.insert(0, str(root/'src'))
    from medtrust.runtime_paths import configure_runtime
    configure_runtime(root)
    from medtrust.upstream.vase import VaseSource
    from medtrust.models.nli import DebertaNLI
    from medtrust.routing.cache import DirectedNLICache
    source = VaseSource(root/'external/VASE')
    fingerprint = '2b65bccdedcead4bc685988bcc30153d4922a789:float32:'+source.commit
    import torch
    if torch.cuda.device_count()!=1 or '4070 Ti SUPER' not in torch.cuda.get_device_name(0):
        raise ValueError('Expose the explicitly selected RTX4070 Ti SUPER UUID for NLI completion')
    if torch.cuda.mem_get_info(0)[0]<5*2**30:
        raise ValueError('Insufficient free NLI memory')
    nli = DebertaNLI(a.nli_dir, upstream=source, device='cuda:0')
    nli.runtime['gpu_name']=torch.cuda.get_device_name(0)
    nli.runtime['cuda_visible_devices']=__import__('os').environ.get('CUDA_VISIBLE_DEVICES')
    cache = DirectedNLICache(fingerprint, nli)
    groups = {'development': a.development_root/'baseline',
              'validation': a.evidence_root/'validation/collection',
              'reported_internal40_historical_only': a.evidence_root/'R1/collection'}
    datasets = {name: [json.loads(f.read_text()) for f in sorted(directory.glob('train-*.json'))]
                for name, directory in groups.items()}
    if {k:len(v) for k,v in datasets.items()}!={'development':20,'validation':30,'reported_internal40_historical_only':40}:
        raise ValueError('Incomplete historical evidence input')
    for rows in datasets.values():
        for r in rows:
            if r.get('status') != 'passed' or r.get('simulated') is not False:
                raise ValueError('Real successful historical candidates required')
            for call in r.get('nli_calls', r.get('nli', {}).get('calls', [])):
                cache.add_hashes(call['text1_sha256'], call['text2_sha256'], call['label'])
    old = json.loads((root/'outputs/m3/supplemental-nli.json').read_text())
    assert old['simulated'] is False and old['fingerprint'] == fingerprint
    for call in old['relations']:
        cache.add_hashes(call['text1_sha256'], call['text2_sha256'], call['label'])
    result = dict(status='running', simulated=False, test_type='real_missing_directed_nli_completion',
                  fingerprint=fingerprint, runtime=nli.runtime, labels_read=False,
                  relations=[], completed=[], failures=[])
    a.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        result['relations'] = nli.calls
        result['actual_forward_calls'] = len(nli.calls)
        result['cache'] = cache.counts()
        tmp = a.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(a.output)

    cluster = source.cluster_function()
    for cohort, rows in datasets.items():
        for record in rows:
            if 'candidates' in record:
                pool = {r['request']['candidate_id']: r['text'] for r in record['candidates']}
            else:
                pool = {}
                for group, prefix in [('primary','p'), ('original','o'), ('perturbed','v')]:
                    texts = [t for ch in record['generation'][group]['chunks'] for t in ch['texts']]
                    pool.update({f'{prefix}{i}': t for i, t in enumerate(texts)})
            for n, m in ((2,0), (2,2), (5,5), (10,10)):
                cids = ['p0']+[f'o{i}' for i in range(n)]+[f'v{i}' for i in range(m)]
                before = len(nli.calls)
                try:
                    ids = cluster([record['question']+' '+pool[c] for c in cids], cache, strict_entailment=False)
                    result['completed'].append(dict(cohort=cohort, sample_id=record['sample_id'],
                        budget=[n,m], semantic_ids=ids, new_forwards=len(nli.calls)-before))
                except Exception as e:
                    result['failures'].append(dict(cohort=cohort, sample_id=record['sample_id'], budget=[n,m],
                                                  error_type=type(e).__name__, message=str(e)))
                save()
    result['status'] = 'passed' if not result['failures'] else 'failed'
    result['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save()
    print(json.dumps({k: result[k] for k in ('status','actual_forward_calls','cache')}))
    return int(result['status'] != 'passed')


if __name__ == '__main__': raise SystemExit(main())

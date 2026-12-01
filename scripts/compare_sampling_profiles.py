"""Compare paired real full/stream MedGemma profiles; never treats missing trials as passed."""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',type=Path,required=True)
    p.add_argument('--stream',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    full=json.loads(a.full.read_text(encoding='utf-8'))
    stream=json.loads(a.stream.read_text(encoding='utf-8'))
    if full.get('score_mode')!='full' or stream.get('score_mode')!='stream': raise ValueError('Expected full/stream pairing')
    for item in (full,stream):
        if item.get('status')!='passed' or item.get('simulated') is not False or item.get('test_type')!='real_medgemma_sampling_profile':
            raise ValueError('Two actual successful MedGemma trials are required')
    if any(full[k]!=stream[k] for k in ('batch_size','manifest_sha256','implementation_sha256')) or full['runtime']['model_revision']!=stream['runtime']['model_revision']:
        raise ValueError('Unpaired batch/model configuration')
    if len(full['runs'])!=2 or len(stream['runs'])!=2: raise ValueError('Missing first/repeat trials')
    max_error=0.0
    for x,y in zip(full['runs'],stream['runs'],strict=True):
        for fc,sc in zip(x['chunks'],y['chunks'],strict=True):
            fconfig=dict(fc['effective_generation_config'])
            sconfig=dict(sc['effective_generation_config'])
            fconfig.pop('output_scores',None)
            sconfig.pop('output_scores',None)
            if fconfig!=sconfig: raise ValueError('Generation policy mismatch')
            if fc['seed']!=sc['seed'] or fc['token_ids']!=sc['token_ids']:
                raise ValueError('Sampling token IDs differ; equivalence is not established')
            for fp,sp in zip(fc['token_logprobs'],sc['token_logprobs'],strict=True):
                np.testing.assert_allclose(fp,sp,rtol=1e-6,atol=1e-6)
                max_error=max(max_error,float(np.max(np.abs(np.asarray(fp)-np.asarray(sp)))))
    report={'status':'passed','simulated':False,'test_type':'real_medgemma_score_equivalence',
            'batch_size':full['batch_size'],'max_logprob_absolute_error':max_error,
            'checked':'same fixed model, seed, batch, generated token IDs and filtered log probabilities'}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__': main()

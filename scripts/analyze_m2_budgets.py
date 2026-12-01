"""Real saved-candidate replay. CPU analysis time is NOT online inference speed."""
import argparse,json,math,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from medtrust.routing.cache import DirectedNLICache,MissingRelation
from medtrust.routing.scoring import stage_features
from medtrust.upstream.vase import VaseSource


def ranks(values):
    return [1+sum(y<x for y in values)+(sum(y==x for y in values)-1)/2 for x in values]


def correlation(x,y):
    if len(x)<3: return None
    mx,my=statistics.mean(x),statistics.mean(y)
    numerator=sum((a-mx)*(b-my) for a,b in zip(x,y))
    denominator=math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))
    return numerator/denominator if denominator else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--upstream',type=Path,default=Path('external/VASE'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--relations',type=Path)
    a=p.parse_args()
    source=VaseSource(a.upstream)
    cluster=source.cluster_function()
    cache=DirectedNLICache('2b65bccdedcead4bc685988bcc30153d4922a789:float32:'+source.commit)
    samples=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((a.run_dir/'baseline').glob('train-*.json'))]
    assert len(samples)==20 and all(d['status']=='passed' and d['simulated'] is False for d in samples)
    for d in samples:
        for call in d['nli']['calls']: cache.add_hashes(call['text1_sha256'],call['text2_sha256'],call['label'])
    if a.relations:
        extra=json.loads(a.relations.read_text(encoding='utf-8'))
        if extra['fingerprint']!=cache.fingerprint or extra['simulated'] is not False: raise ValueError('Invalid supplemental NLI provenance')
        for row in extra['relations']: cache.add_hashes(row['text1_sha256'],row['text2_sha256'],row['label'])
    green=json.loads((a.run_dir/'green.json').read_text(encoding='utf-8'))
    assert green['simulated'] is False
    labels={r['sample_id']:int(r['green_score']<1.0) for r in green['results'] if r['green_score'] is not None}
    rows=[]; missing=[]; started=time.perf_counter(); max_full_error=0.0
    for d in samples:
        def group(name):
            return [(text,prob) for chunk in d['generation'][name]['chunks'] for text,prob in zip(chunk['texts'],chunk['token_logprobs'],strict=True)]
        primary,original,perturbed=group('primary'),group('original'),group('perturbed')
        for stage,(n,m) in enumerate(((2,0),(5,5),(10,10)),1):
            selected=primary+original[:n]+perturbed[:m]
            texts=[d['question']+' '+text for text,_ in selected]
            before=cache.counts()
            try:
                # Always recompute from this subset; full semantic IDs are never an input.
                ids=cluster(texts,cache,strict_entailment=False)
            except MissingRelation as error:
                missing.append({'sample_id':d['sample_id'],'stage':stage,'first_missing_directed_relation':list(error.args[0])})
                continue
            f=stage_features(ids,[p for _,p in original[:n]],[p for _,p in perturbed[:m]])
            f.update(sample_id=d['sample_id'],stage=stage,error_proxy=labels[d['sample_id']],
                     primary_mean_token_logprob=statistics.mean(primary[0][1]),primary_effective_length=len(primary[0][1]),
                     nli_requests=cache.requests-before['requests'],new_nli_forwards=0)
            rows.append(f)
            if stage==3:
                assert ids==d['semantic_ids']
                for key in ('SE','VASE'): max_full_error=max(max_full_error,abs(f[key]-d['scores'][key]))
                max_full_error=max(max_full_error,abs(f['support']-d['scores']['RadFlag']))
    assert max_full_error<1e-6,max_full_error
    summaries=[]
    for stage in (1,2,3):
        subset=[r for r in rows if r['stage']==stage]
        summary={'stage':stage,'valid':len(subset),'missing_nli':sum(r['stage']==stage for r in missing),'features':{}}
        for key in ('SE','VASE','support','mean_token_logprob','mean_effective_length','primary_mean_token_logprob','primary_effective_length','raw_risk'):
            valid=[r for r in subset if r[key] is not None]
            x=[r[key] for r in valid]; y=[r['error_proxy'] for r in valid]
            summary['features'][key]={'n':len(x),'spearman_error_proxy':correlation(ranks(x),ranks(y)),
                                    'mean_proxy_correct':statistics.mean(r[key] for r in valid if not r['error_proxy']) if any(not r['error_proxy'] for r in valid) else None,
                                    'mean_proxy_error':statistics.mean(r[key] for r in valid if r['error_proxy']) if any(r['error_proxy'] for r in valid) else None}
        summaries.append(summary)
    result={'test_type':'real_saved_candidate_prefix_replay','simulated':False,'samples':20,'summaries':summaries,
            'max_full_budget_score_error':max_full_error,'nli_cache':cache.counts(),'missing':missing,'rows':rows,
            'offline_cpu_analysis_s':time.perf_counter()-started,
            'online_latency':'not_measured_do_not_infer_speedup','calibration':'not_fitted_development_only',
            'limitations':['20 development images, one seed, GREEN proxy labels','Prefixes with missing NLI remain incomplete','Prefix-generated candidates are not a fresh online RA-VASE run']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','missing')}))


if __name__=='__main__': main()

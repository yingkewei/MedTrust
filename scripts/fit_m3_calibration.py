"""Fit per-stage calibrators from the frozen validation partition only."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from medtrust.routing.calibration import fit_cutoff


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('freeze','validation-dir','green','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--max-error',type=float,default=.2)
    p.add_argument('--min-accepted',type=int,default=10)
    a=p.parse_args()
    if a.output.exists(): raise ValueError('Refuse to overwrite frozen calibration')
    freeze=json.loads(a.freeze.read_text())
    run=json.loads((a.validation_dir/'run.json').read_text())
    if (run['status']!='passed' or run['split']!='validation' or
            run['manifest_sha256']!=freeze['manifests']['validation']):
        raise ValueError('Not the frozen independent validation collection')
    green=json.loads(a.green.read_text())
    if (green['simulated'] is not False or green['revision']!='832389d56bbd45a36bbd61dfa4f0be76e99f1dad' or
            green['test_type']!='real_green_offline_validation' or green['dataset_revision']!=freeze['dataset_revision']):
        raise ValueError('Real pinned GREEN evaluation required')
    labels={r['sample_id']:r for r in green['results']}
    rows={1:[],2:[],3:[]}; warnings=[]
    files=sorted(a.validation_dir.glob('train-*.json'))
    if len(files)!=freeze['counts']['validation'] or len(labels)!=len(files): raise ValueError('Incomplete validation')
    for path in files:
        pred=json.loads(path.read_text()); g=labels[pred['sample_id']]
        signature=hashlib.sha256((pred['question']+'\0'+pred['primary_answer']).encode()).hexdigest()
        if pred['status']!='passed' or pred['fingerprint']!=run['fingerprint'] or g['question_answer_sha256']!=signature:
            raise ValueError('Prediction/GREEN/calibration identity mismatch')
        if g['green_score'] is None or not math.isfinite(g['green_score']) or not 0<=g['green_score']<=1:
            raise ValueError('Missing valid GREEN proxy')
        if g['status']!='passed': warnings.append(pred['sample_id'])
        if len(pred['stages'])!=3: raise ValueError('Validation must collect all stages')
        for stage in pred['stages']:
            rows[stage['stage']].append({'risk':stage['features']['raw_risk'],'error':int(g['green_score']<1.0)})
    stages={}
    for stage,data in rows.items():
        cal=fit_cutoff(data,stage=stage,fingerprint=run['fingerprint'],source_split='validation',max_error=a.max_error)
        if cal.n_accepted<a.min_accepted: cal=replace(cal,threshold=None,n_accepted=0,error_upper_bound=1.0)
        stages[stage]=asdict(cal)
    artifact={'schema':'medtrust.m3.calibration.v1','source_split':'validation',
        'fingerprint':run['fingerprint'],'validation_manifest_sha256':run['manifest_sha256'],
        'green_sha256':hashlib.sha256(a.green.read_bytes()).hexdigest(),
        'max_error_proxy':a.max_error,'min_accepted':a.min_accepted,
        'n_validation':len(files),'error_proxy_count':sum(r['error'] for r in rows[1]),
        'green_parse_warning_ids':warnings,'stages':stages,
        'guarantee':'Pointwise Wilson diagnostic after threshold search; no simultaneous or clinical guarantee',
        'test_labels_used':False}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(artifact,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in artifact.items() if k!='stages'}))
    print(json.dumps({s:{k:v for k,v in c.items() if k not in ('risk_knots','error_frequencies','fingerprint')} for s,c in stages.items()}))


if __name__=='__main__': main()

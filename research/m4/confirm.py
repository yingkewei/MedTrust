"""Reference-free online confirmation driver; final sealing precedes inference."""
import argparse,base64,json,hashlib,time,urllib.request,urllib.error,sys,traceback
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[2];sys.path[:0]=[str(SOURCE),str(SOURCE/'src')]
from research.m3_1.runtime import sha,write_json
from research.m4.contracts import validate_manifest


def post(url,payload):
    req=urllib.request.Request(url+'/analyze',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','X-MedTrust-Local':'1'})
    waiting=0
    while True:
        try:
            with urllib.request.urlopen(req,timeout=900) as r:response=json.load(r)
            response['admission_busy_replies']=waiting;return response
        except urllib.error.HTTPError as e:
            if e.code!=409 or waiting>=900:raise
            # No inference started: waiting for admission is NOT a model retry.
            waiting+=1;time.sleep(1)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--backend',default='http://127.0.0.1:8765')
    a=p.parse_args();assert not a.out.exists();manifest=validate_manifest(json.loads(a.manifest.read_text()))
    config=json.loads((SOURCE/'configs/m4_protocol.json').read_text());methods=config['methods'];root=a.root.resolve()
    with urllib.request.urlopen(a.backend+'/health',timeout=10) as response:health=json.load(response)
    assert health['backend_sha256']==sha(SOURCE/'research/m4/backend.py') and health['protocol_sha256']==sha(SOURCE/'configs/m4_protocol.json')
    caldir=root/'outputs/m3_1/real_20261202/study-r02-labeled/calibration'
    cals={str(p.relative_to(caldir)):sha(p) for p in caldir.rglob('seed-42.json')}
    core={str(p.relative_to(SOURCE)):sha(p) for p in sorted((SOURCE/'research/m4').glob('*.py'))}
    # SE is a score ablation of F21C. Its map is fitted only on OLD validation.
    from medtrust.routing.calibration import fit_cutoff
    from dataclasses import asdict
    prior=root/'outputs/m3_1/real_20261202'
    labels={r['sample_id']:r['error_proxy'] for r in json.loads((prior/'green-r01/labels.json').read_text())['results'] if r['cohort']=='validation' and r['seed']==42}
    se_rows=[]
    for path in sorted((prior/'collection-validation/seed-42/D2C_FORCE21').glob('train-*.json')):
        r=json.loads(path.read_text());se_rows.append(dict(risk=r['stages'][-1]['fixed_scores']['SE'],error=labels[r['sample_id']]))
    se_fp=hashlib.sha256(('SE:'+sha(SOURCE/'configs/m4_protocol.json')).encode()).hexdigest()
    se_map=asdict(fit_cutoff(se_rows,stage=3,fingerprint=se_fp,source_split='validation',max_error=.2))
    write_json(a.out/'se-validation-map.json',dict(mapping=se_map,rows_sha256=hashlib.sha256(json.dumps(se_rows,sort_keys=True).encode()).hexdigest(),labels_sha256=sha(prior/'green-r01/labels.json'),test_labels_used=False))
    freeze=dict(status='frozen_before_test_inference_and_GREEN',timestamp=time.time(),manifest_sha256=sha(a.manifest),
        config=config,config_sha256=sha(SOURCE/'configs/m4_protocol.json'),runtime_source=core,calibration_sha256=cals,
        models=json.loads((SOURCE/'configs/m3_1_v2.json').read_text())['models'],m31_config_sha256=sha(SOURCE/'configs/m3_1_v2.json'),se_map_sha256=sha(a.out/'se-validation-map.json'),
        old_src_fingerprint='2cd0f7e52a3c08641fff4f61d0e77f50ba9bd08002bf4d74b695340c5915f311',
        calibration_source='M3.1 validation30 only; fixed seed42 maps, no refitting on official test',seed=42,
        test_error_labels_seen=False,methods=methods,patient_independence='unknown')
    write_json(a.out/'freeze.json',freeze)
    state=dict(status='running',completed=0,failures=0,images=len(manifest['samples']),methods=methods,seed=42,freeze_sha256=sha(a.out/'freeze.json'))
    write_json(a.out/'run.json',state)
    for index,sample in enumerate(manifest['samples']):
        image=(a.manifest.parent/sample['image_path']).resolve();assert image.is_relative_to(a.manifest.parent.resolve()) and sha(image)==sample['image_bytes_sha256']
        encoded=base64.b64encode(image.read_bytes()).decode();order=methods[index%len(methods):]+methods[:index%len(methods)]
        for method in order:
            while (a.out/'pause').exists():
                state['paused_for_UI_development']=True;write_json(a.out/'run.json',state);time.sleep(.5)
            state['paused_for_UI_development']=False
            started=time.perf_counter()
            try:
                response=post(a.backend,dict(image_base64=encoded,question=sample['question'],method=method,strict=False,seed=42,research_only=True,sample_id=sample['sample_id'],trace=True))
                assert response['status']=='passed' and response['trace']['simulated'] is False
                record=response['trace'];record['public_result']=response['result'];record['request_wall_ms']=(time.perf_counter()-started)*1000
                record['admission_busy_replies']=response['admission_busy_replies'];record['completed_epoch_s']=time.time()
                state['completed']+=1
            except Exception as e:
                record=dict(status='failed',simulated=False,sample_id=sample['sample_id'],method=method,error_type=type(e).__name__,traceback=traceback.format_exc())
                state['failures']+=1
            write_json(a.out/method/(sample['sample_id']+'.json'),record);write_json(a.out/'run.json',state)
            print(json.dumps(dict(method=method,completed=state['completed'],failures=state['failures'])),flush=True)
    state['status']='passed' if state['failures']==0 else 'failed';write_json(a.out/'run.json',state)


if __name__=='__main__':main()

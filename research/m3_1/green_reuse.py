"""Prepare/merge offline GREEN with exact image+question+reference+answer reuse.

Only development/validation are admitted. New evaluation delegates unchanged
to scripts/run_green_offline.py in the existing isolated GREEN environment.
"""
import argparse
import hashlib
import json
from pathlib import Path


def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_bytes((json.dumps(d,indent=2,allow_nan=False)+'\n').encode());tmp.replace(p)
def signature(image,question,reference,answer):
    return hashlib.sha256(json.dumps([image,question,reference,answer],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def prepare(root,study,out):
    if out.exists():raise ValueError('Use a new GREEN preparation directory')
    references={};images={}
    for cohort in ('development','validation'):
        frozen=root/'data/m3_frozen_20261201'/cohort
        references[cohort]={r['sample_id']:r for r in read(frozen/'offline_references.json')['references']}
        images[cohort]={r['sample_id']:r for r in read(frozen/'manifest.json')['samples']}
    cache={}
    prior_specs=[('development',root/'outputs/m2/gpu_run_20261130/green.json',root/'outputs/m2/gpu_run_20261130/baseline',root/'data/m2_development/offline_references.json'),
                 ('validation',root/'outputs/m3/phase2_20261201/validation-green.json',root/'outputs/m3/phase2_20261201/validation/collection',root/'data/m3_frozen_20261201/validation/offline_references.json')]
    for cohort,greenpath,predictions,refpath in prior_specs:
        report=read(greenpath)
        if report.get('revision')!='832389d56bbd45a36bbd61dfa4f0be76e99f1dad' or report.get('simulated') is not False:
            raise ValueError('Unexpected prior GREEN model/provenance')
        oldrefs={r['sample_id']:r for r in read(refpath)['references']}
        if report.get('references_sha256') and hashlib.sha256(refpath.read_bytes()).hexdigest()!=report['references_sha256']:
            raise ValueError('Prior GREEN reference file changed')
        for row in report['results']:
            sid=row['sample_id']
            if row.get('status')!='passed' or sid not in references[cohort] or sid not in oldrefs:continue
            oldpred=read(predictions/(sid+'.json'));ref=references[cohort][sid]
            if oldrefs[sid]['question']!=ref['question'] or oldrefs[sid]['reference_answer']!=ref['reference_answer']:continue
            if oldpred['question']!=ref['question']:raise ValueError('Prior prediction/reference question mismatch')
            sig=signature(images[cohort][sid]['image_rgb_sha256'],ref['question'],ref['reference_answer'],oldpred['primary_answer'])
            cache[sig]=dict(source='verified_prior_'+cohort,green_score=row['green_score'],green_analysis=row['green_analysis'],
                            prior_green_sha256=hashlib.sha256(greenpath.read_bytes()).hexdigest(),status='passed')
    items=[];pending={};reused=0
    for cohort in ('development','validation'):
        collection=study/('collection-'+cohort);run=read(collection/'run.json')
        if run['status']!='passed':raise ValueError('Collection is not complete')
        for seed in (42,20261201,20261202):
            directory=collection/f'seed-{seed}'/'D2C_FORCE21'
            records=[read(p) for p in sorted(directory.glob('train-*.json'))]
            if len(records)!=len(images[cohort]):raise ValueError('Incomplete image/seed collection')
            for pred in records:
                if pred['status']!='passed' or pred['simulated'] is not False:raise ValueError('Real successful predictions required')
                sid=pred['sample_id'];ref=references[cohort][sid]
                if pred['question']!=ref['question']:raise ValueError('New prediction/reference question mismatch')
                sig=signature(images[cohort][sid]['image_rgb_sha256'],ref['question'],ref['reference_answer'],pred['primary_answer'])
                item=dict(cohort=cohort,seed=seed,sample_id=sid,input_signature=sig,
                          question_answer_sha256=hashlib.sha256((pred['question']+'\0'+pred['primary_answer']).encode()).hexdigest())
                items.append(item)
                if sig in cache:reused+=1;continue
                if sig not in pending:
                    uid='green-'+sig[:24]
                    pending[sig]=dict(sample_id=uid,question=ref['question'],reference_answer=ref['reference_answer'])
                    write(out/'pending_predictions'/(uid+'.json'),dict(sample_id=uid,status='passed',simulated=False,
                                                                       question=pred['question'],primary_answer=pred['primary_answer']))
    plan=dict(status='pending_new_GREEN' if pending else 'all_exact_inputs_reused',simulated=False,items=items,
              preparation_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              cache=cache,pending_signatures={sig:r['sample_id'] for sig,r in pending.items()},
              total_records=len(items),exact_prior_reused_records=reused,new_unique_GREEN_inputs=len(pending),
              reuse_key='imageRGB+question+reference_answer+primary_answer; exact serialized strings',test_labels_read=False)
    write(out/'plan.json',plan)
    write(out/'pending_references.json',dict(dataset_revision='bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9',references=list(pending.values())))
    print(json.dumps({k:plan[k] for k in ('status','total_records','exact_prior_reused_records','new_unique_GREEN_inputs')}))


def merge(out,new_green=None):
    plan=read(out/'plan.json');cache=plan['cache'];pending=plan['pending_signatures']
    actual=0
    if pending:
        if new_green is None:raise ValueError('New unmatched inputs require real GREEN results')
        results=read(new_green)
        if results['status']!='passed' or results['revision']!='832389d56bbd45a36bbd61dfa4f0be76e99f1dad':raise ValueError('GREEN failed or version changed')
        rows={r['sample_id']:r for r in results['results']}
        if set(rows)!=set(pending.values()):raise ValueError('GREEN result set differs from exact pending inputs')
        for sig,uid in pending.items():
            row=rows[uid]
            if row['status']!='passed':raise ValueError('Unresolved GREEN parser failure')
            cache[sig]=dict(source='new_real_GREEN',green_score=row['green_score'],green_analysis=row['green_analysis'],status='passed')
        actual=results['num_model_calls']
    final=[]
    for item in plan['items']:
        result=cache[item['input_signature']]
        final.append({**item,**result,'error_proxy':int(result['green_score']<1)})
    write(out/'labels.json',dict(status='passed',simulated=False,results=final,new_model_calls=actual,
        exact_prior_reused_records=plan['exact_prior_reused_records'],test_labels_read=False,
        limitation='GREEN report-text proxy, not medical correctness; all dev/validation labels complete'))
    print('COMPLETE_LABEL_RECORDS',len(final),'NEW_GREEN_CALLS',actual)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=('prepare','merge'),required=True)
    p.add_argument('--project-root',type=Path);p.add_argument('--study-root',type=Path);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--new-green',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.project_root,a.study_root,a.output_dir)
    else:merge(a.output_dir,a.new_green)


if __name__=='__main__':main()

"""Prepare a seeded private review packet; never pretend a human reviewed it."""
import argparse
import json
import random
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','references','predictions','green','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text())
    if manifest['split']!='internal_test' or not manifest['frozen']:raise ValueError('Expected frozen internal test')
    refs={r['sample_id']:r for r in json.loads(a.references.read_text())['references']}
    green={r['sample_id']:r for r in json.loads(a.green.read_text())['results']}
    samples=sorted(manifest['samples'],key=lambda r:r['sample_id'])
    random.Random(20261201).shuffle(samples)
    rows=[]
    for sample in samples[:12]:
        sid=sample['sample_id'];pred=json.loads((a.predictions/(sid+'.json')).read_text())
        rows.append({'sample_id':sid,'image_path':str((a.manifest.parent/sample['image_path']).resolve()),
            'question':sample['question'],'reference_answer':refs[sid]['reference_answer'],
            'primary_answer':pred['primary_answer'],'green_score':green[sid]['green_score'],
            'green_analysis':green[sid]['green_analysis'],'reviewer':None,'human_correctness':None,
            'clinical_ambiguity':None,'review_notes':None,'human_verified':False})
    output={'status':'awaiting_human_review','human_verified':False,'seed':20261201,
        'selection':'12 uniformly sampled frozen internal test images; no strategy tuning',
        'records':rows,'purpose':'Audit reference ambiguity and GREEN proxy limitations; do not modify frozen test strategy'}
    a.output.write_text(json.dumps(output,indent=2))
    print('PRIVATE_REVIEW_PACKET_READY',len(rows),'human_verified=false')


if __name__=='__main__':main()

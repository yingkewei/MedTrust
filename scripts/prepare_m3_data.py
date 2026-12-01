"""Freeze reviewed image partitions; online manifests never contain references."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from medtrust.data.partitions import REVISION, assert_disjoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--proposal',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--development-manifest',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    from PIL import Image
    import pyarrow.parquet as pq
    from prepare_vqarad import EXPECTED
    proposal=json.loads(a.proposal.read_text())
    review=json.loads(a.review.read_text())
    if review['test_answers_read'] or not review['flagged_pair_review']:
        raise ValueError('Image review is missing or used test answers')
    review_hash=hashlib.sha256(a.review.read_bytes()).hexdigest()
    modality={r['image_rgb_sha256']:r['modality'] for r in review['modalities']}
    eligible={}; test_hashes=set()
    for split in ('train','test'):
        name=next(n for n in EXPECTED if n.startswith(split+'-'))
        path=a.dataset_dir/'data'/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=EXPECTED[name]:
            raise ValueError('Dataset SHA mismatch')
        columns=None if split=='train' else ['image']
        for i,r in enumerate(pq.read_table(path,columns=columns).to_pylist()):
            with Image.open(io.BytesIO(r['image']['bytes'])) as im:
                rgb=im.convert('RGB')
                h=hashlib.sha256(f'RGB:{rgb.width}:{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
            if split=='test': test_hashes.add(h)
            elif r['answer'].lower() not in ('yes','no'): eligible.setdefault(h,(i,r))
    eligible={h:r for h,r in eligible.items() if h not in test_hashes}
    assert len(eligible)==91 and set(modality)==set(eligible)
    development=json.loads(a.development_manifest.read_text())
    dev={s['image_rgb_sha256'] for s in development['samples']}
    assignments={r['image_rgb_sha256']:r['partition'].replace('_proposal','') for r in proposal['proposal']}
    quarantined={r['second'] for r in review['additional_related_candidates']}
    if quarantined & dev: raise ValueError('Do not remove frozen M2 development images')
    for h in quarantined:
        old=assignments[h]; assignments[h]='quarantine'
        if old=='validation':
            replacement=min(k for k,v in assignments.items() if v=='internal_test' and modality[k]==modality[h])
            assignments[replacement]='validation'
    if {h for h,v in assignments.items() if v=='development'} != dev:
        raise ValueError('Frozen M2 development identity changed')
    manifests=[]; counts={}; distributions={}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    if (a.output_dir/'freeze.json').exists(): raise ValueError('Refuse to overwrite a frozen split')
    for split in ('development','validation','internal_test'):
        folder=a.output_dir/split; (folder/'images').mkdir(parents=True,exist_ok=True)
        samples=[]; refs=[]; distribution={}
        for h in sorted(k for k,v in assignments.items() if v==split):
            i,r=eligible[h]; sid=f'train-{i:04d}-{h[:12]}'
            image=r['image']['bytes']; name='images/'+h+'.img'
            (folder/name).write_bytes(image)
            samples.append({'sample_id':sid,'train_row':i,'image_path':name,'question':r['question'],
                'image_rgb_sha256':h,'image_bytes_sha256':hashlib.sha256(image).hexdigest()})
            refs.append({'sample_id':sid,'question':r['question'],'reference_answer':r['answer']})
            distribution[modality[h]]=distribution.get(modality[h],0)+1
        m={'schema':'medtrust.m3.partition.v1','frozen':True,'split':split,'dataset_revision':REVISION,
           'review_sha256':review_hash,'samples':samples}
        manifests.append(m); counts[split]=len(samples); distributions[split]=distribution
        (folder/'manifest.json').write_text(json.dumps(m,indent=2))
        (folder/'offline_references.json').write_text(json.dumps({'dataset_revision':REVISION,'references':refs},indent=2))
    assert_disjoint(*manifests)
    freeze={'status':'frozen','dataset_revision':REVISION,'review_sha256':review_hash,
        'counts':counts,'quarantined_images':sorted(quarantined),'modality_visual_inference':distributions,
        'test_answers_read':False,'human_expert_verified':False,'patient_disjoint':'not_established',
        'policy':'Keep M2 development20; quarantine possible related MRI; preserve validation30 by same-modality replacement; internal40',
        'manifests':{s:hashlib.sha256((a.output_dir/s/'manifest.json').read_bytes()).hexdigest() for s in counts}}
    (a.output_dir/'freeze.json').write_text(json.dumps(freeze,indent=2))
    print(json.dumps(freeze))


if __name__=='__main__': main()

"""Official-test IMAGE/QUESTION audit only; never read answers/error labels."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('project-root','dataset-dir','frozen-root','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args()
    sys.path.insert(0,str(a.project_root/'src'))
    from medtrust.runtime_paths import configure_runtime
    configure_runtime(a.project_root)
    import numpy as np
    from scipy.fft import dctn
    import pyarrow.parquet as pq
    from PIL import Image, ImageDraw
    if a.output_dir.exists(): raise ValueError('Use a new audit directory')
    a.output_dir.mkdir(parents=True)

    def feature(data):
        with Image.open(io.BytesIO(data)) as image:
            rgb=image.convert('RGB'); width,height=rgb.size
            digest=hashlib.sha256(f'RGB:{width}:{height}:'.encode()+rgb.tobytes()).hexdigest()
            gray=np.asarray(rgb.convert('L').resize((9,8),Image.Resampling.LANCZOS))
            bits=(gray[:,:-1]>gray[:,1:]).reshape(-1)
            dh=sum(int(v)<<i for i,v in enumerate(bits))
            low=dctn(np.asarray(rgb.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=float),norm='ortho')[:8,:8].reshape(-1)
            ph=sum(int(v)<<i for i,v in enumerate(low>np.median(low[1:])))
            canonical=hashlib.sha256(rgb.resize((128,128),Image.Resampling.LANCZOS).tobytes()).hexdigest()
        return dict(image_rgb_sha256=digest,image_bytes_sha256=hashlib.sha256(data).hexdigest(),
                    width=width,height=height,dhash=dh,phash=ph,canonical128=canonical)

    def near(x,y):
        dd=(x['dhash']^y['dhash']).bit_count();pd=(x['phash']^y['phash']).bit_count()
        exact=x['canonical128']==y['canonical128']
        similar_aspect=abs((x['width']/x['height'])/(y['width']/y['height'])-1)<=.1
        return exact or dd<=4 or (pd<=6 and similar_aspect),dict(dhash_distance=dd,phash_distance=pd,same_canonical128=exact)

    path=next((a.dataset_dir/'data').glob('test-*.parquet'))
    # Enforced column projection: no reference answer or correctness label loaded.
    rows=pq.read_table(path,columns=['image','question']).to_pylist()
    images={}; raw={}
    for index,row in enumerate(rows):
        data=row['image']['bytes'];f=feature(data);h=f['image_rgb_sha256']
        images.setdefault(h,{**f,'questions':[]})['questions'].append(dict(test_row=index,question=row['question']))
        raw.setdefault(h,data)
    old={}
    for split in ('development','validation','internal_test'):
        manifest=json.loads((a.frozen_root/split/'manifest.json').read_text())
        for sample in manifest['samples']:
            h=sample['image_rgb_sha256'];data=(a.frozen_root/split/sample['image_path']).read_bytes()
            old[h]={**feature(data),'split':split};raw.setdefault(h,data)
    # The previously quarantined image also counts as prior exposure.
    quarantine=set(json.loads((a.frozen_root/'freeze.json').read_text())['quarantined_images'])
    if quarantine:
        for row in pq.read_table(next((a.dataset_dir/'data').glob('train-*.parquet')),columns=['image']).to_pylist():
            f=feature(row['image']['bytes']);h=f['image_rgb_sha256']
            if h in quarantine:
                old[h]={**f,'split':'quarantined'};raw.setdefault(h,row['image']['bytes'])
    cross=[];within=[];keys=sorted(images);adj={h:set() for h in keys}
    for i,h in enumerate(keys):
        for oldh, prior in old.items():
            flag,details=near(images[h],prior)
            if flag or h==oldh:
                cross.append(dict(official=h,prior=oldh,prior_split=prior['split'],exact_rgb=h==oldh,**details))
        for other in keys[i+1:]:
            flag,details=near(images[h],images[other])
            if flag:
                within.append(dict(first=h,second=other,**details));adj[h].add(other);adj[other].add(h)
    groups=[];seen=set();excluded={r['official'] for r in cross}
    for h in keys:
        if h in seen:continue
        group=set();todo=[h]
        while todo:
            x=todo.pop()
            if x in group:continue
            group.add(x);todo.extend(adj[x]-group)
        seen|=group;groups.append(sorted(group))
    selected=[];group_manifest=[]
    folder=a.output_dir/'images';folder.mkdir()
    for index,group in enumerate(groups):
        blocked=bool(set(group)&excluded);group_id=f'official-image-group-{index:03d}'
        group_manifest.append(dict(group_id=group_id,images=group,conservatively_quarantined=blocked))
        if blocked:continue
        h=min(group);question=min(images[h]['questions'],key=lambda r:r['test_row'])
        name=h+'.img';(folder/name).write_bytes(raw[h])
        selected.append(dict(sample_id='official-'+str(question['test_row']).zfill(4)+'-'+h[:12],
                             image_path='images/'+name,image_group=group_id,**images[h],**question))
        selected[-1].pop('questions')
    # Contact sheets contain images only, not answers, GREEN or model predictions.
    pairlist=[(r['official'],r['prior'],'cross '+r['prior_split']) for r in cross]+[(r['first'],r['second'],'within') for r in within]
    for page,start in enumerate(range(0,len(pairlist),8)):
        batch=pairlist[start:start+8];canvas=Image.new('RGB',(720,200*len(batch)),'white');draw=ImageDraw.Draw(canvas)
        for row,(first,second,label) in enumerate(batch):
            for column,h in enumerate((first,second)):
                with Image.open(io.BytesIO(raw[h])) as image:
                    thumb=image.convert('RGB');thumb.thumbnail((340,170))
                    canvas.paste(thumb,(column*360,row*200+25))
                draw.text((column*360,row*200),f'{start+row}: {label} {h[:12]}',fill='black')
        canvas.save(a.output_dir/f'near-pairs-{page:03d}.png')
    report=dict(schema='medtrust.m3.1.official_image_audit.v1',status='image_audit_complete_conservative_quarantine',
        dataset_revision='bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9',test_columns_read=['image','question'],
        test_answers_read=False,test_error_labels_read=False,model_inference_calls=0,
        test_rows=len(rows),unique_test_images=len(images),prior_images=len(old),
        exact_cross_rgb=sum(r['exact_rgb'] for r in cross),cross_near_flags=len(cross),within_near_flags=len(within),
        candidate_image_groups=len(groups),quarantined_image_groups=sum(g['conservatively_quarantined'] for g in group_manifest),
        selected_one_question_per_group=len(selected),selection='lexicographically smallest image hash in non-quarantined group, lowest test row question',
        grouping='conservative perceptual-image graph only; NOT NLI semantic clustering or patient identity',
        near_rule='canonical128 equality OR dHash<=4 OR (pHash<=6 AND aspect ratio within10%)',
        official_open_ended_question_eligibility='pending_separate_protocol; answer-free selection includes all question types',
        patient_independence='not_established',confirmatory_evaluation_allowed=False,
        cross_pairs=cross,within_pairs=within,groups=group_manifest,samples=selected)
    (a.output_dir/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('cross_pairs','within_pairs','groups','samples')}))


if __name__=='__main__':main()

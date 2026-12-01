"""Audit fixed VQA-RAD image overlap; freeze train-only image-disjoint development data."""
import argparse,hashlib,io,json,random,sys
from pathlib import Path
REVISION='bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9'
EXPECTED={
 'train-00000-of-00001-eb8844602202be60.parquet':'b07c3441467b99060e5ec412ddd05be06f86f01f23bfa3debfbbcab47874a06e',
 'test-00000-of-00001-e5bc3d208bb4deeb.parquet':'eb520bdab1116dd4f420120da19049d2315389fa126d031f65ec42e153264ea7',
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=Path('data/m2_development'))
    p.add_argument('--count',type=int,default=20)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if not 10<=a.count<=20: raise ValueError('Choose 10--20 independent images')
    import pyarrow.parquet as pq
    from PIL import Image
    def split(which):
        name=next(n for n in EXPECTED if n.startswith(which+'-'))
        path=a.dataset_dir/'data'/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=EXPECTED[name]: raise ValueError('Official dataset SHA256 mismatch')
        # The audit process can see labels; generated online inputs never include them.
        rows=pq.read_table(path).to_pylist()
        for i,r in enumerate(rows):
            data=r['image']['bytes']
            if not isinstance(data,bytes): raise ValueError('Expected embedded image bytes')
            with Image.open(io.BytesIO(data)) as img:
                rgb=img.convert('RGB')
                h=hashlib.sha256(f'RGB:{rgb.width}:{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
            r.update(_row=i,_rgb=h,_bytes=hashlib.sha256(data).hexdigest())
        return rows
    train,test=split('train'),split('test')
    train_hashes={r['_rgb'] for r in train}
    test_hashes={r['_rgb'] for r in test}
    eligible={}
    for r in train:
        if r['_rgb'] not in test_hashes and r['answer'].lower() not in ('yes','no'):
            eligible.setdefault(r['_rgb'],r)
    hashes=sorted(eligible)
    random.Random(a.seed).shuffle(hashes)
    if len(hashes)<a.count: raise ValueError(f'Only {len(hashes)} eligible independent development images')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/'images').mkdir(exist_ok=True)
    samples=[]
    refs=[]
    for h in hashes[:a.count]:
        r=eligible[h]
        sample_id=f'train-{r["_row"]:04d}-{h[:12]}'
        name='images/'+h+'.img'
        (a.output_dir/name).write_bytes(r['image']['bytes'])
        samples.append({'sample_id':sample_id,'train_row':r['_row'],'image_path':name,'question':r['question'],
                        'image_rgb_sha256':h,'image_bytes_sha256':r['_bytes']})
        refs.append({'sample_id':sample_id,'question':r['question'],'reference_answer':r['answer']})
    manifest={'dataset_id':'flaviagiammarino/vqa-rad','dataset_revision':REVISION,
              'split':'train_image_disjoint_development','seed':a.seed,'samples':samples}
    (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (a.output_dir/'offline_references.json').write_text(json.dumps({'dataset_revision':REVISION,'references':refs},indent=2),encoding='utf-8')
    audit={'test_type':'real_dataset_image_split_audit','simulated':False,'dataset_revision':REVISION,
           'train_rows':len(train),'test_rows':len(test),'train_unique_rgb_images':len(train_hashes),
           'test_unique_rgb_images':len(test_hashes),'shared_rgb_images':len(train_hashes&test_hashes),
           'shared_encoded_images':len({r['_bytes'] for r in train}&{r['_bytes'] for r in test}),
           'eligible_train_only_open_images':len(eligible),'development_images':len(samples),
           'development_test_image_overlap':len({s['image_rgb_sha256'] for s in samples}&test_hashes),
           'selection':'seeded shuffle of sorted train-only image hashes; first open question by original row',
           'limitation':'Exact encoded/decoded hashes do not rule out all visually similar near duplicates.'}
    (a.output_dir/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit))


if __name__=='__main__': main()

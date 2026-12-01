"""Unlabelled image audit and UNREVIEWED split proposal, never final test activation."""
import argparse,hashlib,io,json,random,re
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--development-manifest',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    import pyarrow.parquet as pq
    from PIL import Image
    def images(rows):
        result={}
        for row in rows:
            with Image.open(io.BytesIO(row['image']['bytes'])) as img:
                rgb=img.convert('RGB')
                sha=hashlib.sha256(f'RGB:{rgb.width}:{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
                small=rgb.convert('L').resize((9,8),Image.Resampling.LANCZOS)
                pixels=list(small.getdata())
                dhash=sum(int(pixels[y*9+x]>pixels[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))
                canonical=hashlib.sha256(rgb.resize((128,128),Image.Resampling.LANCZOS).tobytes()).hexdigest()
            item=result.setdefault(sha,{'dhash':dhash,'canonical':canonical,'questions':[],'open':False})
            if 'question' in row: item['questions'].append(row['question'])
            if 'answer' in row and row['answer'].lower() not in ('yes','no'): item['open']=True
        return result
    trainfile=next((a.dataset_dir/'data').glob('train-*.parquet'))
    testfile=next((a.dataset_dir/'data').glob('test-*.parquet'))
    train=images(pq.read_table(trainfile).to_pylist())
    test=images(pq.read_table(testfile,columns=['image']).to_pylist())
    eligible={k:v for k,v in train.items() if k not in test and v['open']}
    dev={x['image_rgb_sha256'] for x in json.loads(a.development_manifest.read_text())['samples']}
    assert len(eligible)==91 and len(dev)==20 and dev<=set(eligible)
    remaining=sorted(set(eligible)-dev); random.Random(7301).shuffle(remaining)
    assignments={k:'development' for k in dev}
    assignments.update({k:'validation_proposal' for k in remaining[:30]})
    assignments.update({k:'internal_test_proposal' for k in remaining[30:]})
    keys=sorted(eligible); pairs=[]; official=[]
    for i,first in enumerate(keys):
        for second in keys[i+1:]:
            distance=(eligible[first]['dhash']^eligible[second]['dhash']).bit_count()
            if distance<=4:
                pairs.append({'first':first,'second':second,'dhash_distance':distance,
                              'same_resized_rgb':eligible[first]['canonical']==eligible[second]['canonical'],
                              'cross_proposed_partition':assignments[first]!=assignments[second]})
        for second,other in test.items():
            distance=(eligible[first]['dhash']^other['dhash']).bit_count()
            if distance<=4: official.append({'train':first,'official_test':second,'dhash_distance':distance})
    patterns={'CT':r'\bct\b|computed tomography','MRI':r'\bmri?\b|\bt1\b|\bt2\b|flair|magnetic resonance',
              'XRAY':r'x.?ray|radiograph','ULTRASOUND':r'ultrasound|sonogra'}
    mentions={}; counts={}
    for k,v in eligible.items():
        matched=sorted(name for name,pattern in patterns.items() if any(re.search(pattern,q,re.I) for q in v['questions']))
        name='+'.join(matched) or 'unknown'
        mentions[k]=matched; counts[name]=counts.get(name,0)+1
    result={'status':'proposal_requires_review','eligible_images':91,'development_images':20,
            'validation_proposal':30,'internal_test_proposal':41,'seed':7301,'freeze_allowed':False,
            'near_duplicate_candidates':len(pairs),'cross_partition_candidates':sum(x['cross_proposed_partition'] for x in pairs),
            'near_official_test_candidates':len(official),'unverified_question_mentions':counts,
            'modality_verified':False,'test_answers_read':False,
            'limitation':'dHash<=4 is a review flag, not proof of same patient/case; question mentions are not verified modalities',
            'pairs':pairs,'official_test_pairs':official,
            'proposal':[{'image_rgb_sha256':k,'partition':assignments[k],'question_mentions':mentions[k],'review':'pending'} for k in keys]}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/'partition-audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('pairs','official_test_pairs','proposal')}))


if __name__=='__main__': main()

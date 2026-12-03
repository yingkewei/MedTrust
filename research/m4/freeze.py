"""Eligibility only, then immutable manifests; never model-error-driven selection."""
import argparse,hashlib,io,json,sys
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[2];sys.path[:0]=[str(SOURCE),str(SOURCE/'src')]
from research.m3_1.runtime import sha,write_json,configure_v2_runtime


def is_open(answer):
    return answer.lower() not in ('yes','no')


def choose_group(group,indexed):
    usable=sorted(h for h in group['images'] if h in indexed)
    if group['conservatively_quarantined'] or not usable:return None
    h=usable[0];index,row=min(indexed[h],key=lambda x:x[0]);return h,index,row


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve();out=a.out.resolve()
    assert out.is_relative_to(root/'data') and not out.exists();configure_v2_runtime(root)
    import pyarrow.parquet as pq
    from PIL import Image
    auditpath=root/'outputs/m3_1/real_20261202/official-audit-r01/audit.json';audit=json.loads(auditpath.read_text())
    parquet=list((root/'data').rglob('test-*.parquet'));assert len(parquet)==1
    assert sha(parquet[0])=='eb520bdab1116dd4f420120da19049d2315389fa126d031f65ec42e153264ea7'
    rows=pq.read_table(parquet[0],columns=['image','question','answer']).to_pylist()
    indexed={};eligible_count=0
    for i,r in enumerate(rows):
        with Image.open(io.BytesIO(r['image']['bytes'])) as im:
            rgb=im.convert('RGB');h=hashlib.sha256(f'RGB:{rgb.width}:{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
        eligible=is_open(r['answer'])
        eligible_count+=eligible
        if eligible:indexed.setdefault(h,[]).append((i,r))
    out.mkdir(parents=True);(out/'images').mkdir();samples=[];refs=[];exclusions=[]
    old=set()
    for split in ('development','validation','internal_test'):
        old.update(s['image_rgb_sha256'] for s in json.loads((root/'data/m3_frozen_20261201'/split/'manifest.json').read_text())['samples'])
    old.update(json.loads((root/'data/m3_frozen_20261201/freeze.json').read_text())['quarantined_images'])
    for g in audit['groups']:
        chosen=choose_group(g,indexed)
        if chosen is None:
            exclusions.append(dict(group=g['group_id'],reason='prior_near_overlap' if g['conservatively_quarantined'] else 'no_open_ended_question'));continue
        h,i,r=chosen;assert h not in old;data=r['image']['bytes']
        filename='images/'+h+'.img';(out/filename).write_bytes(data)
        sid='official-'+str(i).zfill(4)+'-'+h[:12]
        samples.append(dict(sample_id=sid,image_group=g['group_id'],test_row=i,image_path=filename,question=r['question'],image_rgb_sha256=h,image_bytes_sha256=hashlib.sha256(data).hexdigest()))
        refs.append(dict(sample_id=sid,question=r['question'],reference_answer=r['answer'],image_group=g['group_id']))
    assert len(samples)==len({r['image_group'] for r in samples}) and samples
    write_json(out/'manifest.json',dict(schema='medtrust.m4.official_inputs.v1',split='official_test_confirmatory',frozen=True,dataset_revision=audit['dataset_revision'],samples=samples))
    write_json(out/'offline_references.json',dict(schema='medtrust.m4.references.v1',dataset_revision=audit['dataset_revision'],references=refs))
    write_json(out/'selection.json',dict(schema='medtrust.m4.eligibility.v1',status='inputs_frozen_not_evaluated',
        test_parquet_sha256=sha(parquet[0]),audit_sha256=sha(auditpath),total_rows=len(rows),eligible_rows=eligible_count,
        selected_groups=len(samples),excluded_groups=exclusions,selection_protocol=json.loads((SOURCE/'configs/m4_protocol.json').read_text()),
        manifest_sha256=sha(out/'manifest.json'),references_sha256=sha(out/'offline_references.json'),test_error_labels_seen=False,model_calls=0))
    print(json.dumps(dict(status='passed',eligible_rows=eligible_count,selected_groups=len(samples),excluded_groups=len(exclusions),manifest_sha256=sha(out/'manifest.json'))))


if __name__=='__main__':main()

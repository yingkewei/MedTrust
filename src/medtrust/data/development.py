import hashlib
import json
from pathlib import Path


def load_development_manifest(path: Path):
    path=Path(path).resolve()
    d=json.loads(path.read_text(encoding='utf-8'))
    if d.get('split')!='train_image_disjoint_development':
        raise ValueError('This runner accepts only frozen train-derived development inputs')
    seen=set()
    image_ids=set()
    for sample in d['samples']:
        if set(sample)!={'sample_id','image_path','image_rgb_sha256','image_bytes_sha256','question','train_row'}:
            raise ValueError('Unexpected fields; online inputs must not contain reference answers')
        image=(path.parent/sample['image_path']).resolve()
        if not image.is_relative_to(path.parent): raise ValueError('Image path escapes the development directory')
        if sample['sample_id'] in seen or sample['image_rgb_sha256'] in image_ids:
            raise ValueError('Development samples must have unique IDs and images')
        if not isinstance(sample['question'],str) or not sample['question'].strip():
            raise ValueError('Question is missing')
        if hashlib.sha256(image.read_bytes()).hexdigest()!=sample['image_bytes_sha256']:
            raise ValueError('Development image hash mismatch')
        seen.add(sample['sample_id'])
        image_ids.add(sample['image_rgb_sha256'])
    if not 10<=len(seen)<=20: raise ValueError('M2 requires 10--20 independent development images')
    return d

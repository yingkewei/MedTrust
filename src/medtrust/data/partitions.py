"""Frozen M3 online manifests: no reference labels and verified image identity."""
import hashlib
import json
from pathlib import Path

REVISION = 'bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9'
FIELDS = {'sample_id', 'train_row', 'image_path', 'question',
          'image_rgb_sha256', 'image_bytes_sha256'}


def load_partition(path: Path, expected_split: str):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if (manifest.get('schema') != 'medtrust.m3.partition.v1' or
            manifest.get('split') != expected_split or
            manifest.get('dataset_revision') != REVISION or
            manifest.get('frozen') is not True or not manifest.get('review_sha256')):
        raise ValueError('Expected a reviewed, frozen M3 partition')
    ids, hashes = set(), set()
    for sample in manifest['samples']:
        if set(sample) != FIELDS:
            raise ValueError('Online sample contains unexpected fields or reference labels')
        image = (path.parent/sample['image_path']).resolve()
        if not image.is_relative_to(path.parent):
            raise ValueError('Image outside the frozen partition')
        if (sample['sample_id'] in ids or sample['image_rgb_sha256'] in hashes or
                not isinstance(sample['question'], str) or not sample['question'].strip()):
            raise ValueError('Invalid or duplicated image/question identity')
        if hashlib.sha256(image.read_bytes()).hexdigest() != sample['image_bytes_sha256']:
            raise ValueError('Image checksum mismatch')
        ids.add(sample['sample_id']); hashes.add(sample['image_rgb_sha256'])
    if not ids:
        raise ValueError('Empty partition')
    return manifest


def assert_disjoint(*manifests):
    seen = set()
    for manifest in manifests:
        hashes = {s['image_rgb_sha256'] for s in manifest['samples']}
        if seen & hashes:
            raise ValueError('Image leakage between M3 partitions')
        seen |= hashes

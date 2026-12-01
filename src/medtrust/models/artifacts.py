"""Verify trusted transfer manifests before loading local-only model snapshots."""
import hashlib,json,re
from pathlib import Path


def verify_local_snapshot(directory: Path, repo_id: str, revision: str):
    if not re.fullmatch(r'[0-9a-f]{40}',revision): raise ValueError('Immutable model revision required')
    root=Path(directory).resolve()
    manifest=json.loads((root/'deployment_manifest.json').read_text(encoding='utf-8'))
    if manifest['model_id']!=repo_id or manifest['revision']!=revision or not manifest['files']:
        raise ValueError('Local model provenance mismatch')
    for item in manifest['files']:
        if Path(item['name']).name!=item['name']: raise ValueError('Unexpected model snapshot path')
        path=root/item['name']
        if not path.resolve().is_relative_to(root) or path.stat().st_size!=item['size']:
            raise ValueError('Model file path/size mismatch')
        digest=hashlib.sha256()
        with path.open('rb') as f:
            while block:=f.read(8*1024*1024): digest.update(block)
        if digest.hexdigest()!=item['sha256']: raise ValueError('Model file checksum mismatch')
    return manifest

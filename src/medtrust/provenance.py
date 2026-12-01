import hashlib
from pathlib import Path


def source_fingerprint():
    root=Path(__file__).resolve().parents[1]
    digest=hashlib.sha256()
    for p in sorted(root.rglob('*.py')):
        digest.update(p.relative_to(root).as_posix().encode()+b'\0'+p.read_bytes())
    return digest.hexdigest()

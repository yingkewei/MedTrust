"""Create a reproducible source-only export; private outputs/configs are excluded."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def freeze(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('Use a new immutable source directory')
    paths=set()
    for pattern in ('src/**/*.py','research/**/*.py','tests/*.py','configs/**/*.json','configs/*.example',
                    'docs/*.md','docs/*.json','docs/history/*.md','licenses/*'):
        for path in source.glob(pattern):
            if path.is_file() and '.local.' not in path.name and '__pycache__' not in path.parts:
                paths.add(path)
    for name in ('README.md','AGENTS.md','THIRD_PARTY_NOTICES.md','pyproject.toml','.gitignore'):
        if (source/name).is_file():paths.add(source/name)
    if not (source/'src/medtrust/provenance.py').is_file():raise ValueError('Expected MedTrust source root')
    output.mkdir(parents=True)
    manifest={}
    for path in sorted(paths):
        name=path.relative_to(source).as_posix();target=output/name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        data=target.read_bytes();manifest[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    (output/'source-manifest.json').write_text(json.dumps(dict(schema='medtrust.m5.1.source_export.v1',files=manifest),indent=2)+'\n')
    return dict(files=len(manifest),source_manifest_sha256=hashlib.sha256((output/'source-manifest.json').read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();print(json.dumps(freeze(a.source_root,a.output_dir)))


if __name__=='__main__':main()

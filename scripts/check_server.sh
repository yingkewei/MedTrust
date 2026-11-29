#!/usr/bin/env bash
# Read-only inventory; no installs, downloads, model loads, or credential reads.
set -u
printf '\nMEDTRUST_SERVER_CHECK_BEGIN\n'
date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
uname -srmo
printf '\nGPU\n'
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader
else
  printf 'nvidia-smi unavailable\n'
fi
printf '\nSTORAGE_AND_MEMORY\n'
df -h -x tmpfs -x devtmpfs -x squashfs 2>/dev/null
free -h
printf '\nTOOLS\n'
command -v python python3 conda git curl nvcc || true
printf '\nPYTHON_ENVIRONMENTS\n'
python3 - <<'PY'
import glob
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys

roots = [Path.home() / name for name in ('anaconda3', 'miniconda3', 'miniforge3')]
roots += [Path('/opt/conda')]
for user_disk in glob.glob('/media/userdisk*'):
    user_root = Path(user_disk) / getpass.getuser()
    roots += [user_root / name for name in ('anaconda3', 'miniconda3', 'miniforge3')]
    roots += [Path(p) for p in glob.glob(str(user_root / '*/*conda*'))]
executables = [sys.executable]
for root in roots:
    executables += [str(root / 'bin/python')]
    executables += glob.glob(str(root / 'envs/*/bin/python'))
probe = '''import importlib.metadata as m,json,sys
packages={}
for name in ('torch','torchvision','transformers','accelerate','numpy','Pillow','datasets','huggingface-hub','green-score'):
 try: packages[name]=m.version(name)
 except m.PackageNotFoundError: packages[name]=None
print(json.dumps({'python':sys.version.split()[0],'packages':packages}))
'''
seen = set()
for executable in executables:
    if not os.path.isfile(executable) or os.path.realpath(executable) in seen:
        continue
    seen.add(os.path.realpath(executable))
    try:
        result = subprocess.run([executable, '-c', probe], capture_output=True, text=True, timeout=15)
        print(json.dumps({'executable': executable, 'returncode': result.returncode,
                          'inventory': result.stdout.strip()}, ensure_ascii=True))
    except (OSError, subprocess.TimeoutExpired) as error:
        print(json.dumps({'executable': executable, 'error_type': type(error).__name__}))
print('HF_CREDENTIAL_VALUES_NOT_INSPECTED')
print('WRITABLE_STORAGE_CANDIDATES')
for disk in glob.glob('/media/userdisk*'):
    target = Path(disk) / getpass.getuser()
    if target.is_dir():
        print(json.dumps({'path': str(target), 'writable': os.access(str(target), os.W_OK)}))
PY
printf '\nNETWORK_HTTPS\n'
for endpoint in https://github.com/Merrical/VASE https://huggingface.co/google/medgemma-4b-it https://pypi.org/simple/ https://download.pytorch.org/whl/; do
  if command -v curl >/dev/null 2>&1; then
    curl --head --location --silent --output /dev/null --max-time 12 --write-out '%{http_code}\n' "$endpoint" || true
  fi
done
printf '\nMEDTRUST_SERVER_CHECK_END\n'

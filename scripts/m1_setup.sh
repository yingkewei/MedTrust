#!/usr/bin/env bash
# Explicit roots must be supplied by a private, user-approved deployment config.
set -euo pipefail
: "${MEDTRUST_ALLOWED_ROOT:?}"
: "${MEDTRUST_ROOT:?}"
: "${MEDTRUST_ENV_ROOT:?}"
: "${MEDTRUST_CONDA:?}"
export MEDTRUST_ENV="$MEDTRUST_ENV_ROOT/medtrust-m1-py311"
python3 - <<'PY'
import os
allowed=os.path.realpath(os.environ['MEDTRUST_ALLOWED_ROOT'])
for key in ('MEDTRUST_ROOT','MEDTRUST_ENV_ROOT','MEDTRUST_ENV','MEDTRUST_CONDA'):
    path=os.path.realpath(os.environ[key])
    if os.path.commonpath([allowed,path]) != allowed or path == allowed:
        raise SystemExit('Path outside the approved storage root: '+key)
print('APPROVED_PATH_CHECK=passed')
PY
mkdir -p "$MEDTRUST_ROOT"/{.cache/pip,.cache/conda-pkgs,.cache/huggingface,.cache/xdg,.tmp,.config,outputs/environment} "$MEDTRUST_ENV_ROOT"
export HF_HOME="$MEDTRUST_ROOT/.cache/huggingface"
export HF_ENDPOINT=https://huggingface.co
export PIP_CACHE_DIR="$MEDTRUST_ROOT/.cache/pip"
export CONDA_PKGS_DIRS="$MEDTRUST_ROOT/.cache/conda-pkgs"
export CONDA_ENVS_PATH="$MEDTRUST_ENV_ROOT"
export XDG_CACHE_HOME="$MEDTRUST_ROOT/.cache/xdg"
export XDG_CONFIG_HOME="$MEDTRUST_ROOT/.config"
export TMPDIR="$MEDTRUST_ROOT/.tmp"
export CONDA_REGISTER_ENVS=false
export CONDA_AUTO_UPDATE_CONDA=false
export CONDA_NOTIFY_OUTDATED_CONDA=false
export CONDA_NUMBER_CHANNEL_NOTICES=0
export CONDA_REPORT_ERRORS=false
export PYTHONDONTWRITEBYTECODE=1
export PIP_CONFIG_FILE=/dev/null
export CONDARC="$MEDTRUST_ROOT/.config/condarc"
printf 'register_envs: false\nauto_update_conda: false\nnotify_outdated_conda: false\nnumber_channel_notices: 0\n' > "$CONDARC"
printf 'M1_ENV_SETUP_BEGIN\n'
if [ ! -x "$MEDTRUST_ENV/bin/python" ]; then
  # Verify that this conda can suppress writes to ~/.conda/environments.txt.
  MEDTRUST_BASE_PY="$(dirname "$MEDTRUST_CONDA")/python"
  "$MEDTRUST_BASE_PY" - <<'PY'
from conda.base.context import context
if getattr(context,'register_envs',True) is not False:
    raise SystemExit('Conda cannot guarantee no environment registry writes outside the approved root')
print('CONDA_REGISTER_ENVS_FALSE=verified')
PY
  "$MEDTRUST_CONDA" create --prefix "$MEDTRUST_ENV" --solver classic --override-channels -c conda-forge python=3.11 pip -y
fi
MEDTRUST_PY="$MEDTRUST_ENV/bin/python"
"$MEDTRUST_PY" -c 'import sys; assert sys.version_info[:2] == (3,11); print(sys.version)'
unset PIP_EXTRA_INDEX_URL PIP_TRUSTED_HOST
MEDTRUST_INDEX="${MEDTRUST_PYPI_INDEX:-https://pypi.org/simple}"
case "$MEDTRUST_INDEX" in https://*) ;; *) echo 'A verified HTTPS package index is required' >&2; exit 2 ;; esac
"$MEDTRUST_PY" -m pip install --index-url "$MEDTRUST_INDEX" --require-hashes --disable-pip-version-check -r "$MEDTRUST_ROOT/requirements/m1-linux-py311.lock"
"$MEDTRUST_PY" -m pip check
"$MEDTRUST_PY" -m pip freeze > "$MEDTRUST_ROOT/outputs/environment/m1-pip-freeze.txt"
printf 'M1_ENV_SETUP_END\n'

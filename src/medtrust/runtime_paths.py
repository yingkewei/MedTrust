"""Per-process offline caches, always under the project directory."""
import os
from pathlib import Path


def configure_runtime(project: Path):
    project=Path(project).resolve()
    paths={'HF_HOME':'.cache/huggingface','HF_MODULES_CACHE':'.cache/huggingface/modules',
           'XDG_CACHE_HOME':'.cache/xdg','XDG_CONFIG_HOME':'.config',
           'MPLCONFIGDIR':'.cache/matplotlib','TMPDIR':'.tmp'}
    for key,relative in paths.items():
        path=project/relative
        path.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(path)
    os.environ.update(HF_ENDPOINT='https://huggingface.co',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

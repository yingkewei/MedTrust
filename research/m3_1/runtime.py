"""Pure validation for real V2 runs; no model import, reference or labels."""
import hashlib
import json
import math
from pathlib import Path
from research.m3_1.v2 import experiment_fingerprint

LOCKS = dict(medgemma='290cda5eeccbee130f987c4ad74a59ae6f196408',
             nli='2b65bccdedcead4bc685988bcc30153d4922a789',
             green='832389d56bbd45a36bbd61dfa4f0be76e99f1dad',
             precision=['bfloat16', 'float32', 'float16'])
METHODS = ('F11C', 'F21', 'F21C', 'D2C_FORCE11', 'D2C_FORCE21', 'D2C', 'D2NC')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_config(config):
    if config.get('models') != LOCKS or config.get('upstream') != '1e821a5d45d2d37d673e2055b3a6ed71d07815b8':
        raise ValueError('Model, precision or upstream lock mismatch')
    if (config.get('sampling') != dict(primary_temperature=.1, auxiliary_temperature=1., top_p=.9,
                                      max_new_tokens=200, top_k=50) or config.get('score_mode') != 'stream'
            or config.get('generation_stages') != [[5,5], [10,10]]
            or config.get('feature_probe') != [2,2] or config.get('auxiliary_batch_size') != 5):
        raise ValueError('Generation/chunk/probe profile changed; revalidate a separate protocol')
    seeds = config.get('seeds')
    if not seeds or len(set(seeds)) != len(seeds) or any(type(x) is not int or x < 0 for x in seeds):
        raise ValueError('Unique nonnegative predeclared seeds required')
    if (config.get('answer_policy', {}).get('max_error_proxy') != .2
            or config['answer_policy'].get('min_accepted') != 10
            or config['answer_policy'].get('uncalibrated_action') != 'unverified'
            or config['answer_policy'].get('stop_is_accept') is not False):
        raise ValueError('The original 20 percent error-proxy target must not change')


def descriptor(method, rules):
    if method not in METHODS:
        raise ValueError('Unknown method')
    dynamic = method.startswith('D2')
    forced = 11 if method == 'D2C_FORCE11' else 21 if method == 'D2C_FORCE21' else None
    return dict(method=method, mode='dynamic' if dynamic else 'fixed11' if method == 'F11C' else 'fixed21',
                use_cache=method != 'F21', probe_enabled=dynamic and method != 'D2NC',
                force_budget=forced, probe_rule=rules.get('probe') if method == 'D2C' else None,
                simple_rule=rules.get('simple') if method == 'D2NC' else None,
                interpretation='forced_engineering_not_algorithm_result' if forced else 'exploratory_not_confirmatory')


def execution_identity(config, *, freeze_sha, manifest_sha, split, seed, descriptor, sample_ids, role,
                       calibration_sha=None):
    validate_config(config)
    if split not in ('development', 'validation'):
        raise ValueError('V2 runner cannot access internal/official test partitions')
    if role not in ('engineering_pilot', 'development_validation_research'):
        raise ValueError('Confirmatory testing is not enabled')
    if not sample_ids or len(set(sample_ids)) != len(sample_ids):
        raise ValueError('Unique frozen image selection required')
    policy_fp = experiment_fingerprint({**config, 'policy': descriptor}, data_freeze_sha256=freeze_sha, active_seed=seed)
    execution = dict(manifest_sha256=manifest_sha, split=split, seed=seed, descriptor=descriptor,
                     sample_ids=sample_ids, role=role, policy_fingerprint=policy_fp,
                     calibration_sha256=calibration_sha)
    fp = experiment_fingerprint({**config, 'execution': execution}, data_freeze_sha256=freeze_sha, active_seed=seed)
    return fp, execution


def load_calibration(path, *, expected_fingerprint, validation_manifest_sha, stop_stage):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if (data.get('schema') != 'medtrust.m3.1.calibration.v3' or data.get('source_split') != 'validation'
            or data.get('fingerprint') != expected_fingerprint
            or data.get('validation_manifest_sha256') != validation_manifest_sha
            or data.get('frozen') is not True or data.get('max_error_proxy') != .2):
        raise ValueError('V2 calibration artifact/version/stopping-policy binding mismatch')
    if len(data.get('calibration_rows_sha256',''))!=64:
        raise ValueError('Missing calibration data fingerprint')
    stage = data['stages'].get(str(stop_stage))
    if stage is None:
        return None
    if stage.get('fingerprint') != expected_fingerprint or stage.get('stop_stage') != stop_stage:
        raise ValueError('Stopping stratum binding mismatch')
    return stage


def inside(path, allowed):
    p = Path(path).resolve(); allowed = Path(allowed).resolve()
    if not p.is_relative_to(allowed):
        raise ValueError('Path outside user-approved storage root')
    return p


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes((json.dumps(data, indent=2, allow_nan=False)+'\n').encode())
    temporary.replace(path)


def configure_v2_runtime(project):
    """Keep auxiliary CUDA/Torch caches in the approved project as well."""
    import os
    from medtrust.runtime_paths import configure_runtime
    project=Path(project).resolve();configure_runtime(project)
    extra={'CUDA_CACHE_PATH':'.cache/cuda','TORCH_HOME':'.cache/torch',
           'TRITON_CACHE_DIR':'.cache/triton','TORCHINDUCTOR_CACHE_DIR':'.cache/torchinductor',
           'HF_DATASETS_CACHE':'.cache/huggingface/datasets','JOBLIB_TEMP_FOLDER':'.tmp/joblib',
           'NUMBA_CACHE_DIR':'.cache/numba','TMP':'.tmp','TEMP':'.tmp'}
    for key,relative in extra.items():
        path=project/relative;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    return {key:os.environ[key] for key in extra}


def validate_gpu_selectors(visible):
    import re
    values=visible.split(',') if isinstance(visible,str) else []
    if len(values)!=2 or len(set(values))!=2 or any(not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',v) for v in values):
        raise ValueError('Use two distinct full GPU UUIDs, not ambiguous numeric CUDA selectors')
    return values

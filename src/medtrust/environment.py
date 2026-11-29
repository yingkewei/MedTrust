"""Read-only diagnostics that work even when GPU libraries cannot be imported."""

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.request


PACKAGES = ('torch', 'torchvision', 'transformers', 'accelerate', 'numpy', 'Pillow',
            'datasets', 'huggingface-hub', 'sentencepiece', 'protobuf', 'gradio', 'pytest', 'green-score')
ENDPOINTS = ('https://github.com/Merrical/VASE', 'https://huggingface.co/google/medgemma-4b-it',
             'https://pypi.org/simple/', 'https://download.pytorch.org/whl/')
TORCH_PROBE = '''
import json
try:
    import torch
    available = torch.cuda.is_available()
    devices = []
    if available:
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                p = torch.cuda.get_device_properties(i)
                devices.append(dict(index=i, name=p.name, total_memory_mb=p.total_memory / 2**20,
                                    bf16_supported=torch.cuda.is_bf16_supported()))
    print(json.dumps(dict(status='ok', version=torch.__version__, compiled_cuda=torch.version.cuda,
                         cuda_available=available, devices=devices)))
except ModuleNotFoundError as error:
    print(json.dumps(dict(status='missing' if error.name == 'torch' else 'error',
                         error_type=type(error).__name__)))
except Exception as error:
    print(json.dumps(dict(status='error', error_type=type(error).__name__)))
'''


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def probe_torch(timeout: float = 30) -> dict[str, Any]:
    """A broken DLL, crash or hang must not prevent the remaining inventory."""
    try:
        result = subprocess.run([sys.executable, '-c', TORCH_PROBE], capture_output=True,
                                text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'status': 'timeout', 'timeout_seconds': timeout}
    except OSError as error:
        return {'status': 'error', 'error_type': type(error).__name__}
    if result.returncode != 0:
        return {'status': 'error', 'returncode': result.returncode, 'error_type': 'ProbeProcessError'}
    try:
        probe = json.loads(result.stdout)
        if not isinstance(probe, dict) or probe.get('status') not in ('ok', 'missing', 'error'):
            raise ValueError('Invalid probe schema')
        return probe
    except (ValueError, TypeError):
        return {'status': 'error', 'error_type': 'InvalidProbeOutput'}


def gpu_blockers(report: dict[str, Any]) -> list[str]:
    torch_report = report.get('torch', {})
    if torch_report.get('status') != 'ok':
        return ['torch_unavailable']
    if torch_report.get('cuda_available') is not True:
        return ['cuda_unavailable']
    if not torch_report.get('devices'):
        return ['cuda_devices_unavailable']
    return []


def check_network() -> list[dict[str, Any]]:
    """Unauthenticated HEAD only. HTTP reachability does not prove gated model access."""
    results = []
    for endpoint in ENDPOINTS:
        try:
            request = urllib.request.Request(endpoint, method='HEAD')
            with urllib.request.urlopen(request, timeout=8) as response:
                results.append({'endpoint': endpoint, 'status': 'reachable', 'http_status': response.status})
        except urllib.error.HTTPError as error:
            results.append({'endpoint': endpoint, 'status': 'http_error', 'http_status': error.code})
        except (OSError, urllib.error.URLError) as error:
            results.append({'endpoint': endpoint, 'status': 'error', 'error_type': type(error).__name__})
    return results


def collect_environment(*, check_torch: bool = True, network: bool = False,
                        disk_path: Path | None = None) -> dict[str, Any]:
    disk = shutil.disk_usage(disk_path or Path.cwd())
    report: dict[str, Any] = {
        'schema_version': 1,
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'platform': platform.platform(),
        'python_version': platform.python_version(),
        'python_executable': sys.executable,
        'packages': package_versions(),
        'disk': {'total_gib': disk.total / 2**30, 'free_gib': disk.free / 2**30},
        'nvidia_smi_found': shutil.which('nvidia-smi') is not None,
        'torch': probe_torch() if check_torch else {'status': 'skipped'},
        'network': check_network() if network else {'status': 'not_checked'},
        'model_weights_access': 'not_checked',
        'model_inference': 'not_run',
    }
    report['gpu_blockers'] = gpu_blockers(report)
    # This is a hardware/library gate only, never an assertion of model usability.
    report['cuda_probe_passed'] = not report['gpu_blockers']
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Local JSON report (keep under gitignored outputs/)')
    parser.add_argument('--network', action='store_true', help='Also run unauthenticated HTTPS checks')
    parser.add_argument('--skip-torch', action='store_true')
    parser.add_argument('--require-gpu', action='store_true', help='Exit 2 when the CUDA probe is not ready')
    args = parser.parse_args(argv)
    report = collect_environment(check_torch=not args.skip_torch, network=args.network)
    payload = json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + '\n', encoding='utf-8')
    print(payload)
    return 2 if args.require_gpu and report['gpu_blockers'] else 0


if __name__ == '__main__':
    raise SystemExit(main())

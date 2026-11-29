"""Real CUDA and BF16 arithmetic test. This is not a model inference test."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report={'test_type':'real_gpu_operators','simulated':False,'status':'error',
            'checked_at_utc':datetime.now(timezone.utc).isoformat()}
    try:
        import torch
        assert torch.cuda.is_available(), 'CUDA unavailable'
        assert torch.cuda.is_bf16_supported(), 'BF16 unavailable'
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        x=torch.arange(1024,device='cuda',dtype=torch.float32)
        torch.testing.assert_close((x+2)*3,x*3+6,rtol=0,atol=0)
        a=torch.randn(256,256,device='cuda',dtype=torch.float32)
        b=torch.randn(256,256,device='cuda',dtype=torch.float32)
        # Compare arithmetic on the same BF16-rounded inputs to isolate matmul error.
        a_bf16,b_bf16=a.to(torch.bfloat16),b.to(torch.bfloat16)
        actual=a_bf16@b_bf16
        reference=a_bf16.float()@b_bf16.float()
        torch.cuda.synchronize()
        relative_l2=float(torch.linalg.vector_norm(actual.float()-reference)/torch.linalg.vector_norm(reference))
        assert actual.dtype==torch.bfloat16 and bool(torch.isfinite(actual).all())
        assert relative_l2<0.01, f'Unexpected BF16 error: {relative_l2}'
        report.update(status='passed',torch_version=torch.__version__,compiled_cuda=torch.version.cuda,
                      selected_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),device_name=torch.cuda.get_device_name(0),
                      capability=list(torch.cuda.get_device_capability(0)),bf16_relative_l2=relative_l2,
                      elapsed_ms=(time.perf_counter()-started)*1000,
                      peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20)
    except Exception as error:
        report.update(error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,allow_nan=False))
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())

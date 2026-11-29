"""Real local-image smoke test; raw answers are saved only to the selected local output."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_ENDPOINT']='https://huggingface.co'

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from medtrust.models.medgemma import MedGemmaModel
from medtrust.schemas import GenerationConfig


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True,help='Image source/license JSON manifest')
    parser.add_argument('--question',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--max-new-tokens',type=int,default=96)
    parser.add_argument('--sample',action='store_true')
    args=parser.parse_args()
    report={'status':'error','test_type':'real_medgemma_vqa_smoke','simulated':False,
            'checked_at_utc':datetime.now(timezone.utc).isoformat(), 'model_revision':args.revision,
            'selected_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'smoke_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    started=perf_counter()
    try:
        from PIL import Image
        source=json.loads(args.source.read_text(encoding='utf-8'))
        if source.get('license')!='CC0-1.0' or source.get('purpose')!='development_smoke':
            raise ValueError('This M1 smoke requires an explicitly licensed CC0 development fixture')
        image_bytes=args.image.read_bytes()
        if hashlib.sha256(image_bytes).hexdigest()!=source['sha256']:
            raise ValueError('Image provenance checksum mismatch')
        with Image.open(args.image) as opened:
            if opened.format not in ('JPEG','PNG'):
                raise ValueError('Only JPEG/PNG is supported for this smoke test')
            image=opened.convert('RGB')
        report.update(image_source=source,question=args.question)
        adapter=MedGemmaModel(args.model_dir,revision=args.revision)
        report['runtime']=adapter.runtime_info
        config=GenerationConfig(seed=args.seed,num_candidates=1,max_new_tokens=args.max_new_tokens,
                                do_sample=args.sample,temperature=0.1 if args.sample else 0.0)
        # Keep the first invocation and a repeat separately; neither is a benchmark score.
        runs=[]
        report['runs']=runs
        for stage in ('first_call','repeat_call'):
            batch=adapter.generate(image,args.question,config)
            runs.append({'stage':stage,**batch.to_dict(),'details':dict(adapter.last_generation_info)})
        report.update(status='passed',runtime=adapter.runtime_info,runs=runs)
    except Exception as error:
        report.update(error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
    report['total_wall_ms']=(perf_counter()-started)*1000
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    # Raw model text is kept in the local JSON, not automatically published.
    print(json.dumps({'status':report['status'],'test_type':report['test_type'],
                      'simulated':False,'model_revision':args.revision}))
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())

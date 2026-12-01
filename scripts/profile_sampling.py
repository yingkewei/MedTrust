"""Real MedGemma batch/score-mode trial. Run separate processes for each trial."""
import argparse,hashlib,json,os,sys,traceback
from pathlib import Path
os.environ['HF_ENDPOINT']='https://huggingface.co'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--upstream',type=Path,default=Path('external/VASE'))
    p.add_argument('--batch-size',type=int,choices=[1,2,5,10],required=True)
    p.add_argument('--score-mode',choices=['full','stream'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from medtrust.runtime_paths import configure_runtime
    from medtrust.provenance import source_fingerprint
    configure_runtime(Path(__file__).resolve().parents[1])
    report={'status':'error','test_type':'real_medgemma_sampling_profile','simulated':False,
            'batch_size':a.batch_size,'score_mode':a.score_mode,'selected_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
            'implementation_sha256':source_fingerprint()}
    try:
        import torch
        from PIL import Image
        from medtrust.data.development import load_development_manifest
        from medtrust.models.medgemma import MedGemmaModel
        from medtrust.schemas import GenerationConfig
        from medtrust.upstream.vase import VaseSource
        if torch.cuda.device_count()!=1 or torch.cuda.mem_get_info(0)[0]<12*2**30:
            raise ValueError('Expose exactly one sufficiently free MedGemma GPU')
        sample=load_development_manifest(a.manifest)['samples'][0]
        source=VaseSource(a.upstream)
        with Image.open(a.manifest.parent/sample['image_path']) as img:
            image=source.algorithms()['img_trans_ori'](img.convert('RGB'))
        adapter=MedGemmaModel(a.model_dir,revision='290cda5eeccbee130f987c4ad74a59ae6f196408',profile='vase')
        config=GenerationConfig(seed=42,num_candidates=10,max_new_tokens=200,do_sample=True,temperature=1.0,top_p=0.9)
        # Identical key/seed in separate full/stream processes enables exact pairing.
        report['runtime']=adapter.runtime_info
        report['runs']=[]
        for stage in ('first_call','repeat_call'):
            result=adapter.generate_candidates([image]*10,sample['question'],config,upstream=source,
                       sampling_key=sample['sample_id']+':profile',batch_size=a.batch_size,score_mode=a.score_mode)
            report['runs'].append({'stage':stage,**result})
        report['status']='passed'
    except Exception as error:
        report.update(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        if hasattr(error,'partial_result'): report['partial_generation']=error.partial_result
        try:
            import torch
            if torch.cuda.is_initialized():
                report.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                              peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        except Exception: pass
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','test_type','simulated','batch_size','score_mode')}))
    return 0 if report['status']=='passed' else 1


if __name__=='__main__': raise SystemExit(main())

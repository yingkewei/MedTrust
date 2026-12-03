"""Resident loopback backend. Complete requests serialize CUDA and score hooks."""
import argparse,base64,hashlib,io,json,os,sys,threading,time,traceback
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler

SOURCE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(SOURCE),str(SOURCE/'src')]
from research.m4.contracts import validate_request,present
from research.m3_1.runtime import configure_v2_runtime,validate_config,descriptor,load_calibration,sha,validate_gpu_selectors
from research.m3_1.v2 import SamplingPlan,StabilityRule,experiment_fingerprint,weighted_distribution
from research.m3_1.engine import run_sample
from research.m3_1.sampler import V2ChunkSampler


class MemorySampler(V2ChunkSampler):
    def __init__(self,adapter,source,image,question,sid,progress=None):
        super().__init__(adapter,source,None,question,sid);self.input_image=image;self.progress=progress
    def prepare(self):
        tick=time.perf_counter();self.lib=self.source.algorithms()
        self.image=self.lib['img_trans_ori'](self.input_image.convert('RGB'))
        self.prepare_ms=(time.perf_counter()-tick)*1000
    def generate_chunks(self,chunks):
        result={}
        for chunk in chunks:
            if self.progress:self.progress('generating_'+chunk.group,len(self.completed_ids))
            result.update(super().generate_chunks([chunk]))
            if self.progress:self.progress('semantic_scoring',len(self.completed_ids))
        return result


class ResidentEngine:
    def __init__(self,root):
        self.root=Path(root).resolve();self.lock=threading.Lock();self.loaded=False
        self.state='not_loaded';self.load_ms=None;self.progress={'phase':'not_loaded','generated_candidates':0}
        env=dict(line.split('=',1) for line in (self.root/'configs/deployment.local.env').read_text().splitlines() if line and not line.startswith('#'))
        if not self.root.is_relative_to(Path(env['MEDTRUST_ALLOWED_ROOT']).resolve()):raise ValueError('Unapproved storage root')
        configure_v2_runtime(self.root)
        self.config=json.loads((SOURCE/'configs/m3_1_v2.json').read_text());validate_config(self.config)
        self.protocol=json.loads((SOURCE/'configs/m4_protocol.json').read_text())
        self.cal_names={'F11C':'F11C','F21C':'F21C','D2NC':'simple_r0.5_s0.8','D2C':'probe_js0.02_d0.0_s0.0'}
        context_path=SOURCE/'configs/m4_calibration_context.json'
        if context_path.exists():
            context=json.loads(context_path.read_text())
            if context['max_error_proxy']!=.2 or context['seed']!=42 or context['official_test_labels_used'] is not False:raise ValueError('Invalid validation context')
            self.freeze_sha256=context['legacy_data_freeze_sha256'];self.validation_manifest_sha=context['validation_manifest_sha256']
            self.cal_files={m:SOURCE/'configs/m4_calibration_seed42'/(m+'.json') for m in self.cal_names}
            if any(sha(p)!=context['files'][m] for m,p in self.cal_files.items()):raise ValueError('Published frozen calibration checksum mismatch')
        else:
            folder=self.root/'outputs/m3_1/real_20261202/study-r02-labeled/calibration'
            self.cal_files={m:folder/n/'seed-42.json' for m,n in self.cal_names.items()}
            freeze=self.root/'data/m3_frozen_20261201/freeze.json';self.freeze_sha256=sha(freeze)
            self.validation_manifest_sha=json.loads(freeze.read_text())['manifests']['validation']
        self.cal_hashes={m:sha(p) for m,p in self.cal_files.items()}
        self.versions=dict(product='m4.v2',models=self.config['models'],vase=self.config['upstream'],seed=42,batch=5)
        import importlib.metadata
        self.versions['packages']={n:importlib.metadata.version(n) for n in ('torch','transformers','numpy','Pillow')}
        if self.versions['packages']['torch'].split('+')[0]!='2.6.0' or self.versions['packages']['transformers']!='4.53.3':raise RuntimeError('Unvalidated model environment')
    def load(self):
        import torch
        from medtrust.provenance import source_fingerprint
        from medtrust.models.medgemma import MedGemmaModel
        from medtrust.models.nli import DebertaNLI
        from medtrust.upstream.vase import VaseSource
        from medtrust.scoring.fixed import score_candidates
        if source_fingerprint()!='2cd0f7e52a3c08641fff4f61d0e77f50ba9bd08002bf4d74b695340c5915f311':raise ValueError('Historical src fingerprint drift')
        validate_gpu_selectors(os.environ.get('CUDA_VISIBLE_DEVICES'))
        if torch.cuda.device_count()!=2:raise RuntimeError('GPU_UNAVAILABLE: expose the approved GPU pair')
        for i,minimum in enumerate((10240,5120)):
            if '4070 Ti SUPER' not in torch.cuda.get_device_name(i) or torch.cuda.mem_get_info(i)[0]<minimum*2**20:raise RuntimeError('GPU_UNAVAILABLE: insufficient approved resources')
            x=torch.ones((32,32),device=f'cuda:{i}',dtype=torch.bfloat16)
            if not bool(((x@x)==32).all()):raise RuntimeError('BF16 device test failed')
            del x
        tick=time.perf_counter();self.source=VaseSource(self.root/'external/VASE')
        self.adapter=MedGemmaModel(self.root/'models_cache/medgemma-4b-it-290cda5eeccb',revision=self.config['models']['medgemma'],profile='vase')
        self.nli=DebertaNLI(self.root/'models_cache/deberta-v2-xlarge-mnli-2b65bccdedce',upstream=self.source,device='cuda:1')
        library=self.source.algorithms()
        self.fixed=lambda ids,o,v:score_candidates(ids,[torch.tensor(x) for x in o],[torch.tensor(x) for x in v],library)
        self.loaded=True;self.state='ready';self.load_ms=(time.perf_counter()-tick)*1000
    def analyze(self,payload):
        p=validate_request(payload)
        from PIL import Image
        data=base64.b64decode(p['image_base64'],validate=True)
        if len(data)>10*1024*1024:raise ValueError('Image exceeds10MiB')
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in ('PNG','JPEG') or original.width*original.height>16_000_000 or max(original.size)>8192:raise ValueError('Unsupported image format or dimensions')
            original.load();image=original.convert('RGB').copy()
        sid=p.get('sample_id') or 'live-'+hashlib.sha256(image.tobytes()+p['question'].encode()).hexdigest()[:24]
        if not self.lock.acquire(blocking=False):raise BlockingIOError('BUSY: one inference request at a time')
        failed=False
        try:
            self.progress={'phase':'loading_models' if not self.loaded else 'preparing_image','generated_candidates':0}
            if not self.loaded:self.load()
            self.state='running';self.nli.calls.clear();before=0;tick=time.perf_counter()
            def progress(phase,count):self.progress={'phase':phase,'generated_candidates':count,'method':p['method']}
            sampler=MemorySampler(self.adapter,self.source,image,p['question'],sid,progress)
            plan=SamplingPlan(sid,42);method=p['method']
            if method=='DIRECT':
                sampler.prepare();pool=sampler.generate_chunks([plan.chunks[0]])
                raw=dict(status='passed',simulated=False,sample_id=sid,primary_answer=pool['p0']['text'],candidates=pool,
                    generated_candidates=1,stages=[],probes=[],elapsed_ms=(time.perf_counter()-tick)*1000,
                    telemetry=sampler.telemetry(),answer_action='unverified',calibrated_risk=None,raw_ranking_score=None)
            else:
                spec=descriptor(method,{'probe':self.protocol['probe_rule'],'simple':self.protocol['simple_rule']})
                fp=experiment_fingerprint({**self.config,'policy':spec},data_freeze_sha256=self.freeze_sha256,active_seed=42)
                calfile=self.cal_files[method]
                if sha(calfile)!=self.cal_hashes[method]:raise RuntimeError('Calibration artifact changed after service start')
                cal={n:load_calibration(calfile,expected_fingerprint=fp,validation_manifest_sha=self.validation_manifest_sha,stop_stage=n) for n in (11,21)}
                execution=hashlib.sha256((fp+sid+sha(SOURCE/'configs/m4_protocol.json')).encode()).hexdigest()
                raw=run_sample(sid,p['question'],sampler,self.source.cluster_function(),self.nli,plan=plan,
                    fingerprint=execution,policy_fingerprint=fp,simulated=False,mode=spec['mode'],
                    rule=StabilityRule(**spec['probe_rule']) if spec['probe_rule'] else None,
                    simple_rule=spec['simple_rule'],probe_enabled=spec['probe_enabled'],use_cache=True,
                    fixed_scorer=self.fixed,calibrations=cal)
                final=raw['stages'][-1];official=final['fixed_scores']
                # Display the distributions ALREADY returned by verified fixed.py,
                # including empty semantic slots retained by upstream overwrites.
                raw['cluster_summary']=[dict(cluster=k,original_weight=official['aligned_original_distribution'][k],
                    perturbed_weight=official['aligned_perturbed_distribution'][k],vase_weight=value,
                    candidate_count=final['semantic_ids'].count(k)) for k,value in enumerate(official['vase_distribution'])]
            calls=self.nli.calls[before:]
            raw.update(condition=method,question=p['question'],seed=42,input_image_bytes_sha256=hashlib.sha256(data).hexdigest(),nli_actual_calls=len(calls),nli_calls=calls,
                nli_peak_allocated_mib=max([c['peak_allocated_mib'] for c in calls],default=None))
            result=present(raw,p['strict'],self.versions)
            response={'status':'passed','result':result,'load_ms':self.load_ms}
            if p.get('trace') and not p['strict']:response['trace']=raw
            self.progress={'phase':'complete','generated_candidates':raw['generated_candidates'],'method':method}
            return response
        except Exception:
            failed=True;self.progress={'phase':'error','generated_candidates':0}
            if not self.loaded:
                for name in ('adapter','nli'):
                    if hasattr(self,name):delattr(self,name)
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:pass
            raise
        finally:self.state='error' if failed else 'ready' if self.loaded else 'not_loaded';self.lock.release()


def serve(engine,port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass  # never log image/question/request data
        def send(self,code,data):
            body=json.dumps(data,allow_nan=False).encode();self.send_response(code)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path!='/health':return self.send(404,{'status':'not_found'})
            self.send(200,{'status':engine.state,'loaded':engine.loaded,'versions':engine.versions,'concurrency':1,
                'backend_sha256':sha(Path(__file__)),'protocol_sha256':sha(SOURCE/'configs/m4_protocol.json'),'calibration_sha256':engine.cal_hashes,'progress':engine.progress})
        def do_POST(self):
            if self.path!='/analyze' or self.headers.get('X-MedTrust-Local')!='1':return self.send(403,{'status':'error','code':'unsupported_request'})
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<15*1024*1024:raise ValueError('Request size outside limits')
                response=engine.analyze(json.loads(self.rfile.read(n)))
                self.send(200,response)
            except BlockingIOError:self.send(409,{'status':'error','code':'busy','message':'Inference busy; retry after current request.'})
            except (ValueError,OSError) as e:self.send(400,{'status':'error','code':'invalid_input','message':'Invalid PNG/JPEG, question, or frozen configuration.'})
            except Exception as e:
                # Detailed paths/answers stay out of web responses.
                print('MODEL_FAILURE',type(e).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(e.__traceback__)],flush=True)
                self.send(503,{'status':'error','code':'model_unavailable','message':'GPU/model inference unavailable. Check private runtime diagnostics.','error_type':type(e).__name__})
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=8765)
    a=p.parse_args();engine=ResidentEngine(a.root);print('BACKEND_LOOPBACK_READY',flush=True)
    serve(engine,a.port).serve_forever()

"""Instrument existing MedGemma/VASE components without duplicating their models."""
import hashlib
from time import perf_counter
from medtrust.schemas import GenerationConfig


class VisualCandidateSampler:
    def __init__(self, adapter, source, image_path, question, sample_id, batch_size=1):
        self.adapter, self.source = adapter, source
        self.image_path, self.question, self.sample_id = image_path, question, sample_id
        self.batch_size = batch_size
        self.calls = []
        self.perturbations = []
        self.prepare_ms = None

    def prepare(self):
        from PIL import Image
        started=perf_counter()
        self.lib=self.source.algorithms()
        with Image.open(self.image_path) as img:
            self.image=self.lib['img_trans_ori'](img.convert('RGB'))
        self.prepare_ms=(perf_counter()-started)*1000

    def generate(self, requests):
        import torch
        results={}
        for group in ('primary','original','perturbed'):
            selected=[r for r in requests if r.group==group]
            size=1 if group=='primary' else self.batch_size
            for offset in range(0,len(selected),size):
                chunk_requests=selected[offset:offset+size]
                images=[]
                for request in chunk_requests:
                    image=self.image
                    if group=='perturbed':
                        t=perf_counter()
                        with torch.random.fork_rng(devices=[]):
                            torch.random.default_generator.manual_seed(request.perturbation_seed)
                            image=self.lib['img_trans_noi'](self.image)
                        self.perturbations.append({'candidate_id':request.candidate_id,
                            'seed':request.perturbation_seed,'elapsed_ms':(perf_counter()-t)*1000})
                    images.append(image)
                single=len(chunk_requests)==1
                key=self.sample_id+':'+(chunk_requests[0].candidate_id if single else ','.join(r.candidate_id for r in chunk_requests))
                config=GenerationConfig(seed=chunk_requests[0].seed if single else 42,
                    num_candidates=len(images),max_new_tokens=200,do_sample=True,
                    temperature=.1 if group=='primary' else 1.0,top_p=.9)
                try:
                    generation=self.adapter.generate_candidates(images,self.question,config,upstream=self.source,
                        sampling_key=key,batch_size=len(images),score_mode='stream')
                except Exception as error:
                    self.calls.append({'candidate_ids':[r.candidate_id for r in chunk_requests],
                        'status':'error','partial_result':getattr(error,'partial_result',None)})
                    raise
                self.calls.append({'candidate_ids':[r.candidate_id for r in chunk_requests],
                    'status':'passed','generation':generation})
                generated=generation['chunks'][0]
                for i,request in enumerate(chunk_requests):
                    results[request.candidate_id]={'text':generated['texts'][i],
                        'logprobs':generated['token_logprobs'][i],
                        'actual_seed':generated['seed'],
                        'image_sha256':hashlib.sha256(images[i].tobytes()).hexdigest()}
        return results

    def telemetry(self):
        successful=[c['generation'] for c in self.calls if c['status']=='passed']
        return {'prepare_ms':self.prepare_ms,'generation_calls':self.calls,
            'generate_attempts':len(self.calls),'completed_generate_calls':len(successful),
            'generated_candidates':sum(g['num_generated'] for g in successful),
            'generation_ms':sum(g['elapsed_ms'] for g in successful),
            'perturbation_ms':sum(r['elapsed_ms'] for r in self.perturbations),
            'perturbation_calls':self.perturbations,
            'peak_allocated_mib':max((g['peak_allocated_mib'] for g in successful),default=None),
            'peak_reserved_mib':max((g['peak_reserved_mib'] for g in successful),default=None)}

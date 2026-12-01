"""Memory-bounded observation of HF policy-processed generation scores.

Raw model logits are not these scores. The hook is appended after the installed
Transformers processors/warpers and returns the scores unchanged. Probability
extraction deliberately uses log(softmax(scores)), exactly as pinned VASE does.
"""
from contextlib import contextmanager


def processed_token_logprobs(scores):
    import torch
    return torch.log(torch.nn.functional.softmax(scores,dim=-1))


class SelectedScoreCollector:
    def __init__(self):
        self.previous=None
        self.values=[]

    def _take(self, ids):
        import torch
        self.values.append(torch.gather(self.previous,1,ids[:,None]).squeeze(1).detach().cpu())
        self.previous=None

    def __call__(self, input_ids, scores):
        if self.previous is not None: self._take(input_ids[:,-1])
        self.previous=processed_token_logprobs(scores)
        return scores

    def finish(self, sequences):
        import torch
        if self.previous is None: raise ValueError('No generation scores were observed')
        self._take(sequences[:,-1])
        return torch.stack(self.values,dim=1)


@contextmanager
def observe_processed_scores(model, collector):
    """Version-specific HF hook, restored even if generation fails.

    A regular user LogitsProcessor precedes sampling warpers in the pinned HF
    implementation; appending to the returned complete list avoids collecting
    pre-temperature/top-k/top-p scores by mistake.
    """
    import transformers
    if transformers.__version__!='4.53.3':
        raise ValueError('The score observer must be revalidated for this Transformers version')
    had_local='_get_logits_processor' in model.__dict__
    previous_local=model.__dict__.get('_get_logits_processor')
    original=model._get_logits_processor
    def final_processors(*args,**kwargs):
        processors=original(*args,**kwargs)
        processors.append(collector)
        return processors
    model._get_logits_processor=final_processors
    try: yield
    finally:
        if had_local: model._get_logits_processor=previous_local
        else: del model._get_logits_processor


def generate_chunk(adapter, images, question, config, *, seed, mode, library):
    """One real generate invocation; no references and no automatic retry/fallback."""
    import torch
    from time import perf_counter
    if mode not in ('stream','full'): raise ValueError('Unknown score collection mode')
    if not images or not question.strip(): raise ValueError('Images and a question are required')
    prompt='Answer this question as concisely as possible based on the provide images: '+question.strip()
    encoded=[]
    with torch.cuda.device(adapter.device):
        torch.cuda.synchronize(adapter.device)
        torch.cuda.reset_peak_memory_stats(adapter.device)
        started=perf_counter()
        for image in images:
            if not isinstance(image,adapter._Image.Image): raise ValueError('Expected a decoded PIL image')
            messages=library['get_messages'](prompt,image.convert('RGB'))
            encoded.append(adapter._processor.apply_chat_template(messages,add_generation_prompt=True,
                tokenize=True,return_dict=True,return_tensors='pt').to(adapter.device,dtype=torch.bfloat16))
        lengths={x['input_ids'].shape[-1] for x in encoded}
        if len(lengths)!=1: raise ValueError('Official VASE concatenation requires identical prompt lengths')
        inputs={key:torch.cat([x[key] for x in encoded],dim=0) for key in encoded[0]}
        input_len=next(iter(lengths))
        kwargs=dict(max_new_tokens=config.max_new_tokens,do_sample=config.do_sample,
                    temperature=config.temperature,top_p=config.top_p,num_beams=1,use_cache=True,
                    pad_token_id=adapter._processor.tokenizer.eos_token_id,return_dict_in_generate=True,
                    output_scores=mode=='full',output_logits=False,output_attentions=False,output_hidden_states=False)
        effective=adapter._model.generation_config.to_dict()
        effective.update(kwargs)
        torch.cuda.synchronize(adapter.device)
        preprocessed=perf_counter()
        # fork_rng scopes state and the caller provides an explicit per-chunk seed.
        with torch.random.fork_rng(devices=[adapter.device.index]):
            torch.random.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            with torch.inference_mode():
                if mode=='stream':
                    collector=SelectedScoreCollector()
                    with observe_processed_scores(adapter._model,collector):
                        outputs=adapter._model.generate(**inputs,**kwargs)
                    selected=collector.finish(outputs.sequences)
                else:
                    outputs=adapter._model.generate(**inputs,**kwargs)
                    selected=None
                    stacked=torch.stack(outputs.scores,dim=1)
                    reference_logprobs=library['get_sequence_log_logits'](
                        outputs.sequences[:,input_len:],stacked,
                        torch.tensor(adapter._processor.tokenizer.all_special_ids,device=adapter.device))
                    del stacked
        torch.cuda.synchronize(adapter.device)
        generated_at=perf_counter()
        tokens=outputs.sequences[:,input_len:].detach().cpu()
        if selected is not None and selected.shape!=tokens.shape: raise ValueError('Collected scores/token alignment mismatch')
        special_ids=list(adapter._processor.tokenizer.all_special_ids)
        mask=~torch.isin(tokens,torch.tensor(special_ids))
        logprobs=reference_logprobs if mode=='full' else [row[m] for row,m in zip(selected,mask)]
        texts=adapter._processor.tokenizer.batch_decode(tokens,skip_special_tokens=True)
        result={'texts':texts,'token_ids':tokens.tolist(),'token_logprobs':[x.tolist() for x in logprobs],
                'special_token_ids':special_ids,
                'selected_all_token_logprobs':None if selected is None else [[v if __import__('math').isfinite(v) else None for v in row] for row in selected.tolist()],
                'seed':seed,'num_model_calls':1,'num_generated':len(images),'score_collection':mode,
                'score_semantics':'log(softmax(HF policy-processed scores)); not raw logits',
                'preprocessing_ms':(preprocessed-started)*1000,'generate_and_score_ms':(generated_at-preprocessed)*1000,
                'elapsed_ms':(perf_counter()-started)*1000,'input_tokens':input_len,
                'peak_allocated_mib':torch.cuda.max_memory_allocated(adapter.device)/2**20,
                'peak_reserved_mib':torch.cuda.max_memory_reserved(adapter.device)/2**20,
                'effective_generation_config':effective,'simulated':False}
        if any(not text.strip() for text in texts) or any(not x.numel() or not bool(torch.isfinite(x).all()) for x in logprobs):
            raise ValueError('Empty candidate or invalid selected token log probabilities')
        del outputs,inputs,encoded,selected
        return result

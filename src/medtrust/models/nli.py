"""Local FP32 DeBERTa, delegating label computation to pinned VASE code."""
import hashlib
from pathlib import Path
from time import perf_counter
from medtrust.models.artifacts import verify_local_snapshot

REPO_ID='microsoft/deberta-v2-xlarge-mnli'
REVISION='2b65bccdedcead4bc685988bcc30153d4922a789'


class DebertaNLI:
    def __init__(self, directory: Path, *, upstream, device: str='cuda:1'):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        verify_local_snapshot(directory,REPO_ID,REVISION)
        self.torch=torch
        self.device=torch.device(device)
        if self.device.type!='cuda': raise ValueError('The M2 baseline requires an explicitly selected NLI GPU')
        self.calls=[]
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        started=perf_counter()
        self._model=AutoModelForSequenceClassification.from_pretrained(str(directory),local_files_only=True,
                            trust_remote_code=False,torch_dtype=torch.float32).to(self.device).eval()
        tokenizer=AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False)
        if {int(k):str(v).upper() for k,v in self._model.config.id2label.items()}!={0:'CONTRADICTION',1:'NEUTRAL',2:'ENTAILMENT'}:
            raise ValueError('Unexpected MNLI label mapping')
        original_class=upstream.algorithms()['EntailmentDeberta']
        self._original=original_class.__new__(original_class)
        self._original.device=self.device
        self._original.tokenizer=tokenizer
        self._original.model=self._model
        torch.cuda.synchronize(self.device)
        self.runtime={'model_id':REPO_ID,'revision':REVISION,'dtype':'float32',
                      'device':str(self.device),'tokenizer_class':type(tokenizer).__name__,
                      'load_ms':(perf_counter()-started)*1000,
                      'load_peak_allocated_mib':torch.cuda.max_memory_allocated(self.device)/2**20,
                      'load_peak_reserved_mib':torch.cuda.max_memory_reserved(self.device)/2**20}

    def check_implication(self, text1, text2, *args, **kwargs):
        torch=self.torch
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        started=perf_counter()
        # The exact upstream method performs tokenization, forward, softmax/argmax.
        with torch.inference_mode(): result=self._original.check_implication(text1,text2,*args,**kwargs)
        torch.cuda.synchronize(self.device)
        self.calls.append({'text1_sha256':hashlib.sha256(text1.encode()).hexdigest(),
                           'text2_sha256':hashlib.sha256(text2.encode()).hexdigest(),
                           'label':result,'elapsed_ms':(perf_counter()-started)*1000,
                           'peak_allocated_mib':torch.cuda.max_memory_allocated(self.device)/2**20,
                           'peak_reserved_mib':torch.cuda.max_memory_reserved(self.device)/2**20})
        return result

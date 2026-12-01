"""Stable global candidate identity independent of stage arrival order."""
from dataclasses import dataclass
from medtrust.randomness import derive_seed

STAGES=((2,0),(5,5),(10,10))


@dataclass(frozen=True)
class CandidateRequest:
    candidate_id: str
    group: str
    index: int
    seed: int
    perturbation_seed: int | None


class CandidateLedger:
    def __init__(self, sample_id: str, seed: int=42):
        if not sample_id: raise ValueError('Sample identity required')
        self.sample_id,self.seed=sample_id,seed
        self.requests={}
        self.results={}

    def advance(self, original: int, perturbed: int):
        if (original,perturbed) not in STAGES: raise ValueError('Unknown stage budget')
        new=[]
        for group,prefix,count in [('primary','p',1),('original','o',original),('perturbed','v',perturbed)]:
            for index in range(count):
                cid=f'{prefix}{index}'
                if cid in self.requests: continue
                key=f'{self.sample_id}:{group}:{index}'
                request=CandidateRequest(cid,group,index,derive_seed(self.seed,key),
                    derive_seed(self.seed,key+':image') if group=='perturbed' else None)
                self.requests[cid]=request
                new.append(request)
        return new

    def complete(self, candidate_id: str, record: dict):
        if candidate_id not in self.requests or candidate_id in self.results: raise ValueError('Unknown or already completed candidate')
        self.results[candidate_id]=record

    def view(self, original: int, perturbed: int):
        ids=['p0']+[f'o{i}' for i in range(original)]+[f'v{i}' for i in range(perturbed)]
        if any(cid not in self.results for cid in ids): raise ValueError('Requested stage is incomplete')
        return [(self.requests[cid],self.results[cid]) for cid in ids]

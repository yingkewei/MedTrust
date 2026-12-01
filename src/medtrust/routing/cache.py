"""Cache directed NLI predictions, never semantic cluster IDs."""
import hashlib


class MissingRelation(KeyError):
    pass


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class DirectedNLICache:
    def __init__(self, fingerprint: str, oracle=None):
        if not fingerprint: raise ValueError('Model/tokenizer/precision fingerprint required')
        self.fingerprint=fingerprint
        self.oracle=oracle
        self.values={}
        self.requests=self.hits=self.misses=self.forward_calls=0

    def add_hashes(self, first: str, second: str, label: int):
        if type(label) is not int or label not in (0,1,2): raise ValueError('Invalid NLI label')
        key=(self.fingerprint,first,second)
        if key in self.values and self.values[key]!=label: raise ValueError('Conflicting predictions for identical directed input')
        self.values[key]=label

    def check_implication(self, first, second, *args, **kwargs):
        self.requests+=1
        h1,h2=text_hash(first),text_hash(second)
        key=(self.fingerprint,h1,h2)
        if key in self.values:
            self.hits+=1
            return self.values[key]
        self.misses+=1
        if self.oracle is None: raise MissingRelation(key)
        label=self.oracle.check_implication(first,second,*args,**kwargs)
        self.forward_calls+=1
        self.add_hashes(h1,h2,label)
        return label

    def counts(self):
        return dict(requests=self.requests,hits=self.hits,misses=self.misses,forward_calls=self.forward_calls,entries=len(self.values))

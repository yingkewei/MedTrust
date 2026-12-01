"""Named, replayable sampling seeds. No model or global RNG state is imported."""
import hashlib


def derive_seed(base: int, key: str) -> int:
    if type(base) is not int or base<0 or not isinstance(key,str) or not key:
        raise ValueError('A nonnegative integer base seed and nonempty key are required')
    return int.from_bytes(hashlib.sha256(f'{base}:{key}'.encode()).digest()[:8],'big')%(2**63-1)


class SeedStream:
    def __init__(self, base: int):
        derive_seed(base,'validate')
        self.base=base
        self._index=0

    def next(self, namespace: str) -> int:
        seed=derive_seed(self.base,f'{namespace}:{self._index}')
        self._index+=1
        return seed

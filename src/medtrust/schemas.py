"""Small, dependency-free contracts shared by future inference adapters."""

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')


@dataclass(frozen=True)
class GenerationConfig:
    # These are direct-generation defaults, not a faithful VASE sampling recipe.
    seed: int = 42
    num_candidates: int = 1
    max_new_tokens: int = 128
    do_sample: bool = True
    temperature: float = 0.1
    top_p: float = 0.9

    def __post_init__(self) -> None:
        _integer(self.seed, 'seed')
        _integer(self.num_candidates, 'num_candidates', 1)
        _integer(self.max_new_tokens, 'max_new_tokens', 1)
        _finite(self.temperature, 'temperature')
        _finite(self.top_p, 'top_p')
        if type(self.do_sample) is not bool:
            raise ValueError('do_sample must be boolean')
        if self.temperature < 0 or (self.do_sample and self.temperature == 0):
            raise ValueError('Sampling requires positive temperature')
        if not 0 < self.top_p <= 1:
            raise ValueError('top_p must be in (0, 1]')


@dataclass(frozen=True)
class Candidate:
    text: str
    seed: int
    generation_ms: float
    simulated: bool  # Mandatory; there is no implicit real/mock default.
    normalized_text: str | None = None
    token_logprobs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError('A candidate must contain nonempty text')
        _integer(self.seed, 'seed')
        _finite(self.generation_ms, 'generation_ms')
        if self.generation_ms < 0 or type(self.simulated) is not bool:
            raise ValueError('Invalid timing or simulation marker')
        if self.token_logprobs is not None:
            for score in self.token_logprobs:
                _finite(score, 'token_logprob')
                if score > 0:
                    raise ValueError('A token log probability cannot be positive')


@dataclass(frozen=True)
class GenerationBatch:
    candidates: tuple[Candidate, ...]
    num_model_calls: int  # generate() invocations, not token-level forward passes.
    elapsed_ms: float
    model_id: str
    model_revision: str
    simulated: bool
    peak_gpu_memory_mb: float | None = None

    def __post_init__(self) -> None:
        if not self.candidates or not self.model_id.strip() or not self.model_revision.strip():
            raise ValueError('A successful batch requires candidates and model provenance')
        _integer(self.num_model_calls, 'num_model_calls', 1)
        _finite(self.elapsed_ms, 'elapsed_ms')
        if self.elapsed_ms < 0 or type(self.simulated) is not bool:
            raise ValueError('Invalid elapsed time or simulation marker')
        if any(candidate.simulated != self.simulated for candidate in self.candidates):
            raise ValueError('Real and simulated candidates cannot be mixed')
        if self.peak_gpu_memory_mb is not None:
            _finite(self.peak_gpu_memory_mb, 'peak_gpu_memory_mb')
            if self.peak_gpu_memory_mb < 0:
                raise ValueError('Peak memory cannot be negative')

    @property
    def num_generated(self) -> int:
        return len(self.candidates)

    def to_dict(self) -> dict[str, Any]:
        """Include derived counts in exported logs, not just dataclass fields."""
        return {**asdict(self), 'num_generated': self.num_generated}


@dataclass(frozen=True)
class RiskSignal:
    name: str
    raw_score: float | None
    direction: Literal['higher_is_risk', 'lower_is_risk']
    status: Literal['ok', 'unavailable', 'error']
    method_version: str

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.method_version.strip():
            raise ValueError('A risk signal requires a name and method version')
        if self.direction not in ('higher_is_risk', 'lower_is_risk'):
            raise ValueError('Unknown risk direction')
        if self.status not in ('ok', 'unavailable', 'error'):
            raise ValueError('Unknown risk status')
        if self.status == 'ok':
            _finite(self.raw_score, 'raw_score')
        elif self.raw_score is not None:
            raise ValueError('An unavailable/error score must be null')

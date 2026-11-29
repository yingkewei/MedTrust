"""Inference-only boundary: no reference answers or evaluation labels are accepted."""

from typing import Protocol

from medtrust.schemas import GenerationBatch, GenerationConfig


class ModelUnavailableError(RuntimeError):
    """Required dependencies, weights or device are unavailable; never switch to mock."""


class GenerationError(RuntimeError):
    """Real inference failed; callers must report an explicit error."""


class VisionQAModel(Protocol):
    """Future implementations consume an in-memory image, normally a PIL image.

    Adapters must return actual model revisions, counts and timings, and raise
    explicit errors. They must not return simulated data after a real failure.
    """

    def generate(self, image: object, question: str, config: GenerationConfig) -> GenerationBatch:
        ...

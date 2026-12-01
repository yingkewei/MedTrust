"""Fault-injected API accounting only, never a medical inference test."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from medtrust.models.medgemma import MedGemmaModel
from medtrust.models.base import GenerationError
from medtrust.schemas import GenerationConfig


class SamplingFailureTests(unittest.TestCase):
    def test_failed_chunk_keeps_completed_calls_and_attempted_budget(self):
        adapter=MedGemmaModel.__new__(MedGemmaModel)
        adapter.profile='vase'
        first={'num_generated':1}
        source=SimpleNamespace(algorithms=lambda:{})
        with patch('medtrust.models.sampling.generate_chunk',side_effect=[first,RuntimeError('synthetic failure fixture')]):
            with self.assertRaises(GenerationError) as captured:
                adapter.generate_candidates([object()]*3,'unit fixture',GenerationConfig(num_candidates=3),
                    upstream=source,sampling_key='fixture',batch_size=1)
        partial=captured.exception.partial_result
        self.assertEqual(partial['num_generated'],1)
        self.assertEqual(partial['num_model_calls'],2)
        self.assertEqual(partial['completed_model_calls'],1)

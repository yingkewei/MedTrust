"""CPU-only validation tests. No simulated model is used as a model smoke test."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from medtrust.models.base import ModelUnavailableError
from medtrust.models.medgemma import MedGemmaModel, build_messages, validate_revision, verify_snapshot


class MedGemmaValidationTests(unittest.TestCase):
    def test_revision_must_be_a_full_immutable_sha(self):
        for value in ('main', '290cda5', '', '../model'):
            with self.assertRaises(ValueError):
                validate_revision(value)
        self.assertEqual(validate_revision('a'*40), 'a'*40)

    def test_prompt_contains_image_and_question_but_no_reference_label(self):
        image = object()
        messages = build_messages(image, 'What modality is shown?')
        self.assertEqual(messages[-1]['content'][1]['image'], image)
        self.assertIn('What modality is shown?', messages[-1]['content'][0]['text'])
        for question in ('', '   ', None):
            with self.assertRaises(ValueError):
                build_messages(image, question)

    def test_missing_snapshot_cannot_trigger_automatic_download(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ModelUnavailableError):
                MedGemmaModel(Path(root), revision='a'*40)

    def test_snapshot_detects_wrong_model_revision_and_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            shard = path/'unit-fixture.safetensors'
            shard.write_bytes(b'unit-test data, not a model')
            manifest = {'model_id': 'google/medgemma-4b-it', 'revision': 'a'*40,
                        'files': [{'name': shard.name, 'size': shard.stat().st_size,
                                   'sha256': hashlib.sha256(shard.read_bytes()).hexdigest()}]}
            (path/'deployment_manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(verify_snapshot(path,'a'*40)['revision'], 'a'*40)
            with self.assertRaises(ModelUnavailableError):
                verify_snapshot(path,'b'*40)
            shard.write_bytes(b'corrupted')
            with self.assertRaises(ModelUnavailableError):
                verify_snapshot(path,'a'*40)

    def test_dependency_failure_raises_without_mock_fallback(self):
        with patch('medtrust.models.medgemma.verify_snapshot', return_value={}), \
             patch('medtrust.models.medgemma._load_runtime', side_effect=ImportError('synthetic dependency failure')):
            with self.assertRaises(ModelUnavailableError):
                MedGemmaModel(Path('.'), revision='a'*40)


if __name__ == '__main__':
    unittest.main()

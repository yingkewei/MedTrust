import subprocess
import unittest
from unittest.mock import patch

from medtrust.environment import gpu_blockers, probe_torch


class EnvironmentTests(unittest.TestCase):
    def test_missing_torch_is_not_ready(self):
        self.assertIn('torch_unavailable', gpu_blockers({'torch': {'status': 'missing'}}))

    def test_import_error_is_not_cpu_success(self):
        self.assertIn('torch_unavailable', gpu_blockers({'torch': {'status': 'error', 'error_type': 'OSError'}}))

    def test_skipped_probe_is_not_ready(self):
        self.assertIn('torch_unavailable', gpu_blockers({'torch': {'status': 'skipped'}}))

    def test_no_cuda_is_blocked(self):
        self.assertIn('cuda_unavailable', gpu_blockers({'torch': {'status': 'ok', 'cuda_available': False}}))

    def test_gpu_check_is_not_a_model_smoke_test(self):
        self.assertEqual(gpu_blockers({'torch': {'status': 'ok', 'cuda_available': True, 'devices': [{'name': 'fixture'}]}}), [])

    @patch('medtrust.environment.subprocess.run', side_effect=subprocess.TimeoutExpired('probe', 1))
    def test_torch_probe_timeout(self, run):
        self.assertEqual(probe_torch(timeout=1)['status'], 'timeout')
        self.assertEqual(run.call_args.kwargs['timeout'], 1)

    @patch('medtrust.environment.subprocess.run', return_value=subprocess.CompletedProcess([], 1, '', 'import failed'))
    def test_crashed_probe_is_explicit(self, run):
        self.assertEqual(probe_torch()['status'], 'error')

    @patch('medtrust.environment.subprocess.run', return_value=subprocess.CompletedProcess([], 0, 'not json', ''))
    def test_invalid_probe_output(self, run):
        self.assertEqual(probe_torch()['status'], 'error')


if __name__ == '__main__':
    unittest.main()

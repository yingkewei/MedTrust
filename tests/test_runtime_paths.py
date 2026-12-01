import os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from medtrust.runtime_paths import configure_runtime


class RuntimePathTests(unittest.TestCase):
    def test_inherited_endpoint_and_home_caches_cannot_redirect_offline_runs(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'HF_ENDPOINT':'https://invalid.unit-fixture','HF_MODULES_CACHE':'/unapproved-unit-fixture'}):
            configure_runtime(Path(tmp))
            self.assertEqual(os.environ['HF_ENDPOINT'],'https://huggingface.co')
            self.assertEqual(os.environ['HF_HUB_OFFLINE'],'1')
            for key in ('HF_HOME','HF_MODULES_CACHE','MPLCONFIGDIR','TMPDIR','XDG_CACHE_HOME'):
                self.assertTrue(Path(os.environ[key]).is_relative_to(Path(tmp).resolve()))

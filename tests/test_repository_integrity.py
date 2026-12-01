import subprocess,unittest
from pathlib import Path


class RepositoryIntegrityTests(unittest.TestCase):
    def test_frozen_review_metadata_bytes_survive_checkout(self):
        import hashlib
        path=Path(__file__).resolve().parents[1]/'configs/m3_image_review.json'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
            '56ca534274f43872a326515f924d0cb7d50f2450f46ad183047a1326f00c2519')

    def test_root_data_is_ignored_but_python_package_is_not(self):
        root=Path(__file__).resolve().parents[1]
        if not (root/'.git').exists(): self.skipTest('Source export has no Git metadata; clean-clone check is separate')
        result=subprocess.run(['git','check-ignore','--no-index','src/medtrust/data/development.py'],cwd=root,capture_output=True)
        self.assertEqual(result.returncode,1)
        result=subprocess.run(['git','check-ignore','--no-index','data/private-unit-fixture'],cwd=root,capture_output=True)
        self.assertEqual(result.returncode,0)

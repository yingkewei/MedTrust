import hashlib,json,tempfile,unittest
from pathlib import Path
from medtrust.data.development import load_development_manifest


class DevelopmentInputTests(unittest.TestCase):
    def test_reference_answers_are_rejected_from_online_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'manifest.json'
            path.write_text(json.dumps({'split':'train_image_disjoint_development','samples':[{'answer':'unit fixture'}]}))
            with self.assertRaises(ValueError): load_development_manifest(path)

    def test_corrupt_image_and_duplicate_groups_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'fixture').write_bytes(b'not a medical image, contract fixture')
            item={'sample_id':'fixture','image_path':'fixture','image_rgb_sha256':'a','image_bytes_sha256':'wrong',
                  'question':'unit fixture','train_row':0}
            path=root/'manifest.json'
            path.write_text(json.dumps({'split':'train_image_disjoint_development','samples':[item]}))
            with self.assertRaises(ValueError): load_development_manifest(path)
            item['image_bytes_sha256']=hashlib.sha256((root/'fixture').read_bytes()).hexdigest()
            path.write_text(json.dumps({'split':'train_image_disjoint_development','samples':[item]*10}))
            with self.assertRaises(ValueError): load_development_manifest(path)

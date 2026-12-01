"""CPU validation only; these fixtures are not model/medical experiment results."""
from pathlib import Path
import tempfile
import unittest

from medtrust.randomness import SeedStream, derive_seed
from medtrust.upstream.vase import VaseSource
from medtrust.scoring.fixed import validate_budget


class M2Contracts(unittest.TestCase):
    def test_named_seeds_replay_but_do_not_reset_each_call(self):
        a,b=SeedStream(42),SeedStream(42)
        first=[a.next('original') for _ in range(10)]
        self.assertEqual(first,[b.next('original') for _ in range(10)])
        self.assertEqual(len(set(first)),10)
        self.assertNotEqual(derive_seed(42,'original:0'),derive_seed(42,'perturbed:0'))

    def test_seed_input_validation(self):
        for value in (-1,True,1.5):
            with self.assertRaises(ValueError): SeedStream(value)

    def test_missing_upstream_is_an_error_not_a_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): VaseSource(Path(tmp))

    def test_modified_source_is_rejected(self):
        root=Path(__file__).resolve().parents[1]/'external/VASE'
        if not root.is_dir(): self.skipTest('Pinned upstream clone is not present')
        source=VaseSource(root)
        self.assertEqual(source.commit,'1e821a5d45d2d37d673e2055b3a6ed71d07815b8')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'main_hall_det.py'
            p.write_text('raise RuntimeError("synthetic changed source")')
            with self.assertRaises(ValueError): VaseSource(Path(tmp))

    def test_complete_official_budget_is_required(self):
        validate_budget(1,10,10)
        for budget in ((1,10,0),(1,5,5),(0,10,10),(1,True,10)):
            with self.assertRaises(ValueError): validate_budget(*budget)


if __name__=='__main__': unittest.main()

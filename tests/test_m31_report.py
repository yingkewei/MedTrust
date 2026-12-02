"""Synthetic test of tie handling, not evidence of medical model quality."""
import itertools
from pathlib import Path
import statistics
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.m3_1.report_study import tied_curve
from research.m3_1.verify_online import compare_all_selected


class TieReportTests(unittest.TestCase):
    def test_processed_special_token_nulls_match_without_fabricating_probabilities(self):
        good=dict(token_ids=[4,2],special_token_ids=[2],selected_all_token_logprobs=[-.2,None])
        self.assertEqual(compare_all_selected(good,good),(0.,1))
        with self.assertRaises(AssertionError):
            compare_all_selected(good,dict(good,selected_all_token_logprobs=[-.2,0.]))
        bad=dict(good,token_ids=[4,5])
        with self.assertRaises(AssertionError):compare_all_selected(bad,bad)

    def test_expected_curve_matches_all_tie_permutations(self):
        rows = [dict(risk=0., error=0)] + [dict(risk=1., error=e) for e in (0, 1, 1)]
        actual = tied_curve(rows)
        curves = []
        for order in itertools.permutations((0, 1, 1)):
            errors = [0, *order]
            curves.append([sum(errors[:k])/k for k in range(1, 5)])
        expected = [statistics.mean(c[k] for c in curves) for k in range(4)]
        self.assertEqual([r['risk'] for r in actual['expected_tie_rcc']], expected)
        self.assertEqual(actual['expected_tie_aurc'], statistics.mean(expected))
        half = actual['complete_group_boundaries']['0.5']
        self.assertEqual(half['lower']['coverage'], .25)
        self.assertEqual(half['upper']['coverage'], 1.)
        self.assertAlmostEqual(half['expected_random_tie_error_rate'], 1/3)


if __name__ == '__main__':
    unittest.main()

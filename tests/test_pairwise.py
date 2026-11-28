"""Algebraic consistency checks for counterfactual pair construction."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pairwise import diff_feats, flip_diff, make_pairs


class PairReversalTest(unittest.TestCase):
    def test_reversal_equals_independent_recomputation(self):
        cases = [
            ("Jakarta Buka Sekolah", "Bandung Buka Sekolah", "Jakarta Buka Sekolah Hari Ini"),
            ("Warga Tidak Pulang", "Warga Pulang", "Warga Tidak Pulang Hari Ini"),
            ("Judul Sama", "Judul Sama", "Judul Sama"),
            ("", "Judul Baru", "Isi Berita"),
        ]
        for a, b, content in cases:
            with self.subTest(a=a, b=b):
                forward = diff_feats(a, b, content, {}, 1.0, {"jakarta", "bandung"})
                reverse = diff_feats(b, a, content, {}, 1.0, {"jakarta", "bandung"})
                flipped = flip_diff(forward)
                self.assertEqual(set(flipped), set(reverse))
                np.testing.assert_allclose([flipped[k] for k in reverse], list(reverse.values()))
                self.assertEqual(flip_diff(flipped), forward)

    def test_feature_matrix_agrees_with_reversed_text(self):
        a, b, content = "Jakarta Buka", "Bandung Buka", "Jakarta Buka Sekolah"
        fa, fb = pd.DataFrame({"coverage": [1.0]}), pd.DataFrame({"coverage": [0.5]})
        forward = diff_feats(a, b, content, {}, 1.0, set())
        reverse = diff_feats(b, a, content, {}, 1.0, set())
        actual = make_pairs(fb, fa, [flip_diff(forward)])
        expected = make_pairs(fb, fa, [reverse])
        pd.testing.assert_frame_equal(actual[expected.columns], expected)


if __name__ == "__main__":
    unittest.main()

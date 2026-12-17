import unittest

from evaluation import boundaries, evaluate, exact_match, normalize_text, word_spans


class TestEvaluation(unittest.TestCase):

    def test_spans_and_boundaries(self):
        seg = "sinh_viên học công_nghệ"
        self.assertEqual(word_spans(seg), {(0, 2), (2, 3), (3, 5)})
        self.assertEqual(boundaries(seg), {2, 3})

    def test_word_level_is_stricter_than_boundary_level(self):
        gold = ["a_b c d_e"]
        pred = ["a b c d_e"]
        # Mức ranh giới: gold {2,3}, pred {1,2,3} -> P=2/3, R=1
        p, r, _ = evaluate(gold, pred, "boundary")
        self.assertAlmostEqual(p, 2 / 3)
        self.assertAlmostEqual(r, 1)
        # Mức từ: gold 3 từ, pred 4 từ, chỉ "c" và "d_e" khớp -> P=2/4, R=2/3
        p, r, _ = evaluate(gold, pred, "word")
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 2 / 3)

    def test_exact_match_ignores_case_and_spaces(self):
        self.assertEqual(normalize_text("  Học   sinh "), "học sinh")
        self.assertEqual(exact_match(["học_sinh"], ["Học_sinh "]), 1)


if __name__ == "__main__":
    unittest.main()

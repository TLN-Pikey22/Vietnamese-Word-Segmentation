import unittest

from error_analysis import (classify_sentence, is_number_or_punctuation,
                            is_reduplicative)


class TestErrorAnalysis(unittest.TestCase):

    def test_number_and_punctuation_regex(self):
        for token in ["70", "1.000", "3,5", ".", '"', "..."]:
            self.assertTrue(is_number_or_punctuation(token), token)
        # Lỗi cũ: biểu thức bị viết thừa dấu \ nên mọi từ thường đều bị coi là dấu câu
        for token in ["học", "sinh", "thọ", "văn"]:
            self.assertFalse(is_number_or_punctuation(token), token)

    def test_reduplicative(self):
        for word in ["trằn_trọc", "nhá_nhem", "quen_quen", "vanh_vách"]:
            self.assertTrue(is_reduplicative(word), word)
        for word in ["học_sinh", "công_nghệ", "thông_tin", "sinh_viên"]:
            self.assertFalse(is_reduplicative(word), word)

    def test_only_wrong_words_are_classified(self):
        vocab = {"tôi", "học", "bài"}
        gold = "tôi học_bài 70"
        pred = "tôi học bài 70"
        tokens, groups = classify_sentence(gold, pred, "PRON VERB NUM", vocab)
        self.assertEqual(tokens, ["học_bài"])
        # "70" tách đúng nên không làm câu thuộc nhóm Số và dấu câu
        self.assertEqual(groups, {"Khác"})

    def test_oov_and_proper_name(self):
        vocab = {"gặp"}
        tokens, groups = classify_sentence("gặp tuấn_anh", "gặp tuấn anh", "VERB PROPN", vocab)
        self.assertEqual(tokens, ["tuấn_anh"])
        self.assertEqual(groups, {"OOV", "Tên riêng"})


if __name__ == "__main__":
    unittest.main()

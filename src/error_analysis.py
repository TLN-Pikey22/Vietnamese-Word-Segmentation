"""Phân nhóm lỗi tách từ.

Một từ chuẩn bị tính là "sai ranh giới" nếu khoảng (start, end) của nó không
có trong kết quả dự đoán. Mỗi từ sai được xếp vào các nhóm đặc điểm sau
(một từ có thể thuộc nhiều nhóm):

- OOV: có ít nhất một tiếng không xuất hiện trong dữ liệu huấn luyện.
- Tên riêng: nhãn từ loại UPOS của từ chuẩn là PROPN (lấy từ CoNLL-U).
- Từ láy: ước lượng bằng quy tắc ngữ âm (is_reduplicative), không áp dụng cho tên riêng;
  quy tắc có thể nhận nhầm một số từ ghép nên con số chỉ mang tính ước lượng.
- Số và dấu câu: từ chứa tiếng là số (70, 1.000) hoặc ký tự dấu câu.

Câu không có từ sai nào thuộc bốn nhóm trên được xếp vào "Khác".
"""
import re
import unicodedata

from evaluation import boundaries, word_spans

GROUPS = ["OOV", "Tên riêng", "Từ láy", "Số và dấu câu"]
OTHER = "Khác"

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
PUNCT = re.compile(r"[^\w\s]+")

ONSETS = sorted(
    ["ngh", "ng", "nh", "ch", "th", "tr", "ph", "kh", "gh", "gi", "qu",
     "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t",
     "v", "x"],
    key=len, reverse=True)
TONE_MARKS = {"\u0300", "\u0301", "\u0309", "\u0303", "\u0323"}


def is_number_or_punctuation(syllable):
    return bool(NUMBER.fullmatch(syllable) or PUNCT.fullmatch(syllable))


def _strip_tone(text):
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(c for c in decomposed if c not in TONE_MARKS)
    return unicodedata.normalize("NFC", kept)


def _split_syllable(syllable):
    for onset in ONSETS:
        if syllable.startswith(onset) and len(syllable) > len(onset):
            return onset, syllable[len(onset):]
    return "", syllable


def is_reduplicative(word):
    """Ước lượng từ láy hai tiếng: lặp nguyên tiếng, trùng phụ âm đầu hoặc
    trùng vần (bỏ dấu thanh). Quy tắc có thể nhận nhầm một số từ ghép."""
    syllables = word.split("_")
    if len(syllables) != 2 or any(is_number_or_punctuation(s) for s in syllables):
        return False
    a, b = syllables
    if a == b or _strip_tone(a) == _strip_tone(b):
        return True
    onset_a, rime_a = _split_syllable(a)
    onset_b, rime_b = _split_syllable(b)
    if onset_a and onset_a == onset_b:
        return True
    return _strip_tone(rime_a) == _strip_tone(rime_b)


def words_with_spans(segmented):
    result, position = [], 0
    for index, word in enumerate(segmented.split()):
        syllables = word.split("_")
        result.append({"index": index, "word": word, "syllables": syllables,
                       "start": position, "end": position + len(syllables)})
        position += len(syllables)
    return result


def wrong_gold_words(gold, predicted):
    pred = word_spans(predicted)
    return [w for w in words_with_spans(gold) if (w["start"], w["end"]) not in pred]


def classify_word(word, upos, syllable_vocab):
    groups = set()
    if any(s not in syllable_vocab for s in word["syllables"]):
        groups.add("OOV")
    if upos == "PROPN":
        groups.add("Tên riêng")
    if upos != "PROPN" and is_reduplicative(word["word"]):
        groups.add("Từ láy")
    if any(is_number_or_punctuation(s) for s in word["syllables"]):
        groups.add("Số và dấu câu")
    return groups


def classify_sentence(gold, predicted, upos, syllable_vocab):
    """Trả về (danh sách từ chuẩn sai ranh giới, tập nhóm đặc điểm của câu)."""
    tags = upos.split()
    wrong = wrong_gold_words(gold.lower(), predicted.lower())
    groups, tokens = set(), []
    for word in wrong:
        tokens.append(word["word"])
        groups |= classify_word(word, tags[word["index"]], syllable_vocab)
    return tokens, (groups or {OTHER})


def boundary_errors(gold, predicted):
    """(số ranh giới bị thiếu, số ranh giới thừa) của một câu."""
    g, p = boundaries(gold.lower()), boundaries(predicted.lower())
    return len(g - p), len(p - g)


def summarize(rows):
    """rows: danh sách dict có khóa 'groups'. Trả về thống kê theo nhóm."""
    total = len(rows)
    out = []
    for group in GROUPS + [OTHER]:
        count = sum(group in r["groups"] for r in rows)
        out.append({"Nhóm": group, "Số câu": count,
                    "Tỷ lệ (%)": round(100 * count / total, 2) if total else 0})
    return out

"""Các độ đo đánh giá tách từ: mức ranh giới, mức từ và Exact Match."""
import re


def normalize_text(text):
    """Chữ thường và gộp khoảng trắng, dùng cho Exact Match."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def word_spans(segmented):
    """Tập khoảng (start, end) theo chỉ số tiếng của từng từ."""
    spans, position = set(), 0
    for word in segmented.split():
        length = len(word.split("_"))
        spans.add((position, position + length))
        position += length
    return spans


def boundaries(segmented):
    """Tập vị trí ranh giới nằm giữa các từ (không tính cuối câu)."""
    result, position = set(), 0
    for word in segmented.split():
        position += len(word.split("_"))
        result.add(position)
    result.discard(position)
    return result


def _prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0)
    return precision, recall, f1


def evaluate(gold, predicted, level="word"):
    """Trả về (precision, recall, f1). level = 'word' hoặc 'boundary'."""
    extract = word_spans if level == "word" else boundaries
    tp = fp = fn = 0
    for g, p in zip(gold, predicted):
        gs, ps = extract(g), extract(p)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
    return _prf(tp, fp, fn)


def exact_match(gold, predicted):
    if not len(gold):
        return 0
    return sum(normalize_text(g) == normalize_text(p)
               for g, p in zip(gold, predicted)) / len(gold)


def count_wrong_sentences(gold, predicted):
    return sum(normalize_text(g) != normalize_text(p)
               for g, p in zip(gold, predicted))

"""Demo: nhập một câu tiếng Việt, xem kết quả tách từ của FMM, BMM, HMM và HMM-Trie.

    python demo.py "Tôi đang học công nghệ thông tin"   # tách một câu
    python demo.py                                      # nhập nhiều câu, bỏ trống để thoát

Các mô hình được huấn luyện từ Train + Dev của UD_Vietnamese-VTB (dưới 1 giây).
Câu được chuyển về chữ thường và dấu câu được tách thành tiếng riêng.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from bmm import bmm  # noqa: E402
from data import build_dictionary, load_vtb, lower  # noqa: E402
from fmm import fmm  # noqa: E402
from hmm import train_hmm, viterbi  # noqa: E402
from hmm_trie import build_trie, viterbi_trie  # noqa: E402

TRIE_WEIGHT = 2


def tokenize(text):
    return " ".join(re.findall(r"\w+|[^\w\s]", text.lower()))


def build_segmenters():
    splits = load_vtb()
    data = lower(pd.concat([splits["train"], splits["dev"]], ignore_index=True))
    dictionary, max_len = build_dictionary(data)
    model = train_hmm(data)
    trie = build_trie(dictionary)
    return {
        "FMM": lambda s: fmm(s, dictionary, max_len),
        "BMM": lambda s: bmm(s, dictionary, max_len),
        "HMM": lambda s: viterbi(s, model),
        "HMM-Trie": lambda s: viterbi_trie(s, model, trie, max_len, TRIE_WEIGHT),
    }


def show(text, segmenters):
    sentence = tokenize(text)
    if not sentence:
        return
    print(f"\nĐầu vào : {sentence}")
    for name, segment in segmenters.items():
        print(f"{name:<9}: {segment(sentence)}")


def main():
    print("Đang huấn luyện mô hình ...")
    segmenters = build_segmenters()
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]), segmenters)
        return
    while True:
        try:
            text = input("\nNhập câu (bỏ trống để thoát): ").strip()
        except EOFError:
            break
        if not text:
            break
        show(text, segmenters)


if __name__ == "__main__":
    main()

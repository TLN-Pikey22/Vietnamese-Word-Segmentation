"""Đọc và chuẩn bị dữ liệu: UD_Vietnamese-VTB (CoNLL-U) và bộ 120 câu tự gán nhãn."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VTB_DIR = ROOT / "dataset" / "UD_Vietnamese-VTB"
PILOT_CSV = ROOT / "dataset" / "dataset.csv"


def read_conllu(path):
    """Mỗi câu thành một dòng: sentence (các tiếng), segmented (từ nối bằng _),
    upos (nhãn từ loại của từng từ, cách nhau bởi dấu cách)."""
    rows, words, tags = [], [], []

    def flush():
        if words:
            syllables = [s for w in words for s in w.split()]
            segmented = ["_".join(w.split()) for w in words]
            rows.append((" ".join(syllables), " ".join(segmented),
                         " ".join(tags)))
            words.clear()
            tags.clear()

    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                flush()
                continue
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:
                continue
            token = cols[1].strip()
            if token:
                words.append(token)
                tags.append(cols[3])
    flush()
    return pd.DataFrame(rows, columns=["sentence", "segmented", "upos"])


def load_vtb(data_dir=VTB_DIR):
    """Train/Dev/Test (chữ gốc, có upos) sau khi loại câu trùng giữa các tập."""
    splits = {name: read_conllu(Path(data_dir) / f"vi_vtb-ud-{name}.conllu")
              for name in ["train", "dev", "test"]}
    seen = set(splits["train"]["sentence"])
    splits["dev"] = splits["dev"][~splits["dev"]["sentence"].isin(seen)]
    seen |= set(splits["dev"]["sentence"])
    splits["test"] = splits["test"][~splits["test"]["sentence"].isin(seen)]
    return {k: v.reset_index(drop=True) for k, v in splits.items()}


def lower(df):
    out = df.copy()
    out["sentence"] = out["sentence"].str.lower()
    out["segmented"] = out["segmented"].str.lower()
    return out


def load_pilot(path=PILOT_CSV):
    df = pd.read_csv(path, encoding="utf-8-sig").dropna()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    df["segmented"] = df["segmented"].astype(str).str.strip()
    return df


def build_dictionary(df):
    words = {w for s in df["segmented"] for w in s.split()}
    max_len = max((len(w.split("_")) for w in words), default=1)
    return words, max_len


def syllable_vocabulary(df):
    return {s for sentence in df["sentence"] for s in sentence.lower().split()}

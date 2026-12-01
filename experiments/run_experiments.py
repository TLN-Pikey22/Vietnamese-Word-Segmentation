
import pandas as pd
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

# Xác định thư mục gốc
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Thêm thư mục src
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))

from fmm import fmm
from bmm import bmm
from hmm import train_hmm, viterbi

# Đường dẫn dữ liệu
DATA_FOLDER = PROJECT_ROOT / "dataset" / "UD_Vietnamese-VTB"

# Đọc dữ liệu
train_df = pd.read_csv(DATA_FOLDER / "train.csv")
dev_df = pd.read_csv(DATA_FOLDER / "dev.csv")
test_df = pd.read_csv(DATA_FOLDER / "test.csv")

# Gộp Train và Dev để thực nghiệm 3 seed
df = pd.concat([train_df, dev_df], ignore_index=True)

# Chuẩn hóa chữ thường
df["sentence"] = df["sentence"].str.lower()
df["segmented"] = df["segmented"].str.lower()

print("Số câu Train + Dev:", len(df))
print("Số câu Test chính thức:", len(test_df))


# Tính ranh giới từ
def get_boundaries(segmented):
    words = segmented.split()
    boundaries = set()
    position = 0

    for word in words:
        position += len(word.split("_"))
        boundaries.add(position)

    boundaries.discard(position)
    return boundaries


# Tính F1
def evaluate(gold, predicted):
    tp = fp = fn = 0

    for true_sentence, pred_sentence in zip(gold, predicted):
        true_boundaries = get_boundaries(true_sentence)
        pred_boundaries = get_boundaries(pred_sentence)

        tp += len(true_boundaries & pred_boundaries)
        fp += len(pred_boundaries - true_boundaries)
        fn += len(true_boundaries - pred_boundaries)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return f1


# Thực nghiệm với 3 seed
seeds = [42, 123, 2026]
results = []

for seed in seeds:
    print("\n========== SEED", seed, "==========")

    train_part, test_part = train_test_split(
        df,
        test_size=0.2,
        random_state=seed
    )

    # Tạo từ điển từ tập huấn luyện
    dictionary = set()

    for sentence in train_part["segmented"]:
        for word in sentence.split():
            dictionary.add(word)

    # Tìm độ dài từ lớn nhất
    L = max(
        (len(word.split("_")) for word in dictionary),
        default=1
    )

    # Huấn luyện HMM
    model = train_hmm(train_part)

    # Dữ liệu chuẩn
    gold = test_part["segmented"].tolist()

    # Dự đoán bằng FMM
    pred_fmm = [
        fmm(sentence, dictionary, L)
        for sentence in test_part["sentence"]
    ]

    # Dự đoán bằng BMM
    pred_bmm = [
        bmm(sentence, dictionary, L)
        for sentence in test_part["sentence"]
    ]

    # Dự đoán bằng HMM
    pred_hmm = [
        viterbi(sentence, model)
        for sentence in test_part["sentence"]
    ]

    # Tính F1
    f1_fmm = evaluate(gold, pred_fmm)
    f1_bmm = evaluate(gold, pred_bmm)
    f1_hmm = evaluate(gold, pred_hmm)

    results.append({
        "Seed": seed,
        "FMM": f1_fmm,
        "BMM": f1_bmm,
        "HMM": f1_hmm
    })

    print("F1 FMM:", round(f1_fmm, 4))
    print("F1 BMM:", round(f1_bmm, 4))
    print("F1 HMM:", round(f1_hmm, 4))


# Tổng hợp kết quả
result_df = pd.DataFrame(results)

print("\n========== BẢNG KẾT QUẢ ==========")
print(result_df.to_string(index=False))

print("\n========== F1 TRUNG BÌNH ==========")
print("FMM:", round(result_df["FMM"].mean(), 4))
print("BMM:", round(result_df["BMM"].mean(), 4))
print("HMM:", round(result_df["HMM"].mean(), 4))

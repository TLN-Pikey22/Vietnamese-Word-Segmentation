"""Chạy lại từng bảng số liệu của báo cáo.

    PYTHONPATH=src python experiments/run_experiments.py --table <tên>

Tên bảng: pilot, timing, vtb-seeds, test, oov, categories, weights, errors, gap, all.
Không có tham số --table thì chạy vtb-seeds (hành vi cũ của script).
Kết quả in ra màn hình và lưu vào thư mục results/.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bmm import bmm  # noqa: E402
from data import (build_dictionary, load_pilot, load_vtb, lower,  # noqa: E402
                  syllable_vocabulary)
from error_analysis import (OTHER, boundary_errors, classify_sentence,  # noqa: E402
                            is_reduplicative, summarize, words_with_spans,
                            wrong_gold_words)
from evaluation import (count_wrong_sentences, evaluate, exact_match,  # noqa: E402
                        word_spans)
from fmm import fmm  # noqa: E402
from hmm import train_hmm, viterbi  # noqa: E402
from hmm_trie import build_trie, viterbi_trie  # noqa: E402

RESULTS = ROOT / "results"
SEEDS = [42, 123, 2026]
NO_UNK = "HMM (giữ mọi tiếng)"


def save(df, name, floatfmt=4):
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== {name} ===")
    print(df.round(floatfmt).to_string(index=False))


def with_mean(df):
    """Thêm dòng Trung bình vào cuối bảng (cột Seed được đổi sang kiểu chuỗi)."""
    mean = df.drop(columns="Seed").mean().to_dict()
    mean["Seed"] = "Trung bình"
    out = df.astype({"Seed": object})
    out.loc[len(out)] = mean
    return out


def segment_all(sentences, dictionary, L, hmm_model):
    return {
        "FMM": [fmm(s, dictionary, L) for s in sentences],
        "BMM": [bmm(s, dictionary, L) for s in sentences],
        "HMM": [viterbi(s, hmm_model) for s in sentences],
    }


# ---------------------------------------------------------------- pilot
def table_pilot():
    data = load_pilot()
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    dictionary, L = build_dictionary(train)
    gold = test["segmented"].tolist()
    sentences = test["sentence"].tolist()
    print(f"Bộ 120 câu: Train {len(train)}, Test {len(test)}, "
          f"từ điển {len(dictionary)} từ, L = {L}")

    rows = []

    def add(name, predictions, gold_):
        p, r, f = evaluate(gold_, predictions, "word")
        rows.append({"Mô hình": name, "Precision": p, "Recall": r, "F1": f})

    add("FMM", [fmm(s, dictionary, L) for s in sentences], gold)
    add("BMM", [bmm(s, dictionary, L) for s in sentences], gold)
    add("HMM (giữ mọi tiếng)",
        [viterbi(s, train_hmm(train, min_count=None)) for s in sentences], gold)
    for k in (2, 3):
        model = train_hmm(train, min_count=k)
        add(f"HMM (tiếng hiếm < {k} lần gom vào UNK)",
            [viterbi(s, model) for s in sentences], gold)
    train_l = train.assign(sentence=train["sentence"].str.lower(),
                           segmented=train["segmented"].str.lower())
    model = train_hmm(train_l, min_count=None)
    add("HMM (không phân biệt hoa/thường)",
        [viterbi(s.lower(), model) for s in sentences],
        [g.lower() for g in gold])
    save(pd.DataFrame(rows), "pilot_seed42")

    rows = []
    for seed in SEEDS:
        tr, te = train_test_split(data, test_size=0.2, random_state=seed)
        dic, L_ = build_dictionary(tr)
        model = train_hmm(tr)
        sents, gold_ = te["sentence"].tolist(), te["segmented"].tolist()
        preds = segment_all(sents, dic, L_, model)
        preds[NO_UNK] = [viterbi(x, train_hmm(tr, min_count=None)) for x in sents]
        row = {"Seed": seed}
        for name, pred in preds.items():
            row[f"{name} (ranh giới)"] = evaluate(gold_, pred, "boundary")[2]
            row[f"{name} (từ)"] = evaluate(gold_, pred, "word")[2]
        rows.append(row)
    save(with_mean(pd.DataFrame(rows)), "pilot_seeds")


# --------------------------------------------------------------- timing
def fmm_full(sentence, dictionary):
    syllables, result, i = sentence.split(), [], 0
    while i < len(syllables):
        for j in range(len(syllables), i, -1):
            candidate = "_".join(syllables[i:j])
            if candidate in dictionary:
                result.append(candidate)
                i = j
                break
        else:
            result.append(syllables[i])
            i += 1
    return " ".join(result)


def bmm_full(sentence, dictionary):
    syllables, result, i = sentence.split(), [], len(sentence.split()) - 1
    while i >= 0:
        for j in range(0, i + 1):
            candidate = "_".join(syllables[j:i + 1])
            if candidate in dictionary:
                result.insert(0, candidate)
                i = j - 1
                break
        else:
            result.insert(0, syllables[i])
            i -= 1
    return " ".join(result)


def table_timing(repeat=1000, trials=5):
    data = load_pilot()
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    dictionary, L = build_dictionary(train)
    sentences = test["sentence"].tolist()
    for s in sentences:
        assert fmm_full(s, dictionary) == fmm(s, dictionary, L)
        assert bmm_full(s, dictionary) == bmm(s, dictionary, L)
    print(f"Từ điển {len(dictionary)} từ, L = {L}; kết quả trước/sau tối ưu "
          f"giống nhau trên {len(sentences)} câu.")

    def best_time(func, with_L):
        times = []
        for _ in range(trials):
            start = time.perf_counter()
            for _ in range(repeat):
                for s in sentences:
                    func(s, dictionary, L) if with_L else func(s, dictionary)
            times.append(time.perf_counter() - start)
        return min(times)

    rows = []
    for name, old, new in [("FMM", fmm_full, fmm), ("BMM", bmm_full, bmm)]:
        t_old, t_new = best_time(old, False), best_time(new, True)
        rows.append({"Thuật toán": name, "Trước tối ưu (s)": t_old,
                     "Sau tối ưu (s)": t_new, "Tăng tốc (lần)": t_old / t_new})
    save(pd.DataFrame(rows), "timing")


# ------------------------------------------------------------ VTB seeds
def vtb_lowercase():
    splits = load_vtb()
    return splits, {k: lower(v) for k, v in splits.items()}


def table_vtb_seeds():
    _, low = vtb_lowercase()
    df = pd.concat([low["train"], low["dev"]], ignore_index=True)
    rows = []
    for seed in SEEDS:
        tr, te = train_test_split(df, test_size=0.2, random_state=seed)
        dictionary, L = build_dictionary(tr)
        model = train_hmm(tr)
        sents, gold = te["sentence"].tolist(), te["segmented"].tolist()
        preds = segment_all(sents, dictionary, L, model)
        preds[NO_UNK] = [viterbi(x, train_hmm(tr, min_count=None)) for x in sents]
        known = syllable_vocabulary(tr)
        syl = [s for x in sents for s in x.split()]
        row = {"Seed": seed}
        for name, pred in preds.items():
            row[f"{name} (ranh giới)"] = evaluate(gold, pred, "boundary")[2]
        for name, pred in preds.items():
            row[f"{name} (từ)"] = evaluate(gold, pred, "word")[2]
        row["Tiếng chưa gặp (%)"] = 100 * sum(s not in known for s in syl) / len(syl)
        rows.append(row)
    save(with_mean(pd.DataFrame(rows)), "vtb_seeds")


# ----------------------------------------------------- official test
def choose_weight(raw, weights=(0, 0.5, 1, 2, 5, 10), verbose=False):
    """Chọn trọng số Trie trên Dev: huấn luyện chỉ bằng Train."""
    dictionary, L = build_dictionary(raw["train"])
    trie, model = build_trie(dictionary), train_hmm(raw["train"])
    sents = raw["dev"]["sentence"].tolist()
    gold = raw["dev"]["segmented"].tolist()
    rows = []
    for w in weights:
        pred = [viterbi_trie(s, model, trie, L, weight=w) for s in sents]
        p, r, f = evaluate(gold, pred, "word")
        rows.append({"Trọng số": w, "Precision": p, "Recall": r, "F1": f,
                     "Exact Match": exact_match(gold, pred)})
    df = pd.DataFrame(rows)
    best_f1 = df["F1"].round(4).max()
    best = float(df[df["F1"].round(4) == best_f1]["Trọng số"].min())
    return df, best


def table_weights():
    raw = load_vtb()
    df, best = choose_weight(raw)
    save(df, "trie_weights")
    print(f"Trọng số được chọn (F1 cao nhất, nếu hòa lấy trọng số nhỏ nhất): {best}")


def final_predictions(raw, low, weight):
    train_dev_raw = pd.concat([raw["train"], raw["dev"]], ignore_index=True)
    train_dev_low = pd.concat([low["train"], low["dev"]], ignore_index=True)
    dictionary, L = build_dictionary(train_dev_low)
    dict_raw, L_raw = build_dictionary(train_dev_raw)
    trie = build_trie(dict_raw)
    hmm_raw, hmm_low = train_hmm(train_dev_raw), train_hmm(train_dev_low)
    s_low, s_raw = low["test"]["sentence"].tolist(), raw["test"]["sentence"].tolist()
    return {
        "FMM": [fmm(s, dictionary, L) for s in s_low],
        "BMM": [bmm(s, dictionary, L) for s in s_low],
        "HMM (chữ thường)": [viterbi(s, hmm_low) for s in s_low],
        "HMM": [viterbi(s, hmm_raw) for s in s_raw],
        "HMM-Trie": [viterbi_trie(s, hmm_raw, trie, L_raw, weight) for s in s_raw],
    }, trie


def table_test():
    raw = load_vtb()
    low = {k: lower(v) for k, v in raw.items()}
    _, weight = choose_weight(raw)
    preds, trie = final_predictions(raw, low, weight)
    gold = low["test"]["segmented"].tolist()
    print(f"Từ điển/Trie: {trie.size} mục từ; trọng số Trie = {weight}")
    # Đường cơ sở: coi mỗi tiếng là một từ
    preds = {"Tách mọi tiếng (cơ sở)": low["test"]["sentence"].tolist(), **preds}
    rows = []
    for name, pred in preds.items():
        p, r, f = evaluate(gold, pred, "word")
        wrong = count_wrong_sentences(gold, pred)
        rows.append({"Mô hình": name, "Precision": p, "Recall": r, "F1": f,
                     "F1 (ranh giới)": evaluate(gold, pred, "boundary")[2],
                     "Exact Match": exact_match(gold, pred),
                     "Câu sai": wrong, "Câu đúng": len(gold) - wrong})
    save(pd.DataFrame(rows), "test_official")


def table_oov():
    low = {k: lower(v) for k, v in load_vtb().items()}
    train_dev = pd.concat([low["train"], low["dev"]], ignore_index=True)
    known = syllable_vocabulary(train_dev)
    dictionary, _ = build_dictionary(train_dev)
    sylls = [s for x in low["test"]["sentence"] for s in x.split()]
    unknown = [s for s in sylls if s not in known]
    gold_words = [w for g in low["test"]["segmented"] for w in g.split()]
    multi = [w for w in gold_words if "_" in w]
    rows = [
        {"Mức": "Tiếng", "Tổng": len(sylls), "Chưa gặp": len(unknown),
         "Số loại chưa gặp": len(set(unknown))},
        {"Mức": "Từ (mọi độ dài)", "Tổng": len(gold_words),
         "Chưa gặp": sum(w not in dictionary for w in gold_words),
         "Số loại chưa gặp": len({w for w in gold_words if w not in dictionary})},
        {"Mức": "Từ nhiều tiếng", "Tổng": len(multi),
         "Chưa gặp": sum(w not in dictionary for w in multi),
         "Số loại chưa gặp": len({w for w in multi if w not in dictionary})},
    ]
    df = pd.DataFrame(rows)
    df["Tỷ lệ (%)"] = 100 * df["Chưa gặp"] / df["Tổng"]
    save(df, "oov_test", 2)


def table_categories():
    """Từ chuẩn bị bỏ sót, phân theo loại từ (Recall theo loại)."""
    low = {k: lower(v) for k, v in load_vtb().items()}
    train_dev = pd.concat([low["train"], low["dev"]], ignore_index=True)
    dictionary, L = build_dictionary(train_dev)
    known = syllable_vocabulary(train_dev)
    sents = low["test"]["sentence"].tolist()
    gold = low["test"]["segmented"].tolist()
    preds = segment_all(sents, dictionary, L, train_hmm(train_dev))
    cats = ["Từ chứa tiếng lạ", "Từ mới, tiếng đã biết", "Từ có trong từ điển"]

    def classify(word):
        if any(x not in known for x in word.split("_")):
            return cats[0]
        return cats[1] if word not in dictionary else cats[2]

    total = {c: 0 for c in cats}
    for g in gold:
        for w in g.split():
            total[classify(w)] += 1
    rows = []
    for name, pred in preds.items():
        missed = {c: 0 for c in cats}
        for g, p in zip(gold, pred):
            pred_spans = word_spans(p)
            for w in words_with_spans(g):
                if (w["start"], w["end"]) not in pred_spans:
                    missed[classify(w["word"])] += 1
        for c in cats:
            rows.append({"Mô hình": name, "Loại": c, "Số từ chuẩn": total[c],
                         "Bỏ sót": missed[c],
                         "Recall (%)": 100 * (1 - missed[c] / total[c])})
    save(pd.DataFrame(rows), "missed_by_category", 2)


# ----------------------------------------------------------- errors
def table_errors(sample_size=50, seed=42):
    raw = load_vtb()
    low = {k: lower(v) for k, v in raw.items()}
    _, weight = choose_weight(raw)
    preds, _ = final_predictions(raw, low, weight)
    test = raw["test"]
    vocab = syllable_vocabulary(
        pd.concat([raw["train"], raw["dev"]], ignore_index=True))
    frame = pd.DataFrame({
        "sentence": low["test"]["sentence"],
        "gold": low["test"]["segmented"],
        "predicted": [p.lower() for p in preds["HMM"]],
        "upos": test["upos"],
    })
    wrong = frame[frame["gold"].str.split().str.join(" ")
                  != frame["predicted"].str.split().str.join(" ")].copy()
    print(f"Số câu HMM dự đoán sai: {len(wrong)} / {len(frame)}")
    sample = wrong.sample(n=min(sample_size, len(wrong)), random_state=seed)
    sample = sample.reset_index(drop=True)

    def analyse(df):
        rows = []
        for i, r in df.iterrows():
            tokens, groups = classify_sentence(
                r["gold"], r["predicted"], r["upos"], vocab)
            missing, extra = boundary_errors(r["gold"], r["predicted"])
            rows.append({"STT": i + 1, "Câu": r["sentence"], "Chuẩn": r["gold"],
                         "HMM": r["predicted"],
                         "Từ chuẩn sai ranh giới": ", ".join(tokens),
                         "Nhóm đặc điểm": ", ".join(sorted(groups)),
                         "groups": groups, "thiếu": missing, "thừa": extra})
        return rows

    sample_rows, all_rows = analyse(sample), analyse(wrong.reset_index(drop=True))
    detail = pd.DataFrame(sample_rows).drop(columns=["groups", "thiếu", "thừa"])
    save(detail, "error_sample50")

    group_rows = []
    for label, rows in [("50 câu", sample_rows), ("Toàn bộ câu sai", all_rows)]:
        for item in summarize(rows):
            group_rows.append({"Tập": label, **item})
    save(pd.DataFrame(group_rows), "error_groups", 2)

    boundary_rows = []
    for label, rows in [("50 câu", sample_rows), ("Toàn bộ câu sai", all_rows)]:
        miss, extra = sum(r["thiếu"] for r in rows), sum(r["thừa"] for r in rows)
        boundary_rows.append({"Tập": label, "Ranh giới thiếu": miss,
                              "Ranh giới thừa": extra, "Tổng": miss + extra,
                              "Tỷ lệ thừa (%)": 100 * extra / (miss + extra)})
    save(pd.DataFrame(boundary_rows), "error_boundaries", 2)

    redup = set()
    for _, r in sample.iterrows():
        tags = r["upos"].split()
        for w in wrong_gold_words(r["gold"], r["predicted"]):
            if tags[w["index"]] != "PROPN" and is_reduplicative(w["word"]):
                redup.add(w["word"])
    redup = sorted(redup)
    print("\nTừ được quy tắc nhận là từ láy trong 50 câu (để kiểm tra bằng mắt):")
    print(", ".join(redup), f"({len(redup)} từ)")


def table_errors_models(examples=3):
    """Lỗi tách quá mức / ghép quá mức của FMM, BMM, HMM trên toàn bộ Test."""
    from collections import Counter
    raw = load_vtb()
    low = {k: lower(v) for k, v in raw.items()}
    _, weight = choose_weight(raw)
    preds, _ = final_predictions(raw, low, weight)
    gold = low["test"]["segmented"].tolist()
    rows, ex_rows, top_rows = [], [], []
    for name in ["FMM", "BMM", "HMM"]:
        pred = [p.lower() for p in preds[name]]
        wrong = [i for i, (g, p) in enumerate(zip(gold, pred))
                 if " ".join(g.split()) != " ".join(p.split())]
        split_n = merge_n = both_n = miss_t = extra_t = 0
        over_split, over_merge = Counter(), Counter()
        for i in wrong:
            miss, extra = boundary_errors(gold[i], pred[i])
            # thừa ranh giới = tách quá mức; thiếu ranh giới = ghép quá mức
            split_n += extra > 0
            merge_n += miss > 0
            both_n += extra > 0 and miss > 0
            miss_t += miss
            extra_t += extra
            pw = set(pred[i].split())
            gw = set(gold[i].split())
            over_split.update(w for w in gw - pw if "_" in w)
            over_merge.update(w for w in pw - gw if "_" in w)
        rows.append({"Mô hình": name, "Câu sai": len(wrong),
                     "Câu có ranh giới thừa (tách quá mức)": split_n,
                     "Câu có ranh giới thiếu (ghép quá mức)": merge_n,
                     "Câu có cả hai": both_n,
                     "Ranh giới thừa": extra_t, "Ranh giới thiếu": miss_t})
        for w, c in over_split.most_common(8):
            top_rows.append({"Mô hình": name, "Loại": "Từ chuẩn bị tách", "Từ": w, "Số lần": c})
        for w, c in over_merge.most_common(5):
            top_rows.append({"Mô hình": name, "Loại": "Từ dự đoán không có trong chuẩn", "Từ": w, "Số lần": c})
        for i in wrong[:examples]:
            ex_rows.append({"Mô hình": name, "Chuẩn": gold[i], "Dự đoán": pred[i]})
    save(pd.DataFrame(rows), "error_models")
    save(pd.DataFrame(top_rows), "error_models_top")
    save(pd.DataFrame(ex_rows), "error_models_examples")


# -------------------------------------------------------------- gap
def mean_over_seeds(frame, hmm_kwargs, level):
    """F1 trung bình trên ba lần chia ngẫu nhiên 80/20 của Train+Dev."""
    out = {"FMM": [], "BMM": [], "HMM": []}
    unseen = []
    for seed in SEEDS:
        tr, te = train_test_split(frame, test_size=0.2, random_state=seed)
        dictionary, L = build_dictionary(tr)
        sents, gold = te["sentence"].tolist(), te["segmented"].tolist()
        preds = segment_all(sents, dictionary, L, train_hmm(tr, **hmm_kwargs))
        for name, pred in preds.items():
            out[name].append(evaluate(gold, pred, level)[2])
        known = syllable_vocabulary(tr)
        syl = [x for t in sents for x in t.split()]
        unseen.append(100 * sum(x not in known for x in syl) / len(syl))
    return ({k: sum(v) / len(v) for k, v in out.items()},
            sum(unseen) / len(unseen))


def table_gap():
    """Giải thích chênh lệch F1 giữa thiết lập Tuần 5 (ranh giới, chia ngẫu nhiên)
    và Tuần 6 (mức từ, Test chính thức): đổi từng yếu tố một."""
    _, low = vtb_lowercase()
    raw = load_vtb()
    frame = pd.concat([low["train"], low["dev"]], ignore_index=True)
    frame_raw = pd.concat([raw["train"], raw["dev"]], ignore_index=True)
    sents = low["test"]["sentence"].tolist()
    gold = low["test"]["segmented"].tolist()
    dictionary, L = build_dictionary(frame)
    known = syllable_vocabulary(frame)
    syl = [x for t in sents for x in t.split()]
    test_unseen = 100 * sum(x not in known for x in syl) / len(syl)

    def test_f1(model, level, case="lower"):
        if case == "lower":
            pred = [viterbi(x, model) for x in sents]
        else:
            pred = [viterbi(x, model) for x in raw["test"]["sentence"]]
        return evaluate(gold, pred, level)[2]

    steps = []
    f, u = mean_over_seeds(frame, {"min_count": None}, "boundary")
    steps.append(("0. Thiết lập Tuần 5: chia ngẫu nhiên, ranh giới, không gom tiếng hiếm", f["HMM"], u))
    f, u = mean_over_seeds(frame, {}, "boundary")
    steps.append(("1. Gom tiếng hiếm (< 2 lần) vào UNK", f["HMM"], u))
    m_low = train_hmm(frame)
    steps.append(("2. Đổi sang Test chính thức (độ đo ranh giới)", test_f1(m_low, "boundary"), test_unseen))
    steps.append(("3. Đổi sang độ đo mức từ", test_f1(m_low, "word"), test_unseen))
    m_raw = train_hmm(frame_raw)
    steps.append(("4. Giữ chữ hoa/thường (thiết lập Tuần 6)", test_f1(m_raw, "word", "raw"), test_unseen))
    save(pd.DataFrame(steps, columns=["Bước thay đổi", "F1 của HMM", "Tiếng chưa gặp (%)"]),
         "gap_steps")

    rows = []
    for level, label in [("boundary", "ranh giới"), ("word", "từ")]:
        f, u = mean_over_seeds(frame, {}, level)
        pred = segment_all(sents, dictionary, L, m_low)
        for name in f:
            rows.append({"Thiết lập": "Chia ngẫu nhiên 80/20, trung bình 3 seed",
                         "Độ đo": label, "Mô hình": name, "F1": f[name]})
            rows.append({"Thiết lập": "Test chính thức",
                         "Độ đo": label, "Mô hình": name,
                         "F1": evaluate(gold, pred[name], level)[2]})
    save(pd.DataFrame(rows), "gap_f1")


TABLES = {"pilot": table_pilot, "timing": table_timing,
          "vtb-seeds": table_vtb_seeds, "test": table_test, "oov": table_oov,
          "weights": table_weights, "categories": table_categories,
          "errors": table_errors, "errors-models": table_errors_models, "gap": table_gap}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--table", default="vtb-seeds",
                        choices=list(TABLES) + ["all"])
    args = parser.parse_args()
    for name in (TABLES if args.table == "all" else [args.table]):
        TABLES[name]()

# Tách từ tiếng Việt: Maximum Matching và HMM-Viterbi

Đồ án cơ sở ngành, Trường Đại học Nha Trang, Khoa Công nghệ thông tin.

Dự án cài đặt và so sánh bốn phương pháp tách từ tiếng Việt:

- **FMM** (Forward Maximum Matching): so khớp từ dài nhất theo hướng trái sang phải.
- **BMM** (Backward Maximum Matching): so khớp từ dài nhất theo hướng phải sang trái.
- **HMM-Viterbi**: mô hình Markov ẩn hai trạng thái B/I, giải mã bằng thuật toán Viterbi.
- **HMM-Trie**: HMM-Viterbi có thêm điểm thưởng từ từ điển Trie (heuristic).

Các mô hình được đánh giá bằng Precision, Recall, F1-score và Exact Match.

## Cấu trúc thư mục

```text
├── dataset/
│   ├── dataset.csv                 120 câu tự gán nhãn
│   └── UD_Vietnamese-VTB/          UD_Vietnamese-VTB (CoNLL-U và CSV đã chuyển đổi)
├── src/
│   ├── fmm.py, bmm.py              Maximum Matching
│   ├── hmm.py                      Huấn luyện HMM và giải mã Viterbi
│   ├── hmm_trie.py                 Trie và Viterbi có điểm thưởng Trie
│   ├── evaluation.py               Precision/Recall/F1 (mức ranh giới và mức từ), Exact Match
│   ├── error_analysis.py           Phân nhóm lỗi
│   └── data.py                     Đọc và chuẩn bị dữ liệu
├── experiments/run_experiments.py  Chạy lại từng bảng số liệu
├── results/                        Kết quả của từng bảng (CSV)
├── tests/                          Unit test
├── notebooks/                      Các notebook Tuần 3 đến Tuần 6
└── demo.py                         Demo nhập câu và xem kết quả tách từ
```

## Cài đặt

Python 3.10 trở lên và các thư viện `pandas`, `scikit-learn`:

```bash
pip install pandas scikit-learn
```

## Demo

```bash
python demo.py "Sinh viên trường Đại học Nha Trang học công nghệ thông tin."
python demo.py            # nhập nhiều câu, bỏ trống để thoát
```

Chương trình huấn luyện các mô hình từ Train + Dev của UD_Vietnamese-VTB (dưới 1 giây), chuyển câu về chữ thường, tách dấu câu và in kết quả của FMM, BMM, HMM, HMM-Trie. Các tiếng trong cùng một từ được nối bằng dấu `_`.

## Chạy lại từng bảng số liệu

Chạy tại thư mục gốc của dự án. Mỗi lệnh in bảng ra màn hình và lưu vào `results/`.

| Bảng trong báo cáo | Lệnh | Tệp kết quả |
|---|---|---|
| Thực nghiệm sơ bộ trên 120 câu (seed 42; ba seed) | `PYTHONPATH=src python experiments/run_experiments.py --table pilot` | `pilot_seed42.csv`, `pilot_seeds.csv` |
| Thời gian chạy trước và sau khi giới hạn độ dài L | `... --table timing` | `timing.csv` |
| F1 trên UD_Vietnamese-VTB, ba lần chia 80/20 | `... --table vtb-seeds` | `vtb_seeds.csv` |
| Đánh giá trên Test chính thức (P, R, F1, Exact Match) | `... --table test` | `test_official.csv` |
| Thống kê tiếng và từ chưa gặp trong Test | `... --table oov` | `oov_test.csv` |
| Từ chuẩn bị bỏ sót theo loại (từ chứa tiếng lạ, từ mới, từ có trong từ điển) | `... --table categories` | `missed_by_category.csv` |
| Chọn trọng số Trie trên Dev | `... --table weights` | `trie_weights.csv` |
| Phân tích lỗi (50 câu và toàn bộ câu sai) | `... --table errors` | `error_sample50.csv`, `error_groups.csv`, `error_boundaries.csv` |
| Lỗi tách quá mức / ghép quá mức của FMM, BMM, HMM trên toàn bộ Test | `... --table errors-models` | `error_models.csv`, `error_models_top.csv`, `error_models_examples.csv` |
| Chênh lệch F1 giữa độ đo ranh giới và độ đo mức từ | `... --table gap` | `gap_steps.csv`, `gap_f1.csv` |
| Tất cả các bảng trên | `... --table all` | |

Unit test:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Các notebook trong `notebooks/` chạy trên Google Colab và dùng chính mã trong `src/`.

## Dữ liệu

- **Bộ 120 câu tự gán nhãn** (`dataset/dataset.csv`): hai cột `sentence` (các tiếng cách nhau bằng dấu cách) và `segmented` (các tiếng cùng một từ nối bằng `_`).
- **UD_Vietnamese-VTB**: Train 1400, Dev 1121, Test 793 câu (sau khi loại các câu trùng giữa các tập), tổng cộng 3314 câu. Dữ liệu CoNLL-U được chuyển về cùng định dạng hai cột; nhãn từ loại UPOS được giữ lại để phân tích lỗi.

## Kết quả chính

Đánh giá trên Test chính thức (793 câu), độ đo mức từ. HMM huấn luyện trên Train + Dev và giữ chữ hoa/chữ thường; FMM và BMM dùng văn bản chữ thường:

| Mô hình | Precision | Recall | F1-score | Exact Match |
|---|---:|---:|---:|---:|
| FMM | 0.8792 | 0.9282 | 0.9030 | 0.4388 |
| BMM | 0.8808 | 0.9299 | 0.9047 | 0.4439 |
| HMM | 0.7954 | 0.8215 | 0.8082 | 0.1917 |
| HMM-Trie | 0.7959 | 0.8237 | 0.8095 | 0.1917 |

Hai độ đo F1 khác nhau (theo ranh giới giữa các từ và theo từ) cho các con số khác nhau trên cùng một mô hình; xem `--table gap` và báo cáo để biết chi tiết. Trọng số Trie được chọn trên Dev; tập Test chỉ dùng để báo cáo kết quả cuối.

## Hạn chế

- FMM và BMM phụ thuộc vào độ bao phủ của từ điển.
- HMM gặp khó khăn với các tiếng chưa xuất hiện hoặc hiếm trong dữ liệu huấn luyện, với tên riêng và từ láy.
- Trie được dùng như điểm thưởng bổ sung, chưa phải giải mã bị ràng buộc hoàn toàn bởi từ điển.
- Nhóm "Từ láy" trong phân tích lỗi được ước lượng bằng quy tắc ngữ âm nên có thể nhận nhầm một số từ ghép.
- Trong giai đoạn khảo sát ban đầu, một số trọng số Trie đã được thử trên tập Test, nên Test không hoàn toàn độc lập với quá trình thử nghiệm.

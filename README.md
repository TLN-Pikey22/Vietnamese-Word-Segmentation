# Tách từ tiếng Việt: Maximum Matching và HMM-Viterbi

Đồ án cơ sở ngành, Trường Đại học Nha Trang, Khoa Công nghệ thông tin.

## 1. Giới thiệu

Dự án nghiên cứu và cài đặt chương trình tách từ tiếng Việt bằng bốn phương pháp:

- **FMM (Forward Maximum Matching):** so khớp từ dài nhất theo hướng trái sang phải.
- **BMM (Backward Maximum Matching):** so khớp từ dài nhất theo hướng phải sang trái.
- **HMM-Viterbi:** mô hình Markov ẩn hai trạng thái B/I, giải mã bằng thuật toán Viterbi.
- **HMM-Trie:** HMM-Viterbi có thêm điểm thưởng từ từ điển Trie (heuristic).

Các mô hình được so sánh bằng Precision, Recall, F1-score và Exact Match trên bộ dữ liệu UD_Vietnamese-VTB. Dự án gồm xây dựng từ điển, ước lượng xác suất cho HMM, tối ưu thuật toán, cấu trúc Trie, kiểm thử bằng unit test, phân tích lỗi và một chương trình demo.

## 2. Công nghệ sử dụng

- Ngôn ngữ: Python 3.10 trở lên.
- Thư viện: pandas, scikit-learn và các thư viện chuẩn của Python.
- Môi trường: máy cá nhân hoặc Google Colab (các notebook).
- Cấu trúc tra cứu từ: bảng băm (`set`) cho FMM/BMM, Trie cho HMM-Trie.
- Kiểm thử: `unittest`.

## 3. Cấu trúc thư mục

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
├── demo.py                         Demo nhập câu và xem kết quả tách từ
└── README.md
```

## 4. Cài đặt

```bash
git clone https://github.com/TLN-Pikey22/Vietnamese-Word-Segmentation.git
cd Vietnamese-Word-Segmentation
pip install pandas scikit-learn
```

## 5. Dữ liệu

- **Bộ 120 câu tự gán nhãn** (`dataset/dataset.csv`): hai cột `sentence` (các tiếng cách nhau bằng dấu cách) và `segmented` (các tiếng cùng một từ nối bằng `_`). Dùng ở giai đoạn đầu để xây dựng và kiểm tra thuật toán; chia 96 câu huấn luyện và 24 câu kiểm tra.
- **UD_Vietnamese-VTB**: dữ liệu CoNLL-U được chuyển về cùng định dạng hai cột; nhãn từ loại UPOS được giữ lại để phân tích lỗi. Sau khi loại các câu trùng giữa các tập:

| Tập | Số câu |
|---|---:|
| Train | 1400 |
| Dev | 1121 |
| Test | 793 |
| Tổng cộng | 3314 |

Từ điển của FMM/BMM xây từ Train + Dev (chữ thường): 5909 từ, độ dài từ lớn nhất L = 7.

## 6. Các phương pháp

### 6.1. FMM (Forward Maximum Matching)

Duyệt câu từ trái sang phải. Tại mỗi vị trí, thử các đoạn có độ dài từ L giảm đến 1 và chọn đoạn dài nhất có trong từ điển. Nếu không có đoạn nào khớp, giữ nguyên tiếng hiện tại.

### 6.2. BMM (Backward Maximum Matching)

Duyệt câu từ phải sang trái theo cùng nguyên tắc, sau đó ghép lại theo đúng thứ tự ban đầu. Với từ điển {học, sinh, học_sinh, sinh_học} và câu `học sinh học sinh học`: FMM cho `học_sinh học_sinh học`, BMM cho `học sinh_học sinh_học`.

Giới hạn độ dài tìm kiếm bằng L giảm số lần tra từ điển từ O(n²) xuống O(n·L) mỗi câu.

### 6.3. HMM kết hợp Viterbi

Hai trạng thái: **B** (bắt đầu một từ) và **I** (tiếng nằm bên trong một từ nhiều tiếng). Xác suất khởi đầu, chuyển trạng thái và phát xạ được ước lượng từ dữ liệu huấn luyện, làm trơn Laplace (α = 1), gom tiếng hiếm (ít hơn `min_count` = 2 lần) vào `<UNK>` và dùng logarit xác suất. Viterbi tìm chuỗi nhãn có xác suất cao nhất, độ phức tạp O(n·|S|²) = O(4n) mỗi câu. Dấu câu luôn được tách thành từ riêng.

### 6.4. HMM-Trie

Trie lưu các từ của tập huấn luyện, mỗi cạnh là một tiếng. Khi một từ nhiều tiếng trong Trie kết thúc ngay trước tiếng hiện tại, điểm của trạng thái B được cộng thêm `w` (trọng số chọn trên Dev, w = 2). Đây là heuristic, chưa phải giải mã bị ràng buộc hoàn toàn bởi từ điển.

## 7. Độ đo đánh giá

- **Mức từ:** một từ dự đoán đúng khi cả hai biên (start, end) khớp với một từ chuẩn.
- **Mức ranh giới:** chỉ xét các vị trí nằm giữa hai từ liền nhau (không tính cuối câu).
- **Exact Match:** tỷ lệ câu trùng hoàn toàn với câu chuẩn (không phân biệt hoa/thường).

Hai độ đo F1 cho giá trị khác nhau đáng kể trên cùng một kết quả: độ đo mức ranh giới dễ đạt điểm cao vì phần lớn các vị trí giữa hai tiếng là ranh giới thật. Mỗi bảng dưới đây ghi rõ độ đo được dùng.

## 8. Kết quả thực nghiệm

### 8.1. Bộ 120 câu (seed 42, mức từ)

| Mô hình | Precision | Recall | F1 |
|---|---:|---:|---:|
| FMM | 0.5698 | 0.7259 | 0.6384 |
| BMM | 0.5698 | 0.7259 | 0.6384 |
| HMM (giữ mọi tiếng) | 0.7395 | 0.6519 | 0.6929 |
| HMM (tiếng hiếm < 2 lần gom vào UNK) | 0.6129 | 0.5630 | 0.5869 |
| HMM (tiếng hiếm < 3 lần gom vào UNK) | 0.5630 | 0.4963 | 0.5276 |
| HMM (không phân biệt hoa/thường) | 0.7143 | 0.6296 | 0.6693 |

Ba seed (42, 123, 2026), F1 mức ranh giới:

| Seed | FMM | BMM | HMM | HMM (giữ mọi tiếng) |
|---|---:|---:|---:|---:|
| 42 | 0.8571 | 0.8571 | 0.7583 | 0.8252 |
| 123 | 0.8548 | 0.8548 | 0.7100 | 0.8325 |
| 2026 | 0.8550 | 0.8550 | 0.7719 | 0.8378 |
| Trung bình | 0.8556 | 0.8556 | 0.7467 | 0.8319 |

Trên bộ nhỏ này, gom tiếng hiếm vào UNK làm HMM kém hẳn; kết quả có độ biến động cao vì chỉ có 24 câu kiểm tra.

### 8.2. Tối ưu độ dài tìm kiếm L

Từ điển 302 từ, L = 3. Thời gian đo 1000 lần trên 24 câu (giá trị nhỏ nhất trong 5 lượt đo); kết quả tách trước và sau tối ưu giống hệt nhau.

| Thuật toán | Trước tối ưu (s) | Sau tối ưu (s) | Tăng tốc (lần) |
|---|---:|---:|---:|
| FMM | 0.1555 | 0.0749 | 2.0764 |
| BMM | 0.1621 | 0.0760 | 2.1336 |

### 8.3. UD_Vietnamese-VTB, ba lần chia ngẫu nhiên 80/20 (Train + Dev)

| Seed | FMM (rg) | BMM (rg) | HMM (rg) | HMM (giữ mọi tiếng) (rg) | FMM (từ) | BMM (từ) | HMM (từ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.9646 | 0.9643 | 0.9227 | 0.9195 | 0.9051 | 0.9047 | 0.8059 |
| 123 | 0.9657 | 0.9655 | 0.9252 | 0.9204 | 0.9078 | 0.9074 | 0.8103 |
| 2026 | 0.9653 | 0.9651 | 0.9190 | 0.9179 | 0.9059 | 0.9055 | 0.7975 |
| Trung bình | 0.9652 | 0.9650 | 0.9223 | 0.9193 | 0.9063 | 0.9059 | 0.8046 |

`rg` là mức ranh giới; các cột `(từ)` là mức từ.

### 8.4. Đánh giá trên Test chính thức (793 câu)

Huấn luyện trên Train + Dev. FMM/BMM và `HMM (chữ thường)` dùng văn bản chữ thường; `HMM` và `HMM-Trie` giữ nguyên chữ hoa/chữ thường. Hàng đầu là đường cơ sở coi mỗi tiếng là một từ.

| Mô hình | Precision | Recall | F1 | F1 (ranh giới) | Exact Match |
|---|---:|---:|---:|---:|---:|
| Tách mọi tiếng (cơ sở) | 0.6945 | 0.8227 | 0.7532 | 0.9099 | 0.1425 |
| FMM | 0.8792 | 0.9282 | 0.9030 | 0.9634 | 0.4388 |
| BMM | 0.8808 | 0.9299 | 0.9047 | 0.9643 | 0.4439 |
| HMM (chữ thường) | 0.7999 | 0.8354 | 0.8173 | 0.9271 | 0.2055 |
| HMM | 0.7954 | 0.8215 | 0.8082 | 0.9246 | 0.1917 |
| HMM-Trie | 0.7959 | 0.8237 | 0.8095 | 0.9264 | 0.1917 |

### 8.5. Vì sao F1 của HMM giảm từ khoảng 0.92 xuống 0.81

Đổi lần lượt từng yếu tố trên cùng một mô hình HMM:

| Bước thay đổi | F1 của HMM | Tiếng chưa gặp (%) |
|---|---:|---:|
| 0. Thiết lập Tuần 5: chia ngẫu nhiên, ranh giới, không gom tiếng hiếm | 0.9193 | 2.3558 |
| 1. Gom tiếng hiếm (< 2 lần) vào UNK | 0.9223 | 2.3558 |
| 2. Đổi sang Test chính thức (độ đo ranh giới) | 0.9271 | 2.1593 |
| 3. Đổi sang độ đo mức từ | 0.8173 | 2.1593 |
| 4. Giữ chữ hoa/thường (thiết lập Tuần 6) | 0.8082 | 2.1593 |

Phần giảm gần như hoàn toàn do đổi độ đo từ mức ranh giới sang mức từ, không phải do dữ liệu kiểm tra.

### 8.6. Tiếng và từ chưa gặp, từ bị bỏ sót theo loại

| Mức | Tổng | Chưa gặp | Số loại chưa gặp | Tỷ lệ (%) |
|---|---:|---:|---:|---:|
| Tiếng | 13801 | 298 | 232 | 2.16 |
| Từ (mọi độ dài) | 11650 | 1058 | 680 | 9.08 |
| Từ nhiều tiếng | 2065 | 669 | 502 | 32.40 |

| Mô hình | Loại | Số từ chuẩn | Bỏ sót | Recall (%) |
|---|---:|---:|---:|---:|
| FMM | Từ chứa tiếng lạ | 274 | 125 | 54.38 |
| FMM | Từ mới, tiếng đã biết | 784 | 544 | 30.61 |
| FMM | Từ có trong từ điển | 10592 | 168 | 98.41 |
| BMM | Từ chứa tiếng lạ | 274 | 125 | 54.38 |
| BMM | Từ mới, tiếng đã biết | 784 | 544 | 30.61 |
| BMM | Từ có trong từ điển | 10592 | 148 | 98.60 |
| HMM | Từ chứa tiếng lạ | 274 | 130 | 52.55 |
| HMM | Từ mới, tiếng đã biết | 784 | 440 | 43.88 |
| HMM | Từ có trong từ điển | 10592 | 1348 | 87.27 |

FMM/BMM nhận ra gần hết các từ có trong từ điển nhưng ít từ mới; HMM nhận ra nhiều từ mới hơn nhưng bỏ sót nhiều từ thông dụng.

### 8.7. Phân tích lỗi của HMM

Mẫu 50 câu HMM dự đoán sai (seed 42) và toàn bộ 641 câu sai. Các nhóm có thể trùng nhau; nhóm "từ láy" là ước lượng bằng quy tắc ngữ âm.

| Tập | Nhóm | Số câu | Tỷ lệ (%) |
|---|---:|---:|---:|
| 50 câu | OOV | 7 | 14.00 |
| 50 câu | Tên riêng | 13 | 26.00 |
| 50 câu | Từ láy | 12 | 24.00 |
| 50 câu | Số và dấu câu | 3 | 6.00 |
| 50 câu | Khác | 23 | 46.00 |
| Toàn bộ câu sai | OOV | 115 | 17.94 |
| Toàn bộ câu sai | Tên riêng | 158 | 24.65 |
| Toàn bộ câu sai | Từ láy | 119 | 18.56 |
| Toàn bộ câu sai | Số và dấu câu | 18 | 2.81 |
| Toàn bộ câu sai | Khác | 327 | 51.01 |

| Tập | Ranh giới thiếu | Ranh giới thừa | Tổng | Tỷ lệ thừa (%) |
|---|---:|---:|---:|---:|
| 50 câu | 59 | 83 | 142 | 58.45 |
| Toàn bộ câu sai | 642 | 1024 | 1666 | 61.46 |

Ranh giới thừa nhiều hơn ranh giới thiếu: HMM có xu hướng tách các từ ghép thành tiếng riêng hơn là ghép nhầm các từ độc lập.

### 8.8. Chọn trọng số Trie trên Dev

| Trọng số | Precision | Recall | F1 | Exact Match |
|---|---:|---:|---:|---:|
| 0.0000 | 0.7487 | 0.8051 | 0.7759 | 0.0669 |
| 0.5000 | 0.7494 | 0.8067 | 0.7770 | 0.0678 |
| 1.0000 | 0.7498 | 0.8074 | 0.7775 | 0.0678 |
| 2.0000 | 0.7500 | 0.8077 | 0.7778 | 0.0678 |
| 5.0000 | 0.7498 | 0.8077 | 0.7777 | 0.0678 |
| 10.0000 | 0.7499 | 0.8079 | 0.7778 | 0.0678 |

Chọn w = 2 (F1 cao nhất, nếu hòa lấy trọng số nhỏ nhất). Sau đó huấn luyện lại bằng Train + Dev: HMM-Trie đạt F1 0.8095 so với 0.8082 của HMM (tăng 0.0013), Exact Match không đổi.

## 9. Demo

```bash
python demo.py "Sinh viên trường Đại học Nha Trang học công nghệ thông tin."
python demo.py            # nhập nhiều câu, bỏ trống để thoát
```

Chương trình huấn luyện các mô hình từ Train + Dev của UD_Vietnamese-VTB (dưới 1 giây), chuyển câu về chữ thường, tách dấu câu và in kết quả của FMM, BMM, HMM, HMM-Trie. Các tiếng trong cùng một từ được nối bằng dấu `_`.

## 10. Chạy lại từng bảng số liệu

Chạy tại thư mục gốc của dự án. Mỗi lệnh in bảng ra màn hình và lưu vào `results/`.

| Bảng | Lệnh | Tệp kết quả |
|---|---|---|
| 8.1 Bộ 120 câu | `PYTHONPATH=src python experiments/run_experiments.py --table pilot` | `pilot_seed42.csv`, `pilot_seeds.csv` |
| 8.2 Thời gian chạy | `... --table timing` | `timing.csv` |
| 8.3 VTB, ba seed | `... --table vtb-seeds` | `vtb_seeds.csv` |
| 8.4 Test chính thức | `... --table test` | `test_official.csv` |
| 8.6 Tiếng và từ chưa gặp | `... --table oov` | `oov_test.csv` |
| 8.6 Từ bị bỏ sót theo loại | `... --table categories` | `missed_by_category.csv` |
| 8.8 Trọng số Trie | `... --table weights` | `trie_weights.csv` |
| 8.7 Phân tích lỗi | `... --table errors` | `error_sample50.csv`, `error_groups.csv`, `error_boundaries.csv` |
| 8.5 Chênh lệch F1 | `... --table gap` | `gap_steps.csv`, `gap_f1.csv` |
| Tất cả | `... --table all` | |

Unit test:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## 11. Chạy trên Google Colab

1. Mở https://colab.research.google.com/ và tải notebook trong `notebooks/` lên.
2. Chạy lần lượt các ô lệnh từ trên xuống; notebook tự tải mã nguồn từ repo và dữ liệu UD_Vietnamese-VTB.
3. Khi chạy lệnh shell trong Colab, thêm dấu `!` phía trước.

## 12. Hạn chế

- FMM và BMM phụ thuộc vào độ bao phủ của từ điển (32% từ nhiều tiếng trong Test không có trong từ điển).
- HMM hai trạng thái chỉ dùng thông tin từng tiếng và nhãn liền trước; gặp khó khăn với tiếng hiếm, tên riêng và từ láy.
- Trie hiện là heuristic cộng điểm, chưa phải giải mã bị ràng buộc bởi từ điển; mức cải thiện nhỏ.
- Nhóm "từ láy" trong phân tích lỗi chỉ là ước lượng bằng quy tắc ngữ âm.
- Kết quả trên bộ 120 câu có độ biến động cao.
- Trong giai đoạn khảo sát ban đầu, một số trọng số Trie đã được thử trên tập Test, nên Test không hoàn toàn độc lập với quá trình thử nghiệm.

## 13. Hướng phát triển

- Mở rộng và cải thiện chất lượng dữ liệu, từ điển.
- Cải thiện cách kết hợp Trie với HMM, ví dụ giải mã bị ràng buộc bởi từ điển.
- Xử lý tốt hơn tiếng chưa gặp, tên riêng, số và từ láy.
- Thử các mô hình gán nhãn chuỗi nâng cao hơn (CRF, mạng nơ-ron) và so sánh với các bộ tách từ đã công bố.

## 14. Kết luận

Dự án đã cài đặt và so sánh FMM, BMM, HMM-Viterbi và HMM-Trie. Trên UD_Vietnamese-VTB, FMM và BMM đạt F1 mức từ khoảng 0.90, cao hơn HMM (0.81); kết hợp Trie giúp HMM tăng nhẹ nhưng chưa đổi kết luận. Phân tích lỗi cho thấy các khó khăn chính là từ chưa có trong từ điển, tên riêng, từ láy và việc HMM tách thừa từ ghép. Mọi bảng số liệu đều có lệnh chạy lại trong thư mục `experiments/`.

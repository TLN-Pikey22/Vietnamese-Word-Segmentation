# Vietnamese Word Segmentation

## 1. Giới thiệu

Dự án nghiên cứu và xây dựng chương trình tách từ tiếng Việt bằng ba phương pháp:

- **FMM (Forward Maximum Matching):** Tách từ theo hướng từ trái sang phải.
- **BMM (Backward Maximum Matching):** Tách từ theo hướng từ phải sang trái.
- **HMM (Hidden Markov Model):** Mô hình Markov ẩn kết hợp thuật toán Viterbi.

Mục tiêu của dự án là xây dựng các thuật toán tách từ, so sánh kết quả giữa các phương pháp và đánh giá chất lượng thông qua các chỉ số Precision, Recall và F1-score.

Trong quá trình thực hiện, dự án tiến hành xây dựng từ điển, ước lượng xác suất cho mô hình HMM, tối ưu thuật toán, xây dựng cấu trúc Trie, kiểm thử bằng Unit Tests và đánh giá kết quả trên dữ liệu tiếng Việt.

## 2. Công nghệ sử dụng

- Ngôn ngữ lập trình: Python.
- Môi trường thực hiện: Google Colab.
- Thư viện: Pandas, NumPy, Matplotlib, Scikit-learn và các thư viện chuẩn của Python.
- Cấu trúc tra cứu từ:
  - Hash Table (Python Set): sử dụng trong quá trình tra cứu từ của FMM và BMM.
  - Trie: sử dụng để hỗ trợ nhận diện các từ nhiều tiếng và cải thiện mô hình HMM.
- Thuật toán: Maximum Matching, HMM và Viterbi.
- Kiểm thử: Python Unittest.

## 3. Cấu trúc dự án

```text
Vietnamese-Word-Segmentation/
│
├── dataset/
│   ├── dataset.csv
│   └── UD_Vietnamese-VTB/
│       ├── vi_vtb-ud-train.conllu
│       ├── vi_vtb-ud-dev.conllu
│       ├── vi_vtb-ud-test.conllu
│       ├── train.csv
│       ├── dev.csv
│       └── test.csv
│
├── experiments/
│   └── run_experiments.py
│
├── notebooks/
│   ├── Vietnamese_Word_Segmentation_Week3.ipynb
│   ├── Vietnamese_Word_Segmentation_Week4.ipynb
│   ├── Vietnamese_Word_Segmentation_Week5.ipynb
│   └── Vietnamese_Word_Segmentation_Week6.ipynb
│
├── src/
│   ├── bmm.py
│   ├── fmm.py
│   └── hmm.py
│
├── tests/
│   ├── test_fmm_bmm.py
│   └── test_viterbi.py
│
├── README.md
└── requirements.txt
```

*Lưu ý: Cấu trúc trên là cấu trúc tham khảo. Cần đối chiếu với các tệp thực tế trong repository trước khi sử dụng làm cấu trúc chính thức.*

## 4. Dữ liệu

Dự án sử dụng hai nguồn dữ liệu:

### 4.1. Bộ dữ liệu tự gán nhãn

Ở giai đoạn đầu, dự án sử dụng 120 câu tiếng Việt được tự gán nhãn để xây dựng và kiểm tra các thuật toán.

Dữ liệu gồm hai cột:

- `sentence`: Câu đầu vào, các tiếng được phân cách bằng dấu cách.
- `segmented`: Câu đã tách từ, các tiếng thuộc cùng một từ được nối bằng dấu gạch dưới `_`.

### 4.2. Bộ dữ liệu UD_Vietnamese-VTB

Ở giai đoạn tiếp theo, dự án sử dụng bộ dữ liệu UD_Vietnamese-VTB để mở rộng dữ liệu và đánh giá các phương pháp trên nguồn dữ liệu được gán nhãn.

Dữ liệu sau khi chuyển đổi và loại bỏ các câu trùng lặp giữa các tập có số lượng:

| Tập dữ liệu | Số câu |
|---|---:|
| Train | 1400 |
| Dev | 1121 |
| Test | 793 |
| Tổng cộng | 3314 |

Dữ liệu được chuyển đổi về định dạng CSV với hai cột `sentence` và `segmented`.

Trong thực nghiệm Tuần 5, Train và Dev được kết hợp để phục vụ quá trình chia dữ liệu và huấn luyện. Tập Test chính thức được giữ riêng để thực hiện đánh giá bổ sung.

## 5. Các phương pháp

### 5.1. FMM (Forward Maximum Matching)

Duyệt câu từ trái sang phải. Tại mỗi vị trí, thuật toán chọn chuỗi tiếng dài nhất có trong từ điển.

Nếu không tìm thấy từ phù hợp, thuật toán giữ nguyên tiếng hiện tại.

### 5.2. BMM (Backward Maximum Matching)

Duyệt câu từ phải sang trái. Tại mỗi vị trí, thuật toán chọn chuỗi tiếng dài nhất có trong từ điển.

Sau khi hoàn thành, kết quả được ghép lại theo đúng thứ tự ban đầu của câu.

### 5.3. HMM kết hợp Viterbi

Sử dụng mô hình Markov ẩn với hai trạng thái:

- B: Bắt đầu một từ.
- I: Tiếng nằm bên trong một từ nhiều tiếng.

Các xác suất khởi đầu, chuyển trạng thái và phát xạ được ước lượng từ dữ liệu huấn luyện.

Mô hình sử dụng làm trơn Laplace để hạn chế xác suất bằng 0, bổ sung trạng thái `<UNK>` để xử lý các tiếng chưa xuất hiện trong tập huấn luyện và sử dụng log xác suất trong quá trình tính toán.

Sau đó, thuật toán Viterbi được áp dụng để tìm chuỗi trạng thái có xác suất cao nhất.

## 6. Kết quả thực nghiệm Tuần 3

Kết quả đánh giá trên tập Test:

| Mô hình | Precision | Recall | F1-score |
|---|---:|---:|---:|
| FMM | 0.5698 | 0.7259 | 0.6384 |
| BMM | 0.5698 | 0.7259 | 0.6384 |
| HMM ban đầu | 0.7395 | 0.6519 | 0.6929 |
| HMM UNK ngưỡng 2 | 0.6129 | 0.5630 | 0.5869 |
| HMM UNK ngưỡng 3 | 0.5630 | 0.4963 | 0.5276 |
| HMM không phân biệt hoa/thường | 0.7143 | 0.6296 | 0.6693 |

HMM ban đầu đạt F1-score cao nhất (0.6929) trong các phương pháp và biến thể được thử nghiệm ở Tuần 3.

## 7. Tối ưu thuật toán và thực nghiệm Tuần 4

### 7.1. Tối ưu độ dài tìm kiếm L

Đối với FMM và BMM, thay vì tìm kiếm trên toàn bộ phần còn lại của câu, thuật toán giới hạn độ dài chuỗi cần kiểm tra bằng độ dài từ dài nhất trong từ điển.

Trong thực nghiệm, từ điển có 302 từ và độ dài từ lớn nhất là L = 3.

Việc giới hạn phạm vi tìm kiếm giúp giảm số lần kiểm tra từ không cần thiết.

### 7.2. Kết quả đo thời gian

Thực hiện đo thời gian với 24 câu kiểm tra, lặp lại 1000 lần.

| Thuật toán | Trước tối ưu (giây) | Sau tối ưu (giây) | Tốc độ cải thiện |
|---|---:|---:|---:|
| FMM | 0.9562 | 0.2123 | 4.50 lần |
| BMM | 0.4229 | 0.2190 | 1.93 lần |

Kết quả cho thấy việc giới hạn độ dài tìm kiếm L giúp giảm đáng kể thời gian thực thi của cả FMM và BMM.

Thời gian thực thi có thể thay đổi tùy thuộc vào môi trường và cấu hình máy tính.

### 7.3. Kiểm thử Unit Tests

Dự án xây dựng 3 Unit Tests:

- Kiểm thử thuật toán FMM với câu mẫu `"học sinh học sinh học"`.
- Kiểm thử thuật toán BMM với cùng câu mẫu.
- Kiểm thử thuật toán Viterbi bằng ví dụ gồm 3 tiếng, trong đó kết quả được tính toán thủ công để đối chiếu.

Kết quả kiểm thử:

```text
Ran 3 tests in 0.000s

OK
```

Cả 3 Unit Tests đều thực hiện thành công.

### 7.4. Thực nghiệm với 3 lần chia dữ liệu

Tiến hành chia dữ liệu Train/Test theo tỷ lệ 80/20 với ba random seed khác nhau.

Kết quả F1-score:

| Random seed | FMM | BMM | HMM |
|---|---:|---:|---:|
| 42 | 0.857143 | 0.857143 | 0.825243 |
| 123 | 0.854772 | 0.854772 | 0.832487 |
| 2026 | 0.855019 | 0.855019 | 0.837838 |
| Trung bình | 0.8556 | 0.8556 | 0.8319 |

Qua ba lần thực nghiệm, FMM và BMM đều đạt F1-score trung bình là 0.8556, cao hơn HMM với kết quả 0.8319.

FMM và BMM có kết quả F1-score bằng nhau trong ba lần thực nghiệm. Tuy nhiên, điều này không có nghĩa hai thuật toán luôn tạo ra cùng kết quả phân đoạn.

Ví dụ, với câu `"học sinh học sinh học"` và từ điển kiểm thử gồm các từ `học`, `sinh`, `học_sinh`, `sinh_học`:

- FMM: `học_sinh học_sinh học`.
- BMM: `học sinh_học sinh_học`.

Ví dụ cho thấy cùng một câu đầu vào nhưng hai thuật toán có thể lựa chọn các ranh giới từ khác nhau.

## 8. Thực nghiệm với UD_Vietnamese-VTB - Tuần 5

### 8.1. Mục tiêu

Mở rộng dữ liệu thực nghiệm bằng bộ dữ liệu UD_Vietnamese-VTB, đánh giá FMM, BMM và HMM qua ba random seed, đồng thời phân tích các lỗi phân đoạn và thống kê những tiếng chưa xuất hiện trong dữ liệu huấn luyện.

### 8.2. Kết quả với ba random seed

Train và Dev được kết hợp, sau đó chia thành các tập huấn luyện và kiểm tra theo tỷ lệ 80/20 với ba random seed.

Kết quả F1-score:

| Random seed | FMM | BMM | HMM |
|---|---:|---:|---:|
| 42 | 0.9646 | 0.9643 | 0.9154 |
| 123 | 0.9657 | 0.9655 | 0.9189 |
| 2026 | 0.9653 | 0.9651 | 0.9142 |
| Trung bình | 0.9652 | 0.9650 | 0.9162 |

FMM và BMM đạt kết quả F1-score trung bình lần lượt là 0.9652 và 0.9650. HMM đạt 0.9162.

Trong bộ dữ liệu và thiết lập thực nghiệm này, FMM và BMM có kết quả F1-score cao hơn HMM.

### 8.3. Thống kê tiếng chưa xuất hiện

Khi đối chiếu tập Test chính thức với dữ liệu Train và Dev:

| Nội dung | Kết quả |
|---|---:|
| Tổng số lượt tiếng trong Test | 13.801 |
| Số lượt tiếng chưa xuất hiện trong Train + Dev | 298 |
| Số loại tiếng chưa xuất hiện | 232 |
| Tỷ lệ lượt tiếng chưa xuất hiện | 2,16% |

Trong đó, 298 là số lượt xuất hiện của các tiếng chưa có trong dữ liệu huấn luyện, còn 232 là số loại tiếng khác nhau.

### 8.4. Đánh giá trên tập Test chính thức

Tập Test chính thức gồm 793 câu, được giữ riêng và không sử dụng trong ba lần chia dữ liệu ở mục 8.2.

Kết quả đối chiếu chính xác toàn bộ câu dự đoán với câu tham chiếu:

| Thuật toán | Số câu dự đoán sai | Số câu khớp hoàn toàn |
|---|---:|---:|
| FMM | 445 | 348 |
| BMM | 441 | 352 |
| HMM | 641 | 152 |

Đây là kết quả so khớp toàn bộ câu, không phải chỉ số F1-score theo ranh giới từ. Vì vậy, không nên so sánh trực tiếp các số liệu này với bảng F1-score ở mục 8.2.

### 8.5. Phân tích lỗi

Dự án lưu các câu dự đoán sai của từng phương pháp thành các tệp CSV riêng để phục vụ phân tích:

- `fmm_errors.csv`: Các câu FMM dự đoán sai.
- `bmm_errors.csv`: Các câu BMM dự đoán sai.
- `hmm_errors.csv`: Các câu HMM dự đoán sai.

Các lỗi được xem xét theo những dạng chính:

- Tách một từ đúng thành nhiều từ nhỏ hơn (tách quá mức).
- Ghép nhiều từ đúng thành một từ (ghép quá mức).
- Vừa tách quá mức vừa ghép quá mức trong cùng một câu.

Việc phân tích lỗi giúp xác định những trường hợp các thuật toán còn gặp khó khăn và là cơ sở để đề xuất hướng cải thiện.

## 9. Thực nghiệm với Trie và HMM - Tuần 6

### 9.1. Mục tiêu

- Xây dựng cấu trúc Trie từ dữ liệu Train và Dev.
- Kết hợp Trie với mô hình HMM-Viterbi để hỗ trợ nhận diện từ nhiều tiếng.
- Thử nghiệm các trọng số Trie khác nhau trên tập Dev.
- So sánh kết quả HMM ban đầu và HMM-Trie trên tập Test.
- Phân tích 50 câu dự đoán sai để xác định các nguyên nhân chính.

### 9.2. Xây dựng Trie

Trie được xây dựng từ dữ liệu Train và Dev với các thông tin:

- Số mục từ: 5.909.
- Độ dài từ tối đa: 7 tiếng.

Trie hỗ trợ tra cứu các chuỗi tiếng có khả năng tạo thành từ nhiều tiếng. Thông tin từ Trie được sử dụng để bổ sung điểm thưởng cho trạng thái B trong mô hình HMM.

### 9.3. Lựa chọn trọng số trên tập Dev

Thử nghiệm các trọng số khác nhau:

| Trọng số | F1-score |
|---|---:|
| 0 | 0.7759 |
| 0.5 | 0.7771 |
| 1 | 0.7776 |
| 2 | 0.7778 |
| 5 | 0.7777 |
| 10 | 0.7778 |

Trọng số 2 được lựa chọn vì đạt F1-score cao nhất cùng với trọng số 10, nhưng có giá trị nhỏ hơn.

### 9.4. Kết quả đánh giá trên tập Test

| Mô hình | Precision | Recall | F1-score | Exact Match |
|---|---:|---:|---:|---:|
| FMM | 0.8792 | 0.9282 | 0.9030 | 0.4388 |
| BMM | 0.8808 | 0.9299 | 0.9047 | 0.4439 |
| HMM cũ | 0.7954 | 0.8215 | 0.8082 | 0.1917 |
| HMM-Trie | 0.7960 | 0.8237 | 0.8096 | 0.1917 |

HMM-Trie cải thiện F1-score từ 0.8082 lên 0.8096, tăng 0.0014. Mức cải thiện còn nhỏ nhưng cho thấy việc bổ sung thông tin từ Trie có tác động tích cực đến kết quả phân đoạn.

### 9.5. Phân tích 50 câu dự đoán sai

Một số nguyên nhân được ghi nhận:

| Nhóm lỗi | Số câu | Tỷ lệ |
|---|---:|---:|
| Có tiếng ngoài từ vựng (OOV) | 10 | 20% |
| Tên riêng | 10 | 20% |
| Từ láy | 5 | 10% |
| Số và dấu câu | 2 | 4% |

Các nhóm lỗi có thể trùng lặp, vì vậy tỷ lệ không cộng lại thành 100%.

Phân tích ranh giới từ:

- Thiếu ranh giới: 42 trường hợp.
- Thừa ranh giới: 83 trường hợp.

Kết quả cho thấy mô hình còn gặp khó khăn trong việc xác định chính xác ranh giới từ, đặc biệt với tên riêng, tiếng ngoài từ vựng và những trường hợp có nhiều cách phân đoạn.

**Lưu ý về thực nghiệm:** Trong quá trình thử nghiệm trước đó, em đã khảo sát trọng số trên tập Test. Vì vậy, tập Test chưa hoàn toàn độc lập với quá trình lựa chọn tham số.

### 9.6. Kết luận

Việc kết hợp Trie với HMM-Viterbi giúp cải thiện nhẹ F1-score. Tuy nhiên, mô hình vẫn còn hạn chế trong xử lý từ ngoài từ vựng, tên riêng và ranh giới từ. Đây là cơ sở để tiếp tục nghiên cứu các phương pháp kết hợp từ điển và mô hình ngôn ngữ.

## 10. Hướng dẫn chạy chương trình

### 10.1. Thực hiện trên Google Colab

1. Truy cập Google Colab: https://colab.research.google.com/
2. Tải notebook trong thư mục `notebooks/` lên Google Colab.
3. Đảm bảo dữ liệu được đặt đúng đường dẫn mà notebook sử dụng.
4. Chạy lần lượt các ô lệnh từ trên xuống dưới.
5. Theo dõi kết quả phân đoạn và đánh giá mô hình.

### 10.2. Kiểm thử các module Python

Tại thư mục gốc của dự án, chạy lệnh:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Lệnh trên thực hiện các Unit Tests trong thư mục `tests/`.

### 10.3. Chạy thực nghiệm

Tại thư mục gốc của dự án, chạy lệnh:

```bash
PYTHONPATH=src python experiments/run_experiments.py
```

Chương trình thực hiện thực nghiệm với ba random seed, đánh giá FMM, BMM và HMM, sau đó tính F1-score trung bình.

**Lưu ý:** Các lệnh trên là lệnh chạy từ môi trường Python có cấu trúc thư mục phù hợp. Khi chạy trong Google Colab, thêm dấu `!` trước lệnh shell.

## 11. Hạn chế

- Chất lượng kết quả phụ thuộc vào dữ liệu huấn luyện, cách xây dựng từ điển và cách gán nhãn.
- FMM và BMM phụ thuộc nhiều vào độ bao phủ của từ điển.
- HMM có thể gặp khó khăn với các tiếng chưa xuất hiện hoặc có tần suất thấp trong tập huấn luyện.
- Trie hiện được sử dụng dưới dạng heuristic bổ sung điểm thưởng, chưa phải phương pháp giải mã có ràng buộc từ điển hoàn toàn.
- Các phương pháp hiện tại chưa khai thác đầy đủ ngữ cảnh và đặc trưng ngôn ngữ phức tạp.
- Kết quả thực nghiệm có thể thay đổi tùy thuộc vào cách chia dữ liệu và phương pháp đánh giá.

## 12. Hướng phát triển

- Mở rộng và cải thiện chất lượng dữ liệu huấn luyện.
- Tiếp tục cải thiện cấu trúc Trie và cách kết hợp Trie với HMM.
- Cải thiện khả năng xử lý các tiếng chưa xuất hiện trong tập huấn luyện.
- Thử nghiệm các mô hình tách từ nâng cao hơn.
- Tiếp tục tối ưu hiệu năng và đánh giá mô hình trên các bộ dữ liệu lớn hơn.

## 13. Kết luận

Dự án đã xây dựng và thử nghiệm ba phương pháp tách từ tiếng Việt gồm FMM, BMM và HMM kết hợp Viterbi.

Qua các giai đoạn thực nghiệm, dự án đã từng bước cải thiện thuật toán, bổ sung dữ liệu, xây dựng Unit Tests, tối ưu tra cứu từ bằng Trie và đánh giá kết quả trên nhiều lần chia dữ liệu.

Kết quả trên UD_Vietnamese-VTB cho thấy FMM và BMM đạt F1-score trung bình cao hơn HMM trong thiết lập thực nghiệm hiện tại. Việc kết hợp Trie giúp cải thiện nhẹ kết quả HMM, tuy nhiên vẫn còn nhiều hạn chế cần tiếp tục nghiên cứu.

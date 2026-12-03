# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng cho baseline và cả ba vòng; cấu hình 50 epoch, imgsz 640, `freeze=23`, seed 19 (theo `results/roundN/metrics.json`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh (đoạn R04, R05, R06, mỗi đoạn 10 ảnh): car 83, truck 4, pedestrian 10, tổng 97 box. 28/30 ảnh có ít nhất một box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng gợi ý của `al.py init --seed 42`, giữ nguyên danh sách. 20 ảnh trải trên cả 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09: 3 ảnh mỗi đoạn; R10: 2 ảnh), các ảnh cùng đoạn cách nhau ≥ 3 giây. Lý do: phủ đa dạng bối cảnh khi model chưa có tín hiệu bất định, tránh khung gần trùng nhau.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không có, áp dụng đúng GUIDELINE.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.676 | 0.806 | 0.814 | 0.810 | 0.879 | 0.264 | 0.884 |
| round0 | 20 | 0.792 | 0.894 | 0.866 | 0.880 | 0.931 | 0.625 | 0.820 |
| round1 | 35 | 0.821 | 0.905 | 0.887 | 0.896 | 0.955 | 0.650 | 0.857 |
| round2 | 50 | 0.770 | 0.832 | 0.866 | 0.848 | 0.940 | 0.500 | 0.869 |

TP / FP / FN theo lớp (từ `metrics.json`):

| Model | car TP/FP/FN | truck TP/FP/FN | pedestrian TP/FP/FN |
|---|---|---|---|
| baseline | 69 / 6 / 14 | 3 / 12 / 1 | 7 / 1 / 3 |
| round0 | 75 / 5 / 8 | 3 / 5 / 1 | 6 / 0 / 4 |
| round1 | 77 / 5 / 6 | 3 / 3 / 1 | 6 / 1 / 4 |
| round2 | 76 / 11 / 7 | 2 / 4 / 2 | 6 / 2 / 4 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 4 / 3 / 7 / 9 (pre-label 72 box → 70 box) | d19_030 (0.958), d19_085 (0.936), d19_188 (0.934). Cảnh đông xe nhỏ, chồng nhau nên model lẫn car/truck |
| round2 | 15 / 15 | 32 / 5 / 1 / 6 / 5 (pre-label 43 box → 44 box) | d19_012 (0.769), d19_237 (0.632), d19_207 (0.623). Xe xa sát ngưỡng 16 px nên chủ yếu thêm/xóa box |

Đoạn ghi của ảnh model chọn: round1 R07 6, R08 4, R03 2, R01 1, R09 1, R10 1; round2 R03 5, R01 4, R08 3, R07 2, R09 1. Điểm bất định cao nhất giảm từ 0.958 (chọn sau round0) xuống 0.769 (chọn sau round1).

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 0.676 → 0.792 (round0) → 0.821 (round1) → 0.770 (round2). So với baseline, round2: car 0.879 → 0.940, truck 0.264 → 0.500, pedestrian 0.884 → 0.869. Round1 là vòng tốt nhất; round2 giảm 0.051 mAP50, chủ yếu do truck (0.650 → 0.500) và FP car tăng (5 → 11).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? truck cải thiện nhiều nhất so với baseline (+0.236 AP50, FP 12 → 4) nhưng vẫn kém nhất; test chỉ có 4 box truck nên 1 box đúng/sai đổi AP rất mạnh, và train chỉ có 6 box truck (round0 2, round1 3, round2 1). pedestrian chưa vượt baseline (recall 0.7 → 0.6). Giả thuyết: truck hiếm và dễ lẫn với car (pickup, SUV lớn), nên model thiên về `car`; pedestrian nhỏ, hay bị che, train ít box nên fine-tune chưa giúp được, còn baseline COCO vốn đã mạnh với lớp người.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Bỏ sót (round2, FN = 13): d19_272 (R04), truck cao 74 px không được nhận là truck, model đoán `car` 0.31 trên cùng vị trí. Nhận nhầm (round2, FP = 17): d19_084 (R05), box `truck` 0.63 ở mép trái [1, 55, 106, 220] không khớp nhãn nào. Giả thuyết: d19_272 bị bỏ sót vì truck này nhìn giống xe con lớn và train có quá ít mẫu truck nên điểm truck thấp hơn car. d19_084 nhận nhầm vì xe bị cắt ở mép ảnh, chỉ thấy một phần thân to nên model đoán truck mà nhãn không có box (hoặc là lớp khác).
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi; model dồn vào các đoạn lớn (round1: R07 6/15; round2: R03 5/15) và gần như bỏ qua R02, R10. Ảnh model chọn thường đông xe, xe chồng lên nhau, có nhiều xe xa và nhỏ hoặc vùng bóng râm, tức là những cảnh khó; ảnh vòng 0 đa dạng hơn nhưng nhiều cảnh dễ. Vì vậy ảnh model chọn tốn công sửa nhãn hơn nhưng dạy model đúng chỗ nó yếu.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test lấy từ R04, R05, R06, cả ba đoạn này không có trong pool, nên kết quả đo khả năng tổng quát sang đoạn ghi mới. Truck chỉ có 4 box và pedestrian 10 box, nên chênh lệch AP giữa các vòng (ví dụ truck 0.650 → 0.500 = 1 box) nằm trong mức nhiễu. Suy ra: chỉ nên kết luận xu hướng chung (fine-tune tốt hơn baseline, car cải thiện rõ); không nên kết luận round2 tệ hơn round1 hay so sánh AP truck/pedestrian giữa các vòng khi chưa có bộ test lớn hơn.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng sau round2 (đã train và đo); model đã chọn 15 ảnh cho round3 (`selections/round3.txt`) nhưng không làm vì vòng 3 tự chọn. Nếu có thêm hai giờ: gán nhãn và train round3, chủ động bổ sung ảnh có truck và pedestrian, chạy lại với vài seed để xem mức dao động của mAP50, và kiểm tra lại các box FP car tăng ở round2.

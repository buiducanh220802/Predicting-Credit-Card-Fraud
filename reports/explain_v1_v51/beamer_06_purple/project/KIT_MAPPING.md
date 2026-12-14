# Đối chiếu từng slide với 06_presentation_kit

Deck có đúng 15 frame. Trang 1 tích hợp câu hỏi nghiên cứu vào bố cục bìa của mẫu.
Các script nói 10/5 phút, 30 câu hỏi và 8 điều tránh khẳng định giữ nguyên trong `notes/06_presentation_kit.md`.

| Slide | Nhãn frame | Dàn ý gốc | Hình/biểu đồ cần có | Giây dự kiến |
|---|---|---|---|---|
| 1 | `kit01` | Câu hỏi nghiên cứu: xếp hạng giao dịch có nguy cơ gian lận | Sơ đồ giao dịch → điểm rủi ro | 25 |
| 2 | `kit02` | Dữ liệu mất cân bằng | Train/test, số nhãn dương/âm | 35 |
| 3 | `kit03` | ROC-AUC đo thứ tự, chưa đo chất lượng xác suất | Ví dụ cặp dương/âm của [01](01_overview.md) | 35 |
| 4 | `kit04` | Luồng có bằng chứng: V1 → V3 → V5.1 | Mermaid của [01](01_overview.md) | 45 |
| 5 | `kit05` | V1: mô hình đơn giản và phối thứ hạng | GLM + LightGBM + XGBoost → rank blend | 40 |
| 6 | `kit06` | Tạo đặc trưng đúng phạm vi fit | Train fold → encoder → validation | 45 |
| 7 | `kit07` | V3: mở rộng bank, GLM cung cấp nền | GLM → offset → residual trees | 40 |
| 8 | `kit08` | OOF và học cách phối | Base OOF → standardized logits → simplex meta | 45 |
| 9 | `kit09` | Những thành viên giống và khác nhau | `02_v3_weights.png`, `03_v3_oof_correlation.png` | 45 |
| 10 | `kit10` | V1 → V3 đã đo được gì? | `04_v1_v3_folds.png` | 45 |
| 11 | `kit11` | V5.1 thay cách train cho test | OOF V3 giữ lại; full-train model tạo test mới | 40 |
| 12 | `kit12` | Fixed rounds và calibration | Bảng median pilot × multiplier; đường sigmoid | 45 |
| 13 | `kit13` | Kết quả cuối và giới hạn kết luận | `01_cv_public.png` | 40 |
| 14 | `kit14` | Điều gì đã thử mà chưa thành công? | V4 ablation và V6 stability gate từ [05](05_limitations_and_future.md) | 40 |
| 15 | `kit15` | Điều đã học và hướng kiểm chứng tiếp | Ba kết luận + một bước thực nghiệm | 35 |

Các biểu đồ native dùng cùng dữ liệu với PNG trong kit để giữ chữ rõ ở cỡ trình chiếu.
Slide 9 hiển thị cả trọng số và tương quan. Slide 10 có fold AUC cùng OOF/public V1/V3.
Slide 12 có bảng rounds và đường sigmoid. Slide 13 tách OOF/public và để thiếu OOF riêng V5.1.

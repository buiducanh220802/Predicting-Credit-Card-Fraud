# Ghi chú thuyết trình

Phần chính có 15 trang, tính cả bìa. Thời gian khoảng 10 phút là phân bổ để tập nói,
không phải thời lượng đã được đo. Có thể mở phụ lục khi trả lời câu hỏi.

| Slide | Thời gian tập gợi ý | Lời dẫn hoặc điều cần giải thích thêm |
|---|---|---|
| 1 | 25 giây | Đặt câu hỏi: làm thế nào xếp giao dịch gian lận lên trước khi nhãn dương ít? Giới thiệu luồng có artifact xác minh. |
| 2 | 35 giây | Nhãn dương hiếm làm accuracy khó đánh giá đúng năng lực xếp hạng. Kiểm ID/missing chỉ xác nhận các thuộc tính đã nêu. |
| 3 | 35 giây | Chỉ vào cặp dương 0,3 và âm 0,4 để minh họa một cặp sai. AUC chưa đo tính đúng của xác suất. |
| 4 | 45 giây | Giải thích vì sao V3 lại nằm trong archive V2. NB37 là hệ khác, không được đặt giữa V3 và V5.1. |
| 5 | 40 giây | GLM có spline/encoding nên có thể biểu diễn quan hệ cong theo biến gốc. Rank blend phối thứ hạng. |
| 6 | 45 giây | Từ một số tiền tạo nhiều cách nhóm. Feature có thể là TE của một key hoặc tần suất, không chỉ raw value. |
| 7 | 40 giây | Phân biệt độc lập và offset. B5 chia sẻ fit với B6, A3 cung cấp nền cho một số cây. |
| 8 | 45 giây | Meta học từ score của base. OOF base giúp đưa đầu ra ngoài fit cho meta nhưng chưa chứng nhận nesting toàn pipeline. |
| 9 | 45 giây | Weight thấp không đồng nghĩa bỏ được model. Muốn đo đóng góp riêng cần ablation đúng phạm vi. |
| 10 | 45 giây | Độ lớn gain khác nhau giữa folds. Pooled AUC và mean fold AUC có ý nghĩa khác nhau. |
| 11 | 40 giây | Nhấn mạnh hai luồng: giữ OOF cũ học meta, thay test bằng full fit mới. |
| 12 | 45 giây | Pilot chọn số vòng vì lần cuối dùng toàn train. Calibration slope dương bảo toàn thứ hạng. |
| 13 | 40 giây | Public V5.1 tăng có nguồn, còn ô OOF riêng thiếu có chủ ý. Không tự điền private từ ảnh thiếu header. |
| 14 | 40 giây | V4 giảm trong các cấu hình đã thử. V6 pooled tăng nhưng chưa vượt tiêu chí stability. |
| 15 | 35 giây | Đề xuất ưu tiên kiểm policy ngoài toàn bộ fit và hoàn thiện contract export. Đây là hướng tiếp, chưa phải gain mới. |

## Nói trong khoảng 5 phút

Giữ các trang 1, 2, 3, 4, 5, 7, 8, 11, 13 và 15. Khi thuyết trình từ PDF, có thể nhảy
trang bằng số. Tập theo mạch sau:

“Dự án xếp hạng giao dịch theo nguy cơ gian lận. Nhãn dương ít nên dùng ROC-AUC để nhìn
khả năng đưa giao dịch gian lận lên trước. AUC hỏi về thứ tự, còn calibration hỏi về thang
xác suất. Public và private dùng các phần nhãn test ẩn khác nhau.

Luồng chuẩn bắt đầu từ V1 với GLM, LightGBM và XGBoost, phối thứ hạng. V3 mở rộng feature,
thêm CatBoost và các cây học correction trên nền GLM. Research V3 được archive dưới tên
release V2, đã kiểm bằng source và artifact.

V3 tạo OOF cho các thành viên rồi học một tầng meta. Meta nhìn score của các model con,
khác base nhìn feature giao dịch. Bộ phối dùng trọng số simplex trên logit chuẩn hóa và có
Platt calibration sau đó. Các thành viên có thông tin chồng nhau nên số thành viên không
phải số nguồn lỗi độc lập.

V5.1 giữ bộ thành viên và OOF V3 để học cách phối, nhưng train lại trên toàn train để có
score test mới. Policy số vòng lấy từ pilot. Public tăng trong kết quả đã ghi, còn OOF riêng
đánh giá toàn policy chưa có. Em không dùng OOF V3 để nhận full refit đã được xác nhận bằng
validation độc lập.

Điều em rút ra là phải gắn từng kết quả với đúng artifact và phạm vi đánh giá. Hướng tiếp
theo là kiểm toàn recipe trên nhãn giữ ngoài mọi bước học, cùng bước export đủ ID/fold/hash
để việc tái lập kiểm được.”

Các số khi nói lấy trực tiếp từ slide, nguồn trong `SOURCES.md`. Không đọc đoạn lời nói như
một tuyên bố đã tái huấn luyện toàn bộ hệ thống trong lượt làm slide.

## Tra phụ lục khi trả lời

- “Số mức categorical” là số loại giá trị khác nhau trong cột, xem phụ lục A và nguồn S04.
- “Key” là cách nhóm, “feature” là cột đầu vào; lead2 còn giữ độ dài phần nguyên.
- TE học thêm từ nhãn, frequency đếm X. Smoothing kéo nhóm ít mẫu về prior.
- ES là early stopping, patience là số vòng chờ, best iteration có thể trước thời điểm dừng.
- Meta học cách phối prediction. Calibration đổi thang của score sau phối.
- Với full refit, test score mới không tự tạo OOF mới cho train.

Nguồn chi tiết đã ghi trong `\speak` của từng frame và `SOURCES.md`.

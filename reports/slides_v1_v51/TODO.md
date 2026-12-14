# Danh sách TODO: Số liệu thiếu & Mâu thuẫn cần lưu ý

Tệp này ghi nhận trung thực toàn bộ số liệu còn thiếu (`[THIẾU SỐ LIỆU]`) và các mâu thuẫn đã đối chiếu trong repo. Không tự điền số suy đoán lên slide.

## 1. Số liệu còn thiếu (`[THIẾU SỐ LIỆU]`)

1. **Private LB chính thức của V1, V3 (`V2`) và V5.1:**
   - Không có trong `V1_README_original.md`, `V3_README_archived_as_V2_original.md` hay `V5.1.zip`.
   - Ảnh chụp lịch sử của `submission_v5_full_refit.csv` có hai con số `0,94843` và `0,95123` nhưng **thiếu tiêu đề cột**, nên giữ trạng thái `[THIẾU SỐ LIỆU]` cho Private LB trên slide và Phụ lục A3.
2. **OOF riêng đánh giá toàn chính sách full refit của V5.1:**
   - `V5_01_Full_Refit.ipynb` (cell 12) giữ nguyên `bank[m][0]` (OOF của V3 5-fold) để học bộ trộn; không có phép đo outer-nested riêng cho `pilot × 1,10 + 100% refit`. Tuyệt đối không gán `0,9510771` của V3 làm OOF V5.1.
3. **Matched OOF của Mốc B (`80% GM + 20% V5.1`):**
   - `AGENTS.md` xác nhận `V7.3` (`0,95129101` vs `0,95127991`) là stack 10-fold của Grandmaster, không phải OOF của Mốc B.
4. **Tỷ lệ chia Public / Private LB chính thức của cuộc thi S6E11:**
   - Không tìm thấy tài liệu quy định tỷ lệ tách test trong repo đã đọc.
5. **ZIP output gốc của nhánh phụ `V5.3–V5.6`:**
   - Chỉ có số liệu trích từ tài liệu tổng hợp ngoài workspace (`Bao_cao_tom_tat_V5_1_den_V5_6_S6E11.md`), thiếu ZIP kiểm chứng trong `version/Submit_V5/Output/`.
6. **Hệ số `mu/sd/w` từng meta-fold và fitted objects của lần chạy V5.1:**
   - `V5.1.zip` chỉ lưu các mảng dự đoán NPZ và metadata (`refit.json`, `rounds_5fold.csv`, `rounds_full.json`), không lưu model/encoder đã fit để suy luận giao dịch mới.
7. **Thông tin trang bìa (`% TODO` trong `sections/01_cover_overview.tex`):**
   - Tên môn học (`Các vấn đề hiện đại trong KHMT`), trường/năm, tên đầy đủ các thành viên, MSSV, vai trò và tỷ lệ phần trăm đóng góp trong bảng trang bìa Slide 1.

## 2. Mâu thuẫn & Điểm cần lưu ý đã kiểm toán (đã đưa vào Phụ lục A2)

1. **`V3 research` vs nhãn phát hành `V2` vs `GLM/*v2*/*v3*`:**
   - `research_v3/submission_v3.csv` trùng nguyên byte với `final_release/V2/submission.csv` (`SHA-256: 2cfae2ca...`). Trong khi đó, `GLM/S6E11_GM_V2_Audit.ipynb` và `GLM/S6E11_EDA_Research_v3.ipynb` là hệ nghiên cứu khác hoàn toàn.
2. **Ranh giới với các nhánh đạt điểm cao hơn ngoài luồng:**
   - `Grandmaster A` (`0,95154`), `Mốc B` (`0,95162`), `NB11-D` (`0,95195`), `Champion Layer-2 / 95.237` (AtomicV2 TripleSmooth) và `Champion68 + M` (`NB37`, `0,94893` Private / `0,95240` Public) là các kiến trúc khác, không phải bản kế tiếp trực tiếp trên đường `V1 → V3 → V5.1`.
3. **Mâu thuẫn mô tả `V5.6`:**
   - `reports/experiment_history.md` mô tả bỏ 10% ES holdout để train `100%` outer train, nhưng `version/Submit_V5/Notebooks/V5_06_Fixed_Rounds.ipynb` cell 0 ghi cả control và candidate dùng cùng `90%` outer train.
4. **Sai lệch p-value `V6 residual_std`:**
   - `v6.zip::s6e11_v6/run_k6_csins/screening.csv` ghi `p_delong = 0,4304316`, khác con số `0,506` trong `reports/experiment_history.md`.
5. **Khác biệt số cột GLM `A3/A4` giữa FULL và smoke:**
   - Metadata FULL V3 (`A3_GLM_Bag5_meta.json`, `A4_GLM_Lead2Slim_Bag5_meta.json`) ghi `209/248` cột, còn subset smoke suy ra `208/247` cột do số mức OHE quan sát khác nhau.
6. **`submission_v3_fold_average.csv` trong `V5.1.zip` vs V3 gốc:**
   - Khác SHA-256 nhưng chênh lệch xác suất tối đa trên 299.984 ID chỉ `1,443e-15` (MAE `1,592e-17`) — tương đương số học.
7. **Đường chạy scratch V3 → V5.1 thiếu bước export bank:**
   - Notebook V3 phát hành (cell 21) chỉ xuất CSV, chưa tự đóng gói 21 artifact bank mà `V5_01_Full_Refit.ipynb` (cell 5) yêu cầu.
8. **Diễn đạt Markdown vượt quá bằng chứng code:**
   - Chưa có nguồn xác minh generator gốc `CTGAN`; V1 gọi "Natural Cubic Spline" nhưng code gọi `SplineTransformer`, và spline V1 fit trên `train+test` trước outer CV.

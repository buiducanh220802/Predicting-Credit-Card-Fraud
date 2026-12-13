# Đọc trước: từ V1 đến V5.1

Mục lục: [Một trang cần nhớ](#one) · [Bài toán và metric](#task) · [Hành trình](#journey) · [Đọc bộ tài liệu](#read).

<a id="one"></a>
## Một trang cần nhớ

**[Sự thật từ repo]** Dự án dự đoán rủi ro gian lận từng giao dịch, dùng ROC-AUC (diện tích dưới
đường ROC, đo khả năng xếp hạng dương cao hơn âm) làm metric, tức thước đo đánh giá chính.
Luồng cần thuyết trình là **Frozen V1 → V3 research → V5.1 full refit**; tên V2 trong release
archive chỉ là tên đóng gói của V3. NB37 thuộc nhánh C68/M khác. (Nguồn:
`reports/V1_V3_V51_Canonical_Flow_20261213.md`, §§1–7; [bản đồ](00_version_map.md), §§2,5.3.)

**[Sự thật từ repo]** Hành trình trong mười dòng dưới đây diễn đạt lại nguồn; dòng mô tả phương
pháp không có nghĩa tất cả các bước đã được xác nhận tăng điểm độc lập:

1. Train có **699.960** giao dịch và **11.689** positive; test có **299.984** dòng. (Nguồn: `data/train.csv`, `data/test.csv`; [_evidence/full/facts.json](_evidence/full/facts.json), `data_profiles`.)
2. V1 học GLM (ở đây là hồi quy logistic), LightGBM và XGBoost (hai thư viện boosting cây) từ biến gốc, khóa chữ số và thống kê nhóm theo nhãn. (Nguồn: `outputs/v3_to_v51_lineage_20261213/sources/V1_Frozen_original.ipynb`, cells6,12,14,16.)
3. V1 phối rank (thứ hạng) **45% GLM +35% XGB +20% LGB**, đạt OOF (dự đoán ngoài fold fit base) legacy **0,95089886**. (Nguồn: cùng notebook cell20; `V1_README_original.md`, §2.)
4. Phân tích lỗi V1 gợi ra khoảng trống ở spline, khóa chữ số và tương tác. (Nguồn: `V3_RESEARCH_STATE_original.md`, Completed Diagnostics, trong thư mục nguồn trên.)
5. V3 thêm GLM mở rộng, cây offset và CatBoost; khóa **10** thành viên. (Nguồn: `V3_Research_archived_as_V2_original.ipynb`, cells9–17; `v3_manifest_original.json`, `members`.)
6. V3 chuyển sang chuẩn hóa logit (log-odds) và simplex weights (trọng số không âm tổng bằng một), đạt OOF legacy **0,95107708**. (Nguồn: cùng notebook cell17; cùng manifest `final_oof_auc`.)
7. Public được ghi cho V1/V3 là **0,95069/0,95092**. (Nguồn: `V1_README_original.md` và `V3_README_archived_as_V2_original.md`, §2.)
8. V5.1 giữ OOF V3 để học meta (tầng phối từ score), chọn số vòng và fit lại base models (mô hình tầng đầu) trên toàn train. (Nguồn: `references/V5_01_Full_Refit.ipynb`, cells5,11,12.)
9. Public V5.1 được ghi là **0,95123**; không có OOF riêng xác nhận policy full refit. (Nguồn: `version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb`, cell0; V5.1 cell12.)
10. Feature/cross-fitting quan trọng, nhưng nhiều tầng CV và selection vẫn để lại giới hạn đánh giá. (Nguồn: [hạn chế](05_limitations_and_future.md), mục phạm vi validation; [mâu thuẫn](08_inconsistencies_and_gaps.md).)

**[Kiến thức nền]** Năm điều nên nhớ khi trình bày: điểm xếp hạng khác xác suất; OOF của một
base model khác validation cả hệ; số model khác số nguồn lỗi độc lập; full refit cần được
đánh giá như một policy riêng; một gain public không tự chứng minh gain private.

<a id="task"></a>
## Bài toán và ROC-AUC qua ví dụ

**[Kiến thức nền]** Hãy hình dung đội điều tra chỉ xem được một phần giao dịch mỗi ngày. Mô hình
xếp các giao dịch đáng ngờ lên trước; ngưỡng chặn hoặc ngân sách điều tra là quyết định khác.
ROC-AUC có thể hiểu là xác suất một positive lấy ngẫu nhiên được xếp cao hơn một negative,
tính nửa điểm khi bằng nhau.

**[Kiến thức nền]** Ví dụ tự tạo để hiểu metric, không phải dữ liệu repo: hai positive có score
0,8 và 0,3; hai negative có score 0,4 và 0,1. Có bốn cặp positive-negative; ba cặp xếp đúng,
nên AUC=3/4=0,75. Nó không nói 75% gian lận được phát hiện ở ngưỡng 0,5. Average Precision
(AP) và recall tại top-k trả lời những câu hỏi khác; không hoán đổi chúng với ROC-AUC.

**[Kiến thức nền]** Public leaderboard dùng một phần test giữ kín nhãn; private dùng phần còn
lại để đánh giá cuối. Tỷ lệ chia public/private cụ thể của cuộc thi: **⚠️ KHÔNG TÌM THẤY nguồn
quy tắc chính thức trong repo đã đọc**, nên không khẳng định tỷ lệ. Kiểm tra trang evaluation
hoặc competition rules khi cần. Dò nhiều cấu hình bằng public score biến public thành tập
tuning; điểm tốt nhất có thể phản ánh may mắn chọn mẫu.

**[Sự thật từ repo]** Biểu đồ tách CV và public thành hai panel, để trống OOF riêng V5.1.
Các số CV là historical OOF, các public là số được ghi trong nguồn; không phải metric mới
huấn luyện lại. (Nguồn: [_evidence/full/facts.json](_evidence/full/facts.json), `V3_summary`,
`public_score_sources`; [script tái lập](figures/make_figures.py).)

![CV legacy và public đã ghi](figures/01_cv_public.png)

<a id="journey"></a>
## Những hạn chế đã dẫn tới thử thay đổi

**[Sự thật từ repo]** Mũi tên dưới nêu mục tiêu thiết kế, không khẳng định từng cơ chế gây ra
gain. Nguồn của đối ứng: `V3_RESEARCH_STATE_original.md`, Diagnostics/Technical Decisions;
`references/V5_01_Full_Refit.ipynb`, cells0,11,12.

```mermaid
flowchart TD
    V1["V1: rank blend của GLM, LGB, XGB"] -->|"Audit thấy tín hiệu còn dư; thử spline/key/offset và học bộ trộn"| V3["V3 research, release gọi V2"]
    V3 -->|"Các fit CV dùng tập con; thử policy tận dụng toàn train và khóa số vòng"| V51["V5.1 full refit"]
    V3 -->|"Thử thay riêng thành viên; không qua gate đã ghi"| V4["Nhánh phụ V4"]
    V51 --> OPEN["Chưa có OOF riêng của policy full refit"]
```

**[Suy luận]** Sợi dây kể chuyện tốt là “đổi cách biểu diễn → phối các sai số → tận dụng dữ
liệu fit cuối”. Nó giúp người nghe hiểu quyết định, nhưng vẫn cần nói rằng V1→V3 đổi nhiều
thành phần cùng lúc: không thể chia gain cuối thành phần đóng góp nhân quả của từng thay đổi.

<a id="read"></a>
## Cách học và dùng bộ tài liệu

Đọc [dữ liệu](02_data.md) trước [mô hình](03_models.md), rồi theo [từng phiên bản](04_version_by_version.md).
Dùng [hạn chế](05_limitations_and_future.md) để tập nói điều mình chưa biết;
[bộ thuyết trình](06_presentation_kit.md) để luyện nói; [từ điển](07_glossary.md) để ôn nhanh.
[Khoảng trống](08_inconsistencies_and_gaps.md) và [kiểm chứng](99_verification_log.md) là nơi tra nguồn
khi gặp câu hỏi khó. [Bản đồ gốc](00_version_map.md) được giữ nguyên như record của Bước 1;
các phát hiện mới được bổ sung vào file 08, không sửa ngầm bản đồ đã duyệt.

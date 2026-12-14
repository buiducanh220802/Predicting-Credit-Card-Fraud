# Hạn chế, các hướng đã thử và việc còn cần kiểm chứng

Mục lục: [Giới hạn V5.1](#limits) · [Các thử nghiệm không qua cổng](#failed) ·
[Hướng tiếp](#future) · [Cách trả lời trung thực](#answer).

Đọc sau [từng phiên bản](04_version_by_version.md); tra [mâu thuẫn](08_inconsistencies_and_gaps.md)
và [verification log](99_verification_log.md). Gate/cổng là điều kiện đặt trước để giữ ứng viên;
không qua gate không đồng nghĩa chứng minh ý tưởng đó không thể có ích ở mọi cấu hình.

<a id="limits"></a>
## Giới hạn quan sát được của V5.1

**[Sự thật từ repo]** Những giới hạn trong bảng được gắn với hành vi source/artifact. Nguồn:
`references/V5_01_Full_Refit.ipynb`, cells5,10–12; `V5.1.zip::s6e11_v5/full/refit/rounds_5fold.csv`;
`reports/V1_V3_V51_Canonical_Flow_20261213.md`, §§7,9–10.

| Vấn đề | Dấu hiệu quan sát được | Có thể nói | Chưa thể nói |
|---|---|---|---|
| Không có OOF riêng full policy | OOF trong changed vẫn là bank V3 | Đã thử refit và public tốt hơn | Policy full refit chắc chắn tốt hơn trên private |
| Phụ thuộc file trung gian | Cần research_v3 bank/margins/manifest | Input contract cụ thể, có thể kiểm SHA | Chỉ cần một submission cũ là tái tạo được mô hình |
| Khó raw scratch liền mạch | V3 export CSV, không export đầy đủ bank mới | Cần bước đóng gói checkpoint | Cứ Run All hai notebook nguyên trạng là đủ |
| Meta CV→full | Chuẩn hóa/calibration học từ V3 CV, áp full-test | Có thay nguồn phân phối score | Thang hoàn toàn tương đương vì architecture giống |
| Rounds nhạy fold | Pilot C2/D2 chênh mạnh | Median giảm phụ thuộc outlier pilot | Multiplier đã tối ưu hoặc gây private gap |
| Nhiều cột phụ thuộc nhau | B5 lấy lại seed B6; shared GLM/TE | 10 thành viên có thông tin chồng nhau | 10 nguồn sai số độc lập |
| Artifact thiếu fitted objects | ZIP giữ NPZ prediction và CSV | Có thể kiểm lại prediction lịch sử | Có thể dùng ZIP ấy predict giao dịch mới bất kỳ |

**[Sự thật từ repo]** Public V3→V5.1 **0,95092→0,95123** là ghi nhận có nguồn; ảnh có số
**0,94843** nhưng thiếu tiêu đề cột. Không có cặp private V3/V5.1 được xác minh để kết luận
full refit gây shake-up. (Nguồn: V6 notebook cell0; `reports/V51_Model_Analysis_20261212.md`,
phần kết quả.) **[Suy luận]** Overfit public là nguy cơ phương pháp khi xem nhiều kết quả,
không phải chẩn đoán đã chứng minh cho bài nộp này.

**[Sự thật từ repo]** Notebook V1 ghi “zero leakage/verified” ở nhiều nơi nhưng code cache
chỉ length, spline fit toàn X; V3 meta dùng bank cố định và chọn rule trên OOF. (Nguồn:
V1 cells6,12; V3 cell17.) **[Kiến thức nền]** Bằng chứng về scope, checksum và thuật toán
khác với bằng chứng về independence của toàn bộ quá trình nghiên cứu.

<a id="failed"></a>
## Các hướng đã thử: không kể thất bại thành chiến thắng

**[Sự thật từ repo]** Bảng sau giữ đúng baseline và loại nguồn. Các số V5.3–V5.6 chỉ có
trong báo cáo tổng hợp ngoài workspace, không ngang mức tin cậy với ZIP gốc đã kiểm.

| Hướng | Before → after hoặc dấu hiệu | Quyết định và nguồn |
|---|---|---|
| V4.1 bỏ lead2 B2 | V3 ensemble **0,95107708→0,95106075** | Không qua cổng; không cắt cả nhóm chỉ vì một vài feature có vẻ nhiễu. Nguồn: `V4.1.zip::full/V4.1/V4.1_screen.json` |
| V4.2 amount TE phân cấp | **0,95107708→0,95107043** | Không qua cổng. Nguồn: `V4.2.zip::full/V4.2/V4.2_screen.json` |
| V4.3 thêm merchant×channel vào A4 | **0,95107708→0,95107039** | Không qua cổng; feature có nghĩa nghiệp vụ chưa đảm bảo thông tin mới. Nguồn: `V4.3.zip::full/V4.3/V4.3_screen.json` |
| V4.4 đổi offset A3→A4 | **0,95107708→0,95105158** | Không qua cổng; một GLM tốt hơn độc lập chưa chắc là offset tốt hơn. Nguồn: `V4.4.zip::full/V4.4/V4.4_screen.json` |
| V5.2 scan interaction | Giữ **0,95107708**, không fold nào qua tiêu chí chọn cặp | Không có improvement đo được. Nguồn: `V5.2.zip::s6e11_v5/full/residual/pair_screen.json` |
| V5.3 thêm dữ liệu ngoài cho B2 | Báo cáo ensemble **0,95104797** | Không qua cổng theo báo cáo; thiếu ZIP gốc. Nguồn: Downloads/Bao_cao_tom_tat_V5_1_den_V5_6_S6E11.md, bảng V5.3 |
| V5.4 ranking | Báo cáo XGB **0,95105515**, LGB **0,95107486** | Không qua cổng; chưa dùng để kết luận mọi ranking loss kém. Nguồn: cùng báo cáo, bảng V5.4 |
| V5.5 ExtraTrees/EBM | Báo cáo ExtraTrees ensemble **0,95106563**; EBM thiếu Interpret | Một nhánh giảm, một nhánh chưa chạy; không gộp thành “EBM đã thất bại”. Nguồn: cùng báo cáo V5.5 |
| V5.6 fixed rounds | Báo cáo C2/B6/D2 ensemble **0,95106908/0,95107270/0,95107258** | Đều không qua cổng; current source nói cùng90% outer train, khác mô tả lịch sử. Nguồn: cùng báo cáo V5.6; notebook V5.6 cell0 |
| V6 EBM+Digit | V3 **0,95107708→0,95110325**, chỉ **3/5** folds thắng | Pooled tăng nhưng không qua stability gate. Nguồn: `v6.zip::s6e11_v6/run_k6_csins/screening.csv`, simplex_EBM_Digit |
| V7.3 inner3→5 | Stack **0,95129101→0,95127991**, inner5 thắng **2/10** | Không lặp cùng hypothesis; đây là GM10-fold, không V3 OOF/B OOF. Nguồn: AGENTS và V7.3 comparison_summary/paired_comparison |
| NB12 density/OptMeta | Các public ghi **0,95193/0,95187/0,95183**, anchor **0,95195** | OOF/tuning đẹp không tự chuyển thành public tốt; không đưa nhánh này vào V5.1. Nguồn: experiment_history, hàng NB12 |
| NB35 full-refit-only của C61 | Public **0,95158→0,95167**, private **0,94861→0,94858** | Không thay C61; là hệ khác, không là private test V5.1. Nguồn: reports/36_NB35_FULL_Decision_20261207.txt |
| NB40–43 sửa pillar M | Các primary/secondary có mixed/negative results, không qua gate | Không cộng các hiệu ứng thành một model tổng hợp. Nguồn: reports/53,58,63 tương ứng trong bản đồ |

**[Kiến thức nền]** Một thành viên có AUC thấp hơn có thể giúp blend nếu lỗi bổ sung. Ngược
lại, AUC thành viên tăng vẫn có thể làm ensemble kém nếu mất diversity hoặc đổi thang.
**[Suy luận]** Đây là lý do nên đo đúng vị trí sử dụng thay vì chỉ chọn mô hình đơn cao nhất.

<a id="future"></a>
## Hướng tiếp gắn với một câu hỏi kiểm chứng

Những đề xuất dưới đây là **[Suy luận]**, chưa được thực hiện hoặc hứa có gain. Chúng không
thay các mốc A/B hay mở một thí nghiệm huấn luyện trong lượt viết tài liệu.

| Hạn chế cụ thể | Một hướng có thể thử | Đối chứng và dữ liệu để bác bỏ |
|---|---|---|
| Policy full refit chưa có validation thích hợp | Khóa một recipe rồi đánh giá end-to-end trong outer-held | Cùng IDs/folds/seeds; dựng lại mọi supervised transform/meta trong outer train; nếu paired gain không ổn định thì không promote |
| Artifact contract thiếu export | Viết bước export bank có ID/fold/schema/version/checksum và thử restore | So đúng vector qua serialization, deliberately reject ID/fold sai; đây là technical reproduction, không AUC gain |
| CV→full score shift | Đăng ký cách kiểm calibration/scale trên query chưa dùng train | Cùng query, AUC/logloss/Brier; không tuning chỉ bằng mean test |
| Rounds heuristic | Chỉ thử một policy rounds khác có giả thuyết trước | Paired comparison trong nested protocol; không quét public nhiều multiplier |
| Chi phí và redundancy | Ablation một nhóm có nguồn tương quan cao | Cùng outer-held; đo delta AUC, stability và runtime; không bỏ A3 chỉ vì direct weight thấp |
| Giá trị hiếm/shift | Kiểm score/error theo support và nhóm, nếu có nhãn validation | Nhóm được định nghĩa từ train/reference scope; không dùng test labels giả hoặc phân khúc chọn sau khi xem score |

**[Kiến thức nền]** CI trên fitted prediction chủ yếu đo bất định do lấy mẫu từ prediction ấy;
không bao gồm mọi lựa chọn feature, seed, thử nhiều lần và thay môi trường. Một public delta
không có nhãn từng hàng chưa đủ để tự tính significance paired.

<a id="answer"></a>
## Cách nói khi chưa chắc

“Chúng tôi quan sát được public tăng sau policy full refit; hiện chưa có OOF tương ứng để
xác nhận gain của toàn policy.” Đây là phát biểu đúng phạm vi của V5.1. Nếu được hỏi về
nhánh ngoài, chỉ rõ [bản đồ](00_version_map.md) và source/output nào hiện diện, thay vì nhận
tất cả notebook là các bước cải tiến thành công. Tập trả lời với [presentation kit](06_presentation_kit.md).

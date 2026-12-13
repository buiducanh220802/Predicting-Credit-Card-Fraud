# Đọc trước: câu chuyện phát triển dự án

Ngày viết: 12/12/2026. Mục tiêu của file này là giúp bạn hiểu và kể lại hành trình. Các bảng tham số và danh sách từng notebook nằm trong tài liệu tra cứu; hãy đọc chúng sau khi nắm câu chuyện dưới đây.

## Trang đầu: bạn đang kể câu chuyện gì?

**Bài toán xuyên suốt:** từ thông tin một giao dịch, tạo điểm để giao dịch gian lận được xếp cao hơn giao dịch hợp lệ. Điểm đánh giá ROC-AUC đo khả năng xếp hạng ấy; nó không phải phần trăm giao dịch được phân loại đúng. (Nguồn: [Grandmaster](../../references/S6E11_Grandmaster.ipynb), cell 0; [NB37](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb), cell 6 → ORIGINAL_CELLS[4].)

Bạn có thể nhớ lịch sử bằng sáu câu:

1. **Có mô hình nền rồi, nhóm kiểm tra những cách cải tiến nó.**
2. **Sửa cách mô hình nhìn dữ liệu và sửa dự đoán nền đem lại một số tiến bộ.**
3. **Đo đặc điểm quanh từng giá trị số giúp tìm được một bản public tốt hơn.**
4. **Các thử nghiệm với một hệ ensemble khác cho thấy tăng điểm ở một chỗ có thể giảm ở chỗ khác.**
5. **Phối hai hệ C68 và M trở thành cách tạo bản NB37.**
6. **Sau khi có NB37, các lượt tiếp theo kiểm xem nên thay gì và kết quả đã đáng tin đến đâu.**

Đây là khung để kể; không có nghĩa mọi notebook là một bước bắt buộc của cùng một chương trình. Có nhánh thử nghiệm bị dừng, nhánh chỉ sửa lỗi chạy và nguồn mô hình được nhận từ thành viên khác.

Hai loại điểm xuất hiện trong câu chuyện: **public** là điểm trên một phần test; **private** là điểm trên phần test khác được giữ kín. Chỉ so các bản trên cùng loại điểm. **OOF** là dự đoán trên train do mô hình chưa học dòng đang được dự đoán tạo ra; đây là cách kiểm tra trên dữ liệu có nhãn. Các điểm public/private dưới đây là điểm được người dùng báo và lưu trong hồ sơ, không phải lượt này tự lấy từ Kaggle.

### Hiểu đúng từ “lỗi” khi thuyết trình

| Loại | Ví dụ | Cách nói |
|---|---|---|
| Lỗi kỹ thuật | Thiếu thư viện nên chưa chạy được | “Lượt đó chưa tới bước huấn luyện.” |
| Ý tưởng chưa hiệu quả | Chạy đúng nhưng điểm không tăng đủ | “Giả thuyết này không được kết quả ủng hộ.” |
| Hạn chế kiểm chứng | Chưa có dự đoán phù hợp để kiểm toàn hệ | “Phần này chưa được xác nhận đầy đủ.” |

Không cần biến mọi kết quả âm thành một lỗi lập trình. Một phép thử chạy đúng và bác bỏ được ý tưởng cũng đem lại bài học.

## Chặng 1 — Có nền để so, rồi thử cải tiến nền

**Hồ sơ bắt đầu ở đâu?** Repo đã có các hệ nhiều mô hình như V3 và Grandmaster. Nó không lưu một lịch sử đầy đủ từ “mô hình đơn đầu tiên” của dự án, nên không nên kể thêm một giai đoạn tự xây từ con số không nếu không có bằng chứng.

**Đã thử gì?** Các phiên bản V4–V7 thử bỏ một số cột, đổi thống kê theo nhóm, đổi điểm nền cho cây, thêm mô hình và thay cách phối. V5.1 thử huấn luyện lại trên toàn train. Trong workspace, hai mốc được khóa là Grandmaster gốc và bản phối Grandmaster/V5.1. Notebook 00 kiểm cách phối; các notebook 01–09 chuẩn bị những nhánh bổ sung; notebook 10 thử thay cách chuẩn bị dữ liệu sâu trong hệ nền.

**Vướng ở đâu?** Có ví dụ V4.1 làm một mô hình lẻ tốt hơn nhưng cả ensemble kém đi; V7.3 tăng số phần chia bên trong mà cả stack không tốt hơn. NB10 chạy FULL nhưng không vượt mốc blend đã có. Với nhiều nhánh 01–09, hồ sơ mới chứng minh kiểm kỹ thuật nhỏ, chưa đủ để kết luận chất lượng FULL.

**Bài học để kể:** “Một thành phần tốt hơn không tự động làm cả hệ tốt hơn. Mỗi thay đổi phải được đo ở đầu ra cuối, so với một đối chứng rõ ràng.” Nguyên nhân cụ thể vì sao tương tác giữa các mô hình thay đổi còn cần phép thử cô lập; không gọi một cách sửa là luôn sai trong mọi hệ.

Nguồn: [experiment_history.md](../experiment_history.md), bảng V4–V7 và NB10; [AGENTS.md](../../AGENTS.md); [timeline](03_timeline.md#early).

## Chặng 2 — Giữ nền, thử thêm thông tin và phần hiệu chỉnh

**Đang có gì?** Một hệ Grandmaster làm đối chứng. Nhóm muốn tìm tín hiệu mà hệ đó chưa tận dụng tốt.

**Đã đổi gì?** NB11 thử thêm các mô hình học phần cần hiệu chỉnh trên dự đoán nền, kết hợp với những nhánh có cách học khác. NB12 thử thêm thống kê mật độ — giá trị này xuất hiện dày hay thưa — và phối nhiều lần huấn luyện. NB13 thêm thông tin như “giá trị này có nổi bật bất thường so với xung quanh hoặc cùng nhóm không?”. NB14–15 tiếp tục thử mô hình và cách phối.

**Kết quả nào đáng nhớ?** NB11 có một bản public 0,95195; NB13 có bản public 0,95200. Đó là các mốc lịch sử của nhánh này. (Nguồn: [README kết quả NB11](../README_Best_PublicLB_095195.md); [experiment_log.md](../experiment_log.md), mục kết quả FULL NB13.)

**Vướng ở đâu?** Trong NB12, có bản tăng điểm kiểm trên train nhưng public lại giảm so với bản được giữ. Các nhánh mới NB14 cũng không tự đem lợi ích public; NB15 không có ứng viên đủ điều kiện thay bản đối chứng. Vì thế thêm nhiều nhánh chưa bảo đảm tốt hơn.

**Bài học để kể:** “Chúng tôi học được cách đo tác động của thay đổi khi đưa vào ensemble, đồng thời nhận ra điểm kiểm trên train và điểm test có thể khác chiều.” Điều đó chưa đủ để kết luận đã biết chính xác nguyên nhân của mọi lần giảm điểm.

Nguồn: [experiment_log.md](../experiment_log.md), các mục FULL NB12–15; [experiment_history.md](../experiment_history.md), NB11–12.

## Chặng 3 — Nhìn kỹ quanh từng giá trị số: nhánh GLM/Atomic/LocalRisk

**Đang có gì?** Repo nhận thêm nguồn Champion Layer-2 và gói kết quả AtomicV2. Đây là nhánh nguồn khác; không phải tất cả mã NB11–15 được nối tiếp nguyên vẹn vào đây.

**Đã đổi gì?** Thay vì chỉ nhìn một giá trị như số tiền, nhóm thử hỏi thêm:

- Giá trị này có xuất hiện nhiều bất thường so với các giá trị sát nó không?
- Các giao dịch tại đúng giá trị này có tỷ lệ gian lận khác vùng lân cận không?

Câu đầu mô tả số lần xuất hiện. Câu sau dùng nhãn gian lận, nên phải xây thống kê từ phần dữ liệu được phép học, giữ dòng đang kiểm ngoài phần tính thống kê. Ví dụ “một số tiền tròn có thể xuất hiện thường xuyên” chỉ minh họa câu hỏi, không tự chứng minh nó là tín hiệu gian lận.

**Vướng ở đâu?** NB16 xử lý lỗi thiếu thư viện; lượt lỗi đó chưa tạo kết quả mô hình. NB17 thêm thông tin phân vị theo nhóm nhưng lợi ích dưới mức đã yêu cầu. NB19–23 có các ý tưởng đổi độ phạt, thứ hạng và thống kê nhóm không đủ cải thiện. NB24 đạt public 0,95239 và được giữ làm mốc của nhánh. NB25–28 tinh chỉnh tiếp nhưng không đủ bằng chứng thay NB24; NB29 có notebook nhưng chưa tìm thấy FULL tương ứng trong hồ sơ đã rà.

**Bài học để kể:** “Thống kê quanh một giá trị có ích ở một số cấu hình, nhưng hiệu quả bổ sung giảm dần trong các biến thể đã thử. Nhóm giữ mốc tốt và dừng các tinh chỉnh nhỏ.” Đây là kết luận về họ thử nghiệm ấy, chưa phải bài toán đã đạt trần điểm.

Nguồn: [lỗi thư viện NB16](../GLM_Audit_20261129_DependencyFailure.md); [NB17](../17_Champion_CQ12_FULL_results_20261130.md); [gói AtomicV2](../18_Final95237_ZIP_Audit_20261130.md); [NB24](../24_Results_and_25_ContextRisk_Handoff.md); [quyết định sau NB28](../28_FULL_results_and_branch_stop_20261201.md); [bàn giao NB29](../29_LinearLeaf_LGB4_Handoff.md).

## Chặng 4 — Thử trên hệ Ultimate: kiểm thêm mới biết ý tưởng có đứng vững

**Đang có gì?** Một hệ Ultimate khác được nhận vào repo, với bản được gọi tắt C61. Những nguồn bên ngoài workspace này là một phần lịch sử dự án; không nên nhận toàn bộ chúng là các cải tiến đã tự xây tuần tự từ NB24.

**Đã đổi gì?** NB30 thử các hướng độc lập như cách thống kê theo nhóm, xử lý biến phân loại và cách phối. NB31 đọc lại phần kết quả đã lưu khi lần chạy bị ngắt. NB32 kiểm tiếp đúng một thay đổi ban đầu có vẻ triển vọng. NB35 thử tăng tỷ trọng dự đoán từ mô hình học đủ toàn train; NB36 chuẩn bị phép thử thêm các lần huấn luyện.

**Vướng ở đâu?** Thay đổi H33 tốt ở hai phần kiểm đầu, nhưng hai phần kiểm tiếp theo đều giảm; nó không đủ điều kiện được chọn. Với NB35, bản toàn full-refit có public tốt hơn nhưng private thấp hơn bản đối chứng cùng lần chạy. NB36 chưa có FULL để kết luận.

**Bài học để kể:** “Kết quả bước đầu cần được kiểm tiếp; một thay đổi chưa đủ ổn định thì không nâng thành bản cuối. Chúng tôi cũng thấy lựa chọn tốt hơn trên public có thể kém hơn trên private.” Đây là quan sát theo tập đánh giá, chưa tự chứng minh nguyên nhân là overfit.

Nguồn: [NB31](../31_Kaggle_Audit_Results_20261206.txt); [quyết định H33](../34_H33_Confirmation_Decision_20261207.txt); [NB35](../36_NB35_FULL_Decision_20261207.txt); [NB36](../36_Balanced_Replicas_Kaggle_Handoff_20261207.txt).

## Chặng 5 — NB37: phối hai hệ C68 và M

**Đang có gì?** C68 là một bản Ultimate cải tiến đã có file dự đoán. Thành viên nhóm có source của một hệ ML/DL khác, gọi là M, nhưng không còn CSV lịch sử. Vì vậy NB37 huấn luyện lại M từ source, nhận nguyên file C68 có sẵn rồi phối hai kết quả.

**Đã đổi gì?** Hai hệ tạo hai cách đánh giá cùng giao dịch. NB37 thử hai tỷ lệ ngoài cùng đã khóa trước: C68/M là 75/25 và 50/50, trên thang logit — một phép đổi xác suất sang điểm rồi mới phối. Mỗi hệ tự có cách phối bên trong, nên 50/50 ngoài cùng không có nghĩa chia đều tất cả mô hình lẻ.

**Kết quả và điều cần sửa trong các tài liệu cũ:** Bản 50/50 từng được báo private 0,94882. Hồ sơ mới hơn ghi NB37 cập nhật **private 0,94893, public 0,95240**, theo xác nhận của chủ dự án. Giữ hai mốc theo thời điểm; báo cáo cập nhật chưa gắn thêm SHA cho một CSV cụ thể, nên không tự suy ra danh tính byte của file mới. (Nguồn: [kết quả NB37 lịch sử](../40_NB37_FULL_Results_20261208.txt); [báo cáo cập nhật số 70](../70_ML_Reports_Critical_Review_20261211.md), phần mở đầu và mục 4.)

**Vướng ở đâu?** Hai hệ khác nhau nhiều thứ cùng lúc. Kết quả phối có thể tốt hơn nhưng chưa xác định riêng mô hình lẻ nào tạo ra mức tăng private. M có OOF để phân tích; chưa có OOF toàn blend tương thích để xác nhận đầy đủ cách phối cuối. Điểm của CSV M lịch sử cũng không được chuyển sang M huấn luyện lại.

**Bài học để kể:** “Chúng tôi quan sát lợi ích khi phối hai hệ khác cấu hình. Phần đóng góp từng thành phần và độ tin cậy của toàn quy trình vẫn cần kiểm riêng.” Đó là cách nói đúng hơn việc tuyên bố hai hệ độc lập hoặc toàn bộ mức tăng đến từ deep learning.

Nguồn kiến trúc và giới hạn: [đánh giá C68/M](../38_Champion94868_MLDL62_Blend_Assessment_20261207.txt); [NB37 FULL](../40_NB37_FULL_Results_20261208.txt); [báo cáo 70](../70_ML_Reports_Critical_Review_20261211.md).

## Chặng 6 — Sau NB37: vừa thử cải tiến, vừa kiểm lại toàn hệ

**Đang có gì?** Một bản phối đã có điểm thực tế. Hai câu hỏi được tách ra: “Có thay đổi nào tốt hơn?” và “Bằng chứng cho toàn bản hiện tại đã đầy đủ chưa?”.

**Đã thử gì?** NB38–39 thử học tỷ lệ phối. NB40–43 lần lượt thử hiệu chỉnh điểm nền, tăng số thành viên neural, đổi cách hiểu cột chữ số và thêm cờ nhận biết giao dịch không có cờ rủi ro. NB44 giữ nguyên bản phối để kiểm cả hai hệ trên cùng phần dữ liệu giữ ngoài.

**Vướng ở đâu?** NB38 quá tốn thời gian cho hướng đang thử. NB39 và NB40–43 không qua điều kiện chọn đã đặt; chưa có căn cứ thay bản giữ lại. NB44 hiện còn thiếu kết quả cuối của M trong phần chạy đã nhận, nên chưa có phép kiểm toàn blend hoàn tất. Lỗi chi phí, ý tưởng không cải thiện và validation còn thiếu là ba vấn đề khác nhau.

**Bài học để kể:** “Có điểm cao chưa kết thúc nghiên cứu. Nhóm giữ lại cả kết quả âm, kiểm phần cần thiết và công khai phần chưa xác nhận; không thay điều kiện chọn sau khi đã thấy điểm.”

Nguồn: [chi phí NB38](../48_NB38_Cost_Decision_20261209.txt); [NB39](../47_NB39_Holdout_Results_20261208.txt); [NB40–41](../53_NB40_NB41_FULL_Results_20261209.txt); [NB42](../58_NB42_FULL_Results_20261209.txt); [NB43](../63_NB43_FULL_Results_20261210.txt); [NB44 partial](../68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt).

## Cách học để đỡ ngợp

**Lượt đầu:** chỉ đọc trang đầu và sáu đoạn “Bài học để kể”. Mục tiêu là nói lại được vì sao dự án chuyển hướng.

**Lượt thứ hai:** với mỗi chặng, tự nói một câu theo mẫu: “Đang có…, chúng tôi thử…, kết quả…, nên quyết định…”. Khi đọc các nguồn nhận từ người khác, nói rõ phần được kế thừa và phần mình thử thêm.

**Lượt thứ ba:** chọn một notebook tiêu biểu của từng chặng để giải thích sâu khi được hỏi. Gợi ý: mốc nền ở NB00, phần hiệu chỉnh ở NB11, LocalRisk ở NB24, đối chiếu public/private ở NB35, hệ cuối ở NB37 và giới hạn kiểm chứng ở NB44. Danh sách đầy đủ ở [timeline](03_timeline.md); cấu trúc C68/M ở [mô hình](02_models.md#pipeline).

Bạn có thể mở bài thuyết trình bằng câu này:

> Dự án của tôi đi qua nhiều nhánh thử nghiệm. Ban đầu nhóm kiểm tra cách cải tiến các hệ nền, sau đó tìm thêm thông tin từ cách biểu diễn dữ liệu và từ các giá trị số lân cận. Một số thay đổi cải thiện kết quả, nhiều thay đổi không đủ hiệu quả hoặc không đứng vững khi kiểm tiếp. Bản NB37 phối hai hệ C68 và M; hiện nhóm có kết quả điểm được báo và vẫn phân biệt rõ phần đã đo với phần validation chưa hoàn tất.

## Phạm vi và nhật ký kiểm tra của bản kể chuyện

Bản này dùng tài liệu/số liệu đã lưu; không chạy mô hình, không tạo dự đoán và không thao tác Kaggle. Mục tiêu là giải thích lịch sử, không mở lại giả thuyết đã dừng. Các nguồn mới nhất đã đọc gồm báo cáo 70 và các báo cáo kết quả theo từng chặng. Bảy tài liệu onboarding trước giữ mốc thông tin của lúc chúng được viết; khi nói điểm cập nhật, dùng nguồn mới ở chặng 5.

Các khẳng định nguyên nhân chưa có phép thử cô lập được giữ ở mức giả thuyết; “đã có code” không được đổi thành “đã có kết quả”. Đường dẫn và các mốc định lượng của bản này được rà trong [_audit/story_check_20261212.json](_audit/story_check_20261212.json).

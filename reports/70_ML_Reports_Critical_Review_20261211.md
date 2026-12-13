**Phân tích lại bản thảo ML_reports.pdf — 11/12/2026, Asia/Bangkok**

Đã đọc đủ 10 trang, trích văn bản và kiểm tra ảnh render của toàn bộ PDF. Đối chiếu bản thảo LaTeX hiện có, source C68/M, kết quả NB37 và các kiểm toán validation đã lưu. Đây là lượt phân tích tài liệu; các hướng phát triển ghi trong PDF không được coi là yêu cầu mở thí nghiệm. Không sửa bản PDF, LaTeX, notebook hay CSV gốc.

**Cập nhật sau phản hồi trực tiếp của chủ dự án:** Người dùng xác nhận các điểm mới đã được cập nhật đúng: **NB37 Private ROC-AUC 0,94893 và Public ROC-AUC 0,95240**. Dùng hai giá trị này làm kết quả mới nhất trong phân tích; mục 5 của phản hồi ban đầu về trạng thái điểm đã được giải quyết. Điểm 0,94882 tiếp tục được giữ như kết quả lịch sử ngày 08/12. Không gán thêm SHA của một CSV cụ thể từ xác nhận điểm này.

**Cập nhật sau bốn lập luận phản biện của tác giả:** Giữ đầy đủ lịch sử V3–NB35 trong Bảng II theo phạm vi đề bài; rút khuyến nghị chuyển lịch sử sang phụ lục. Chấp nhận ghi thiếu cấu hình classifier của AV thay vì bổ sung thông tin không được lưu. Đã tính lại AP/Recall trên H, xác nhận M cao hơn 50/50 về hai chỉ số này dù ROC-AUC thấp hơn. Giữ quan sát đảo thứ hạng nhưng gọi đúng cặp **NB24–C68**; NB37 cập nhật cao hơn NB24 trên cả Public và Private. Chi tiết và bằng chứng mới ở mục 10. Các vị trí PDF phía dưới là của bản PDF 10 trang đã nhận ban đầu; việc kiểm tra sửa đổi ở lượt này dựa trên source LaTeX hiện có, chưa phải kiểm bố cục PDF biên dịch mới.

**Đánh giá chính:** Báo cáo mô tả khá sát một hệ ensemble phức tạp và có hồ sơ thực nghiệm phong phú. Tuy nhiên, cách đặt tên và một số kết luận khoa học vượt mức bằng chứng. Nếu dùng làm bài báo, cần sửa đơn vị, thu hẹp phát biểu về độc lập/tổng quát hóa, và bổ sung bất định của phép so ghép cặp. Giá trị thuyết phục nhất hiện tại nằm ở nghiên cứu thực nghiệm trên S6E11 và khả năng truy vết kết quả.

**1. Những phần nên giữ**

- Mô tả đúng quy mô 699.960 train, 299.984 test, 11.689 positive; không đưa ID vào predictor.
- Nhận diện đúng hai nguồn C68 và M_rebuilt. NB37 dùng CSV C68 đã có, rồi tái huấn luyện M. Thời gian 3 giờ 49 phút của NB37 là chi phí M, chưa phải tổng chi phí dựng cả hai nguồn.
- Phân biệt ba tỷ lệ 50/50 ở các tầng khác nhau và 70% refit/30% fold average trong C68.
- F01e cấp GLM offset cho F02e, không phải pillar thứ năm trong meta CORE4. Hệ số F02e in bằng 0 ở cột residual không có nghĩa bỏ F02e; hệ số nền khai triển khoảng 0,481806.
- Giữ các kết quả âm NB39–43; không chỉ kể các lần tăng điểm.
- Ghi nhận global base OOF/metaCV chưa fully nested; TabM có hệ số production làm tròn 0,00000, chưa đủ để quy tăng private cho TabM.

Các phần này làm nền tốt cho báo cáo. Cần giữ cùng một mức thận trọng từ Tóm tắt đến Kết luận, thay vì chỉ đưa giới hạn xuống cuối bài.

**2. Các sửa đổi ảnh hưởng trực tiếp đến kết luận**

| Ưu tiên | Vị trí PDF / nguồn LaTeX | Vấn đề | Cách sửa |
|---|---|---|---|
| Cao | Tiêu đề, Tóm tắt, I, IV, VI, VII; `main.tex:143,156,172,247,540` | “Trực giao”, “độc lập”, “hoàn toàn độc lập” chưa được chứng minh. Hai nhánh cùng dữ liệu, nhãn, nhiều họ mô hình và nhóm feature; Spearman test khoảng 0,993594. | Dùng “đa dạng”, “khác biệt về cấu hình”, “có tín hiệu bổ trợ”. Không suy độc lập sai số từ tương quan dự đoán. |
| Cao | Trang 6–9; Bảng II, IV; `main.tex:353,356,405,450,506,534` | Nhầm đơn vị ppm/bp nhiều chỗ, thường sai hệ số 10. | Dùng một quy ước: ppm = ΔAUC × 1.000.000; bp = ΔAUC × 10.000. Xem bảng tính lại ở dưới. |
| Đã sửa ở Bảng II LaTeX | Trang 6, Bảng II và Hình 1 của PDF ban đầu | OOF 0,951774 trước đây đặt ở dòng blend; source hiện có đã tách M_rebuilt và để hai dòng blend chưa có whole OOF. | Giữ đầy đủ lịch sử; duy trì phân biệt legacy metaCV của M và whole-pipeline OOF của blend. |
| Cao | Trang 8, V.E và Hình 5; `main.tex:469` | “Vượt trội”, “cận biên ổn định hơn” dựa vào một holdout lịch sử đã được xem và một đường quét trọng số. Bài bỏ qua CI đã có trong workspace. | Bổ sung paired CI và phạm vi có điều kiện; trình bày đây là bằng chứng hỗ trợ, chưa là xác nhận độc lập. |
| Cao | Trang 7, V.D; `main.tex:426` | RealMLP được gọi có đóng góp “có ý nghĩa thống kê” với p≈0,04518, trong khi bài nêu Holm nhưng không báo hiệu chỉnh. | Ghi p danh nghĩa, định nghĩa family kiểm định. Chỉ trong 4 LOFO đang báo, Holm cho RealMLP p≈0,09036. |
| Đã giải quyết | Trang 1, 6, 8–10; `main.tex:156,357,471,498,535,540` | Người dùng đã xác nhận trực tiếp điểm cập nhật 0,94893 Private / 0,95240 Public là đúng. | Dùng làm kết quả mới nhất; giữ 0,94882 như mốc lịch sử. Không yêu cầu xác nhận lại điểm. |
| Đã thu hẹp trong LaTeX | Trang 2, III.A; `main.tex:201` | Source hiện ghi AV 3-fold trên 24 đặc trưng gốc và classifier không được lưu chi tiết, thay cho kết luận chứng minh i.i.d. | Chấp nhận cách ghi thiếu thông tin này; không đoán classifier hoặc yêu cầu tái tạo cấu hình từ trí nhớ. |
| Vừa | Trang 2, II.B; `main.tex:188` | Câu quy bất lợi MLP cho việc “không bất biến theo phép quay” đảo chiều lập luận nguồn Grinsztajn. | Nguồn gốc nhấn mạnh dữ liệu bảng có hướng đặc trưng mang ý nghĩa; tính bất biến khi xoay của learner MLP có thể là bất lợi. |
| Vừa | Trang 9, VI.C; `main.tex:532` | Giải thích thiếu OOF bằng “5-fold so với 10-fold” chưa đúng trọng tâm. | Khác số fold không tự làm mất khả năng ghép theo ID. Vấn đề là thiếu final vector đủ lineage và thiếu cùng outer protocol để so toàn recipe/meta/refit. |
| Vừa | Trang 1 và 9 | Gọi NB24 là minh chứng chắc chắn public overfit và gọi NB37 tổng quát hóa bền vững. | Trình bày quan sát đảo thứ hạng trên public/private; chưa cô lập ảnh hưởng selection, split variance, distribution hay từng thành phần kiến trúc. |

**3. Tính lại ppm và bp**

Đây là đơn vị tuyệt đối của ΔROC-AUC, không phải phần trăm cải thiện tương đối. Không sửa các số LOFO 195/126/47/23 ppm hoặc delta NB39–43 bằng một phép nhân toàn cục: các con số đó đang dùng đơn vị đúng.

| So sánh | ΔAUC | Đúng: ppm | Đúng: bp | Bài đang ghi |
|---|---:|---:|---:|---|
| Private C68 → NB37 75/25 | +0,00012 | +120 | +1,2 | +12 ppm |
| Private C68 → NB37 50/50 | +0,00014 | +140 | +1,4 | +14 ppm |
| M: F02e → meta, theo AUC làm tròn | +0,000434 | +434 | +4,34 | +43,4 ppm |
| NB35 public: rerun 70/30 → 100/0 | +0,00008 | +80 | +0,8 | +8 ppm |
| NB35 private: rerun 70/30 → 100/0 | −0,00003 | −30 | −0,3 | −3 ppm |
| Public C68 → NB24 | +0,00076 | +760 | +7,6 | +76 ppm / +7,6 bp |
| NB12 public anchor → RD | −0,00008 | −80 | −0,8 | −8 bp |
| NB12 public anchor → OptMeta | −0,00012 | −120 | −1,2 | −12 bp |
| NB12 public anchor → NB13 | +0,00005 | +50 | +0,5 | +5 bp |
| Public poststack anchor → FocalLGB | −0,00003 | −30 | −0,3 | −3 bp |
| Private NB37 75/25 → 50/50 | +0,00002 | +20 | +0,2 | Cần giữ riêng với gain so C68 |

Đối chứng NB35 ở đây là 70/30 chạy lại cùng lần fit, public 0,95159. C61 CSV lịch sử có public 0,95158; so với file này delta public sẽ là +90 ppm. Cần ghi đúng comparator thay vì dùng hai nguồn thay thế nhau.

CSV tính toán: [unit_corrections.csv](D:/Antigravity_S6E11/outputs/70_ml_reports_review_20261211/unit_corrections.csv).

**4. Bằng chứng hiện có cho công thức 50/50**

Theo kết quả lịch sử và điểm cập nhật đã được chủ dự án xác nhận trực tiếp:

| Đầu ra | Private ROC-AUC | Phạm vi kết luận |
|---|---:|---|
| C68 | 0,94868 | Thành phần đầu vào đã nhận |
| NB37 75/25 | 0,94880 | Tăng điểm được báo so C68 |
| NB37 50/50, lịch sử 08/12 | 0,94882 | Cao hơn C68 140 ppm, hơn 75/25 20 ppm tại mốc lịch sử |
| M_rebuilt riêng | Chưa có điểm | Không lấy điểm 0,94862 của CSV M62 lịch sử thay thế |
| **NB37 cập nhật, chủ dự án xác nhận** | **Private 0,94893; public 0,95240** | **Kết quả mới nhất; private cao hơn C68 250 ppm, public cao hơn NB24 10 ppm** |

Từ các điểm cập nhật, private NB37 cao hơn NB24 0,00065 = 650 ppm; cao hơn mốc NB37 ngày 08/12 là 0,00011 = 110 ppm. Đây là chênh lệch các điểm được báo, chưa phải phép kiểm định ý nghĩa thống kê.

CSV 50/50 đã kiểm có SHA `fe29192b34fa6608220e579f154eb0677fe521fcb02a25e6568abe466a5c97f0`. `submission.csv` mặc định trong output NB37 vẫn là C68. Kiểm toán byte/schema/công thức xác nhận danh tính file, không tự xác nhận được điểm leaderboard khi không có nhãn test; điểm vẫn là nguồn người dùng báo trong hồ sơ.

Bản thảo/checklist mới ghi NB24 private 0,94828, cập nhật 11/12; các báo cáo trước đó ghi chưa biết private là trạng thái theo thời điểm. Có thể dùng số mới với nhãn nguồn rõ ràng, nhưng không coi kiểm toán CSV là phép tính lại private. NB24 public/private là hai tập nhãn khác nhau; độ giảm 0,00411 không tự đo mức overfit nhân quả.

Mốc A Grandmaster và B GM80/V5.1-refit20 vẫn tách biệt. Hồ sơ chưa cung cấp private cùng tập cho A/B để khẳng định blend NB37 vượt cả hai trên private.

Holdout H của NB38/NB39 có 186.656 dòng, 3.117 positive; cả hai recipe fit trên cùng P gồm 373.312 dòng. Kiểm toán lịch sử đã lưu paired DeLong CI:

| So trên cùng H | ΔAUC, ppm | CI 95%, ppm |
|---|---:|---:|
| 50/50 − C68 | +142,236 | [−89,650; +374,123] |
| 50/50 − M | +246,020 | [+25,017; +467,023] |
| 50/50 − 75/25 | +17,107 | [−97,508; +131,722] |

Hai CI của phép so 50/50 với C68 và với 75/25 còn chứa 0. So với M có CI dương trong phép so có điều kiện này, nhưng chưa hiệu chỉnh nhiều so sánh/selection và chưa bao gồm biến động retrain. Đây là CI trên dự đoán đã fit, không phải CI của mean outer-fold delta. Năm phần của H là các tập con metric của cùng một cặp recipe đã fit, không phải năm lượt outer refit độc lập.

Không tính lại DeLong ở lượt đọc PDF này; các giá trị trên được đọc từ [summary.json](D:/Antigravity_S6E11/outputs/44_fixed_champion_validation/historical_holdout/summary.json), đã có audit nguồn ở lượt trước. Đường quét H trong Hình 5 chỉ nên dùng để mô tả; H đã được xem, không còn là xác nhận mới cho một tỷ lệ chọn sau khi nhìn đường cong.

NB44 thật hiện có C68 hoàn tất ở outer 0, M chưa có query cuối; paired coverage bằng 0. Câu “một nửa nhánh M” nên thay bằng số đã commit **25/51 main units của M**, tổng **37/63 main units outer 0**. Đây không phải tỷ lệ thời gian còn lại hay tỷ lệ chất lượng validation đã xác nhận.

**5. LOFO, học sâu và mức ý nghĩa**

Với đúng bốn p-value LOFO trong artifact M, phép Holm minh họa cho family bốn kiểm định cho:

| Bỏ nhánh | p gốc | p Holm cho 4 LOFO |
|---|---:|---:|
| F02e | 0,001762 | 0,007050 |
| F03a | 0,009489 | 0,028466 |
| RealMLP F04c | 0,045178 | 0,090356 |
| EBM F03b | 0,347063 | 0,347063 |

Vì vậy không nên dùng riêng p≈0,04518 để khẳng định vai trò học sâu có ý nghĩa thống kê sau hiệu chỉnh. Phép tính này chỉ minh họa family nhỏ đang được báo; không hiệu chỉnh toàn bộ quá trình khám phá hơn 40 notebook, không chữa phụ thuộc global-base-OOF/metaCV, và không biến p còn nhỏ của F02e/F03a thành bằng chứng tổng quát hóa của champion.

LOFO refit tầng meta với các nguồn OOF có sẵn đo đóng góp có điều kiện trong recipe đó. Nó không tách đóng góp private của RealMLP, không tương đương tái thiết kế toàn pipeline bỏ họ mô hình, và không chứng minh EBM có ích chỉ vì hệ số dương. Ghi “RealMLP có tín hiệu bổ trợ trong chẩn đoán nội bộ, drop khoảng 47 ppm” là phù hợp.

**6. Những diễn giải cần thu hẹp**

- Tương quan thấp hơn giữa predictor là lý do đáng thử ensemble, không chứng minh sai số độc lập hay AUC sẽ tăng. Spearman 0,992–0,994 vẫn rất cao. Tỷ lệ 50/50 tạo trung bình nhân **odds**; công thức không đòi hỏi hai predictor độc lập. `odds = p/(1−p)` khác odds ratio và likelihood ratio; trang 5 đang gọi lẫn các thuật ngữ này.
- Khác 5 và 10 folds không tự cấm ghép prediction theo ID. Nhưng ghép xong cũng không tạo ra một phép so matched outer protocol; phải kiểm lineage và tách toàn bộ fit preprocessing/base/meta/refit khỏi outer-held. Chưa có final C68 vector đủ lineage trong hồ sơ để thực hiện kiểm định đó.
- Không gọi phụ thuộc inner TE/early stopping là “nhẹ” khi chưa đo độ lớn. Tách rõ outer base-held không trực tiếp được dùng để fit base learner với giới hạn đánh giá meta hiện có.
- Các group z-score, quantile knots và AUX học từ feature quan sát được, không phải mọi phép biến đổi này đều phụ thuộc nhãn `is_fraud`. Cần mô tả chính xác cái gì được fit và trong scope nào.
- Hai chẩn đoán clean không dùng cùng mask: C68 còn yêu cầu CVV retries=0 và prior disputes=0; M chỉ yêu cầu sáu flags=0. 13,36%/47,16% và 33,1%/67,1% còn khác predictor và cách tính lỗi cặp. Không gộp thành một quần thể khó chung hoặc gán phần trăm này cho champion cuối.
- NB43 cho thấy thêm `is_clean` theo cấu hình đã thử làm giảm điểm; chưa chứng minh cơ chế gây giảm là phá đường lấy mẫu cột. Đây là giả thuyết cơ chế nếu không có phép đối chứng cô lập RNG/column sampling. Tương tự, NB42 chưa chứng minh mọi cách biểu diễn digit dạng nominal đều sai.
- NB39 bác bỏ cách học alpha bằng BCE đã thử trên H; không chứng minh mọi tối ưu logloss kém blend cố định, hoặc pairwise objective chắc chắn sẽ cải thiện.
- Gap Public–Private và đảo thứ hạng là quan sát đáng báo cáo. Muốn nói “chống quá khớp” hay “bền vững” cần mô tả lịch sử khóa recipe, số lần xem public/private và thời điểm chọn champion. Nếu đã dùng private để chọn hoặc chỉnh tiếp, private không còn là tập xác nhận untouched cho các lựa chọn sau đó. Rủi ro adaptive leaderboard được phân tích trong [The Ladder](https://proceedings.mlr.press/v37/blum15.html), nhưng nguồn này không tự chứng minh nguyên nhân gap của NB24.
- Dữ liệu S6E11 là dữ liệu tổng hợp trong một benchmark. AUC cao chưa chứng minh hiệu quả triển khai gian lận thực tế, calibration, chi phí false positive hoặc độ ổn định theo thời gian. Có thể bổ sung AP/PR và recall tại ngân sách kiểm tra cố định từ validation hợp lệ; chưa cần mở thuật toán mới để làm rõ giới hạn báo cáo.

**7. Nghiên cứu liên quan và mức đóng góp**

Grinsztajn et al., mục 5.4, nêu bất lợi của learner MLP có tính bất biến khi xoay trong khi hướng gốc các cột mang ý nghĩa; bản thảo đang viết theo chiều ngược lại. Có thể thay bằng: “Các kết quả benchmark nhấn mạnh độ bền trước biến không thông tin, khả năng giữ cấu trúc theo từng cột và khả năng học quan hệ không trơn.” Nguồn: [bài gốc](https://arxiv.org/html/2207.08815v1).

Nguồn [RealMLP](https://arxiv.org/abs/2407.04491) đã nghiên cứu kết hợp RealMLP với GBDT. [TabM](https://arxiv.org/abs/2410.24210) đã phát triển ensemble tiết kiệm tham số dựa trên MLP/BatchEnsemble. Vì thế cần giới hạn đóng góp mới vào recipe và quan sát thực nghiệm của S6E11, thay vì coi logit blending hoặc việc ghép cây với neural là một thuật toán mới. SWA ba epoch cuối là chi tiết triển khai C68; không nên ngầm coi là đặc tính bắt buộc của mọi TabM.

Tham chiếu DeLong phù hợp với phép so ROC tương quan trên cùng đối tượng: [bài gốc](https://pubmed.ncbi.nlm.nih.gov/3203132/). Nhưng p/CI có điều kiện trên fixed scores không bao gồm tất cả bất định do train và lựa chọn mô hình. Holm được mô tả đúng là step-down Bonferroni; nên viết “ít bảo thủ hơn hoặc bằng Bonferroni với cùng mục tiêu kiểm soát FWER”, thay vì “kiểm soát chặt chẽ hơn”. Tham chiếu triển khai: [statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html).

Việc “không dùng LLM” mô tả phạm vi inference/training, không tự tạo ra đóng góp phương pháp luận. Có thể nói rõ “pipeline predictor chỉ dùng các mô hình tabular được huấn luyện cho bài toán”; không mở rộng thành phát biểu về việc có hay không dùng công cụ hỗ trợ viết mã.

**8. Cách tổ chức lại và sửa trình bày**

Tiêu đề phù hợp hơn: **“Phối hợp tổ hợp học máy và học sâu trên không gian logit cho phát hiện gian lận trên dữ liệu bảng mất cân bằng”**. Có thể thêm “Nghiên cứu thực nghiệm trên S6E11” nếu cần làm rõ phạm vi.

Giữ NB37 là thí nghiệm trung tâm và **giữ đầy đủ lịch sử V3–NB35 ở Bảng II** theo yêu cầu đề bài mà tác giả đã làm rõ. Khuyến nghị chuyển lịch sử sang phụ lục được rút lại. Tách phạm vi từng dòng: thêm dòng M_rebuilt legacy metaCV 0,951774, hai dòng blend ghi “Chưa có whole OOF”; nêu khác biệt protocol thay vì đọc cột AUC như một bảng xếp hạng chung. Giữ các cắt bỏ NB12–NB15 và NB39–NB43. Trong Bảng III, ghi hệ số C68 là hệ số khai triển trên calibrated logits và hệ số M chỉ thuộc nhánh RD, không phải trọng số toàn champion.

Hình 1 trang 4 có các hộp dài sát/chồng vào vùng nhánh bên cạnh ở dòng output/meta. Nhánh M nên có mũi tên GLM chỉ đến F02e, các pillar còn lại đi từ khối feature; sơ đồ hiện gộp CORE4 sau F01e dễ làm người đọc hiểu cả bốn đều nhận offset. Nên cố định `text width`, xuống dòng và giản lược tên nội bộ trước khi dùng `resizebox`.

Bảng IV trang 8 và chú giải một số hình bị thu nhỏ mạnh, khó đọc ở tỷ lệ trang thật. Chia bảng hoặc cho toàn chiều ngang thay vì tiếp tục thu chữ. Các bar chart leaderboard trang 10 có trục y cắt ngắn; cần ghi rõ phạm vi để tránh cảm giác mức tăng lớn, hoặc dùng biểu đồ ΔAUC có mốc 0. Không có `Overfull hbox` không bảo đảm hình TikZ không chồng hộp.

Tên tác giả, đơn vị, email, lời cảm tạ vẫn còn placeholder. Checklist mục “không còn nội dung mẫu” chỉ phản ánh các mẫu template đã được tìm bằng script, chưa chứng minh bản thảo sẵn sàng nộp. Đặt lại trạng thái checklist cho đúng việc đã kiểm.

Đoạn kết quả có thể thay trực tiếp:

> Theo điểm cập nhật được chủ dự án xác nhận, hệ NB37 đạt private ROC-AUC 0,94893 và public ROC-AUC 0,95240; private cao hơn C68 0,00025 và public cao hơn NB24 0,00001. Kết quả 0,94882 của bản 50/50 được giữ như mốc lịch sử ngày 08/12. Trên một holdout lịch sử ghép cặp, chênh lệch 50/50 so C68 là +142,2 ppm với CI 95% [−89,7; +374,1] ppm. Kết quả này hỗ trợ giả thuyết hai cấu hình có tín hiệu bổ trợ, nhưng chưa xác lập mức tăng ổn định hay tỷ lệ tối ưu. OOF 0,951774 thuộc riêng legacy metaCV của M; whole-pipeline outer validation của blend còn chưa hoàn tất.

Giữ điểm cập nhật 0,94893/0,95240 trong phần kết quả chính, ghi nguồn là chủ dự án xác nhận. Không còn coi trạng thái xác nhận điểm là một vấn đề cần sửa của bản thảo. Việc ghi filename/SHA là thông tin phục vụ tái lập, không phải điều kiện để chấp nhận xác nhận điểm của người dùng.

**9. Kiểm chứng thực hiện trong lượt này**

- Chạy notebook 00 qua runner trong process mới, CPU 2 threads, 512 ID thật, 0 model fits: exit 0, runner 6,085 giây.
- Process mới chạy `verify_review.py`: 54 checks PASS, 0,855 giây nội bộ; đọc lại 3 smoke CSV và 5 CSV NB37 đầy đủ 299.984 ID, kiểm schema/unique/order/range, pinned SHA và hai phép blend bằng công thức odds độc lập. Sai số smoke B tối đa 1,1102230246251565e-16; sai số blend FULL tối đa xem JSON.
- Tính lại các đơn vị bằng Decimal và minh họa Holm từ p-value đã lưu. Đọc CI lịch sử, không chạy lại DeLong hay recompute OOF M ở lượt này.
- Render/đọc toàn bộ 10 trang; đọc source LaTeX, phần notebook/source liên quan và artifact cũ. Không thực thi notebook tham chiếu, không train FULL local, không dùng Kaggle CLI/API/browser hay nhận score mới.
- Giữ nguyên byte PDF, `main.tex`, NB37 và các CSV nguồn; không tự mở giả thuyết hoặc notebook tiếp theo.

Bằng chứng mới: [verification.json](D:/Antigravity_S6E11/outputs/70_ml_reports_review_20261211/verification.json), [verify_review.py](D:/Antigravity_S6E11/outputs/70_ml_reports_review_20261211/verify_review.py).

Nguồn nội bộ chính đã đối chiếu:

- PDF: `C:/Users/ADMIN/Downloads/ML_reports.pdf`; nguồn tương ứng `reports/fjcai_paper/main.tex`, `99_checklist.md`, `00_survey.md`, `figures/figure_data_summary.json`.
- [NB37 FULL](D:/Antigravity_S6E11/reports/40_NB37_FULL_Results_20261208.txt), [phân tích bản tốt nhất](D:/Antigravity_S6E11/reports/64_Best_Version_Reanalysis_20261210.txt), [kiến trúc NB37](D:/Antigravity_S6E11/reports/69_NB37_Architecture_and_Results_20261211.md).
- [Metrics M](D:/Antigravity_S6E11/outputs/37_mldl_blend/received_20261208/mldl_training_metrics.json), [holdout CI](D:/Antigravity_S6E11/outputs/44_fixed_champion_validation/historical_holdout/summary.json), [NB35 matched comparison](D:/Antigravity_S6E11/reports/36_NB35_FULL_Decision_20261207.txt), [NB44 partial](D:/Antigravity_S6E11/reports/68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt).
- Source: `outputs/mldl_champion_comparison_20261207/mldl_source.txt`, `outputs/champion94868_drive_audit_20261207/improved_source.txt`, hai notebooks `references/`; quy tắc gốc `AGENTS.md`, `START_HERE.md`.

**10. Đánh giá bốn lập luận phản biện và kiểm AP/Recall bổ sung**

1. **Giữ lịch sử: chấp nhận.** Tác giả làm rõ đề bài yêu cầu lịch sử tiến hóa đầy đủ và cả hai chuỗi cắt bỏ. Đây là ràng buộc nội dung có ưu tiên cao hơn khuyến nghị biên tập về độ ngắn. Source `main.tex` hiện có dòng M riêng và hai dòng blend chưa có whole OOF; cách giữ lịch sử nhưng phân biệt phạm vi này đáp ứng phản biện phương pháp luận ban đầu.

2. **AV thiếu classifier: chấp nhận.** `eda_master_report_gm80.md` có con số 3-fold AV 0,50160, không cung cấp tên classifier ở dòng kết quả. Source hiện nêu rõ giới hạn lưu trữ và thu hẹp phát biểu về phân phối. Nhận xét ban đầu “nêu model/features/folds” là yêu cầu về khả năng tái lập khi có thông tin, không có nghĩa được tự điền chi tiết không được lưu. Không suy thêm thuật toán, seed hoặc cấu hình từ kết quả AUC.

3. **AP/Recall khác chiều ROC-AUC: xác nhận bằng tính lại.** Đọc nguyên byte H từ ZIP đã nhận và đối chiếu với CSV local; 186.656 unique IDs, 3.117 positive. Dùng cùng vector prediction cho cả ba metric; AP không nội suy, gộp theo các ngưỡng score khác nhau; Recall dùng k=round(0,02×186.656)=3.733. H không có score ties ở cả bốn vector, nên quy tắc phân xử ties không đổi kết quả.

| Cấu hình trên cùng H | ROC-AUC | AP | Số fraud trong top 3.733 | Recall@2% |
|---|---:|---:|---:|---:|
| C68 | 0,949973 | 0,528235 | 1.723 | 55,28% |
| M | 0,949870 | **0,530869** | **1.731** | **55,53%** |
| 75/25 | 0,950099 | 0,529105 | 1.728 | 55,44% |
| 50/50 | **0,950116** | 0,529452 | 1.728 | 55,44% |

M hơn 50/50 đúng **3 ca fraud**, tương đương 3/3.117≈0,09625 điểm phần trăm recall (số đã làm tròn là 55,53% và 55,44%). Chênh AP là khoảng 0,001416914. Đây là quan sát mô tả trên H, chưa có CI cho AP/Recall và chưa chứng minh lợi thế vận hành ở dữ liệu khác. AP tổng hợp toàn đường precision–recall; riêng Recall@2% đo phần ngân sách đầu bảng. Do đó nên gọi “AP và chỉ số vùng đầu bảng” thay vì mô tả AP là một metric chỉ ở đầu bảng.

OOF đầy đủ của M là **phạm vi khác**: 699.960 dòng, 11.689 positive, AP theo threshold-grouping 0,53827203994; top round(2%×699.960)=13.999 dòng chứa 6.514 positive, Recall 55,7276%. Các số này khớp 0,538272 / 55,73% đã ghi. Không ghép so AP này với H hoặc AP C68 khác protocol để kết luận thắng kiến trúc.

Ghi chú kỹ thuật về `make_figures.py:45`: helper AP đang lấy trung bình precision theo từng dòng positive sau stable sort. H không ties nên đúng cho kết quả H đang báo. M OOF có 2.584 dòng score lặp; chênh AP helper so với cách gộp ngưỡng là khoảng 6,94e-9, không đổi 6 chữ số thập phân. Để tổng quát hóa helper cho dữ liệu có ties, nên gộp theo score hoặc dùng `average_precision_score`; đây không phải lý do bác các số đã báo. Định nghĩa AP tham chiếu: [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). Không tự sửa source tạo hình trong lượt đánh giá này.

4. **Giữ sự đảo thứ hạng: chấp nhận với tên cặp chính xác.** NB24−C68 là **+760 ppm Public**, **−400 ppm Private**: đây là đảo dấu lợi thế trên cùng từng tập đánh giá, đáng nhấn mạnh. NB37 cập nhật−NB24 là **+10 ppm Public**, **+650 ppm Private**, nên riêng cặp NB24–NB37 cập nhật không có đảo thứ hạng. Mốc NB37 0,94882 hơn NB24 540 ppm chỉ có điểm Private trong hồ sơ; chưa có Public của chính mốc cũ để kết luận cặp cũ đảo thứ hạng. Nên sửa các câu “đảo ngược giữa NB24 với C68 và NB37” thành câu xác định C68 làm đối chứng của sự đảo chiều.

Đoạn đề xuất:

> So với C68, NB24 có lợi thế +760 ppm ROC-AUC trên Public nhưng thấp hơn 400 ppm trên Private, cho thấy thứ hạng tương đối giữa hai cấu hình thay đổi theo tập đánh giá. Trong khi đó, NB37 cập nhật cao hơn NB24 10 ppm trên Public và 650 ppm trên Private. Đây là quan sát về sự phân kỳ xếp hạng, chưa cô lập được nguyên nhân quá khớp hoặc xác lập ý nghĩa thống kê của từng chênh lệch.

Process mới chạy `verify_rebuttal_metrics.py`: **31 checks PASS, 2,980 giây nội bộ, 0 model fits**. Các kiểm tra gồm ZIP/CSV H nguyên byte, shape/ID/positive, AP/Recall độc lập, AUC grouped Mann–Whitney, M NPY/CSV float32 parity và số học leaderboard. Đã dùng `float_precision='round_trip'` để đọc CSV: parser pandas mặc định tạo sai khác 1 ULP float32 ở đúng một dòng M; round-trip cho exact parity và không cần đổi artifact. Không chạy lại smoke notebook hoặc huấn luyện để kiểm các phép tính metric này.

Bằng chứng: [rebuttal_metrics_verification.json](D:/Antigravity_S6E11/outputs/70_ml_reports_review_20261211/rebuttal_metrics_verification.json), [verify_rebuttal_metrics.py](D:/Antigravity_S6E11/outputs/70_ml_reports_review_20261211/verify_rebuttal_metrics.py). Source `main.tex` và `make_figures.py` giữ nguyên SHA trong lượt này. Chưa kiểm bố cục PDF biên dịch từ source mới.

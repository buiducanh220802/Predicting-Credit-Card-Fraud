# Dòng thời gian phát triển và trạng thái từng notebook

[Về tổng quan](PROJECT_OVERVIEW.md) · [Giải phẫu mô hình](02_models.md) · [Cách chạy](04_howto_run.md)

Mục lục: [5. Cách đọc](#s5) · [00–15: Grandmaster và hậu-stack](#early) · [16–29: GLM/AtomicV2/LocalRisk](#atomic) · [30–37: Ultimate và champion mới](#ultimate) · [38–44: kiểm chứng sau champion](#validation) · [Câu chuyện và bài học](#story).

<a id="s5"></a>
## 5. Cách đọc lịch sử

Danh sách dưới đây bao phủ **toàn bộ 44 file .ipynb hiện có trong `notebooks/`**, theo số rồi phiên bản. Có hai file số 30; không có notebook số 33/34. Phần số là nhãn tài liệu, không tự chứng minh đây là một chuỗi mô hình kế thừa liên tục. (Nguồn: [_audit/notebooks_inventory.json](_audit/notebooks_inventory.json).)

**“Giữ”** nghĩa là hồ sơ hiện có giữ làm mốc hoặc tiếp tục validation; **“loại/dừng”** chỉ áp dụng cấu hình đã thử; **“chưa có FULL”** nghĩa là không tìm thấy kết quả FULL tương ứng trong hồ sơ đã rà. FULL là xử lý dữ liệu đầy đủ theo notebook trên Kaggle; SMOKE là kiểm kỹ thuật nhỏ. Một smoke PASS không chứng minh chất lượng mô hình. CV khác fold/scope không được dùng xếp hạng kiến trúc trực tiếp.

Các ý tưởng lấy từ cell 0 và các cell mô hình của từng notebook. Cột CV/LB lấy từ kết quả lưu, **không lấy ngưỡng kỳ vọng trong code làm điểm đã đạt**. “Chưa có” ở cột kết quả là **⚠️ KHÔNG TÌM THẤY TRONG REPO** bằng chứng kết quả tương ứng. Chi tiết static survey toàn code, gồm source nhúng, nằm ở [_audit/all_code_survey.json](_audit/all_code_survey.json).

<a id="early"></a>
### 5.1 Notebook 00–15: từ hai mốc gốc đến hậu-stack

| NB và tên file | Ý tưởng/thay đổi so với đối chứng | CV thực nhận | LB thực nhận | Kết luận, lý do và nguồn |
|---|---|---|---|---|
| [00_GM80_V51_20](../../notebooks/00_GM80_V51_20.ipynb) | Dựng A và B từ prediction gốc; thêm đối chiếu đổi logit blend sang probability blend | Không có nhãn/OOF cho blend B trong notebook này | A 0,95154; B 0,95162 public theo hồ sơ | Giữ A/B riêng; smoke chỉ kiểm công thức. Nguồn: cell 0–4; AGENTS; reports/64 |
| [01_GM8_StLGB_CatRel](../../notebooks/01_GM8_StLGB_CatRel.ipynb) | Giữ GM7; thêm standalone LGB có native categories và group-relative features | Chỉ thấy smoke, chưa kết quả FULL xác nhận nhánh | Chưa có | Nhánh nghiên cứu, không phải thành phần mặc định NB37. Nguồn: cell 0,6,10,12; experiment_log mục Lượt 01/smoke |
| [02_GM8_IntSpline_GLM](../../notebooks/02_GM8_IntSpline_GLM.ipynb) | Thêm GLM riêng với dual spline, tương tác và đặc trưng lệch nhóm; không đổi GLM offset cũ | Chỉ smoke; chưa có FULL | Chưa có | Chưa đủ chứng cứ giữ/loại về AUC. Nguồn: cell 0,6,10; experiment_log Lượt 02 |
| [03_GM8_OrdCat_CatBoost](../../notebooks/03_GM8_OrdCat_CatBoost.ipynb) | Thêm standalone CatBoost có cat_features thật | Chỉ smoke; nhánh CatBoost local có surrogate theo log | Chưa có | Surrogate là mô hình thay thế để thử kỹ thuật, không phải xác nhận CatBoost thật. Nguồn: cell 0,6,8,10; experiment_log mục smoke 03 |
| [04_GM8_RankGauss_ResMLP](../../notebooks/04_GM8_RankGauss_ResMLP.ipynb) | Thêm mạng residual MLP trên Rank-Gauss, biến đổi theo thứ hạng sang phân phối chuẩn | Chỉ smoke; không có bằng chứng FULL neural | Chưa có | Thí nghiệm, không là RealMLP cuối NB37. Nguồn: cell 0,6,10; experiment_log smoke 04 |
| [05_GM_MultiBranch_SuperStack](../../notebooks/05_GM_MultiBranch_SuperStack.ipynb) | Gộp artifact GM7 và các nhánh bổ sung; kiểm cùng ID/fold và sàng lọc tầng phối | Smoke sử dụng branch fixtures; chưa FULL | Chưa có | Notebook tổng hợp, không tạo base learners mới. Nguồn: cell 0,8,10; experiment_log Lượt 05 |
| [06_GM8_GlobalAUC_XGB](../../notebooks/06_GM8_GlobalAUC_XGB.ipynb) | Thêm XGB dùng mục tiêu lai BCE và pairwise AUC để chú ý thứ hạng | Chỉ smoke; chưa FULL | Chưa có | Không phải objective của F02e/F03a champion. Nguồn: cell 0,6,10; experiment_log Lượt 06 |
| [07_GM8_PeriodicFourier_DCNv2](../../notebooks/07_GM8_PeriodicFourier_DCNv2.ipynb) | Nhánh Fourier/DCNv2 học chu kỳ và tương tác | Chỉ smoke; chưa FULL | Chưa có | Không đưa tên kiến trúc này vào CORE4 của M. Nguồn: cell 0,6,10; experiment_log Lượt 07 |
| [08_GM8_Focal_DistEB_LGB](../../notebooks/08_GM8_Focal_DistEB_LGB.ipynb) | Nhánh LGB Convex Beta-Focal và EB khoảng cách | Chỉ smoke, có kiểm toán gradient/Hessian; chưa FULL | Chưa có | Kiểm toán hàm loss không chứng minh tăng LB. Nguồn: cell 0,6,10; experiment_log Lượt 08 |
| [09_GM8_Nystroem_KernelGLM](../../notebooks/09_GM8_Nystroem_KernelGLM.ipynb) | Thêm kernel GLM với RBF/đa thức xấp xỉ Nystroem | Chỉ smoke; chưa FULL | Chưa có | Hướng thí nghiệm, không thành phần cuối NB37. Nguồn: cell 0,6,10; experiment_log Lượt 09 |
| [10_GM80_PreprocV2_EndToEnd](../../notebooks/10_GM80_PreprocV2_EndToEnd.ipynb) | Thay tầng preprocessing của GM7 rồi refit/phối V5.1 | Không có số CV FULL cần thiết trong nguồn tổng hợp đang dẫn | Public 0,95156, dưới B 0,95162 | Dừng hướng sửa preprocessing toàn lõi ở cấu hình này; log gợi vấn đề offset/feature. Nguồn: experiment_history, bảng NB10; NB10 cell 0 |
| [11_GM_PostStack_NewtonEDA_Refit](../../notebooks/11_GM_PostStack_NewtonEDA_Refit.ipynb) | Giữ nền GM; thêm hậu-stack XGB, EDA, LGB/spline; so A→B→C→D→E | D OOF 0,95128906; D−C +0,00009615, 9/10 fold | D public 0,95195; E thêm Amount Hole 0,95188 | Giữ D lịch sử; bỏ Amount Hole. Nguồn: reports/README_Best_PublicLB_095195.md; experiment_history NB11; cell 7,9 |
| [12_GM_PostStack_RobustDensity_MultiSeed](../../notebooks/12_GM_PostStack_RobustDensity_MultiSeed.ipynb) | Tách tối ưu/co biên meta, đa seed và robust density; bảo vệ anchor depth3 | Bản MultiSeed3 v3 OOF 0,95128683; RD/OptMeta có OOF cao hơn ở lượt trước nhưng không chuyển sang public tốt hơn | MultiSeed3 0,95195; RD-half 0,95193; RD-only 0,95187; OptMeta 0,95183 | Giữ anchor multi-seed lịch sử; không chọn bằng OOF cao nhất đơn lẻ. Nguồn: experiment_history NB12; experiment_log mục 18, các cell 0,6,8,10,12 |
| [13_GM_PostStack_Stage2_FEv2_Peakiness_Stealth](../../notebooks/13_GM_PostStack_Stage2_FEv2_Peakiness_Stealth.ipynb) | Thêm feature unsupervised peakiness/độ lệch vật lý ở tầng 2; đối chiếu thêm HierEB | HalfMix OOF 0,95140341; bản 03b được NB15 tái tổng hợp OOF 0,95145913 | HalfMix 0,95199; 03b Unsup-only 0,95200 | Giữ 03b làm anchor thời kỳ đó; Hier6 không đem gain rõ trong log. Nguồn: experiment_log mục 20,22; cell 0,6,8,10 |
| [14_GM_PostStack_Orthogonal_CatBoost_FocalLGB](../../notebooks/14_GM_PostStack_Orthogonal_CatBoost_FocalLGB.ipynb) | Thử residual/standalone CatBoost và Focal LGB ở tầng 2 | Focal blend OOF 0,95130413; standalone CB riêng 0,94912528 ở bản v4 đã chạy | OffCAT 0,95183; Focal 0,95192 theo log | Loại khỏi safe pool NB15. Kết quả thuộc v4; file hiện tại có sửa về sau, không tự gán v4 cho mọi revision. Nguồn: experiment_log mục 19,21; cell 0,4,6 |
| [15_GM_PostStack_SuperMeta_PrivateSafe_Selector](../../notebooks/15_GM_PostStack_SuperMeta_PrivateSafe_Selector.ipynb) | Gộp pool sạch NB11–13; giữ NB13-03b và thử các fixed families, Holm gate/mô phỏng private | Anchor 03b 0,95145913; 6-seed LGB candidate 0,95145316 | Không có điểm riêng mới cho mọi candidate; 0,95200 là mốc NB13 được giữ | Không candidate nào qua Holm gate để ghi Slot1. Mô phỏng private không phải điểm Kaggle. Nguồn: experiment_log mục 22; cell 0,3,5 |

Nguồn log chung: [experiment_log.md](../experiment_log.md), [experiment_history.md](../experiment_history.md). Các điểm public ở trên là hồ sơ người dùng báo; đường dẫn Temp trong một số đoạn log cũ không còn là artifact hiện diện. Không chuyển các lời khẳng định quá mạnh trong log thành kết luận mới.

<a id="atomic"></a>
### 5.2 Notebook 16–29: Champion Layer-2, AtomicV2 và LocalRisk

| NB và tên file | Ý tưởng/thay đổi chính | CV/validation thực nhận | LB được báo | Trạng thái và nguồn |
|---|---|---|---|---|
| [16_GM_V2_Audit_DependencyFix](../../notebooks/16_GM_V2_Audit_DependencyFix.ipynb) | Sửa bootstrap dependency của GLM v2 audit; giữ nguyên logic mô hình | Hồ sơ báo lỗi dependency; chưa có FULL chất lượng đủ để kết luận v2 | Chưa có | Sửa kỹ thuật, không là mô hình thắng mới. Nguồn: reports/GLM_Audit_20261129_DependencyFailure.md; cell 0,1,3 |
| [17_GLM_Champion_ContextQuantiles_OOF_Holdout](../../notebooks/17_GLM_Champion_ContextQuantiles_OOF_Holdout.ipynb) | Thêm CQ12, feature phân vị theo ngữ cảnh, vào hai nhánh XGB/CB của Champion Layer-2 | Control 0,9507530473 → CQ12 0,9507576175; delta +4,570 ppm. Holdout +6,409 ppm | Gốc 0,95219; control train lại 0,95218; CQ12 0,95216 | Không thay Champion: gain dưới gate. Nguồn: reports/17_Champion_CQ12_FULL_results_20261130.md; cell 0,7,9,11,13 |
| [18_Final95237_Artifact_Audit](../../notebooks/18_Final95237_Artifact_Audit.ipynb) | Kiểm ZIP Final95.237, ID/hash và công thức test; không train | Gói gốc báo Experimental Outer3 0,9508713541; thiếu vector để tính lại trong gói | Experimental cuối 0,95237 | Audit output, không model mới. Nguồn: reports/18_Final95237_ZIP_Audit_20261130.md; cell 0,1,3,5,7 |
| [19_Experimental_SmootherL2_320](../../notebooks/19_Experimental_SmootherL2_320.ipynb) | Giữ Experimental-method, chỉ penalty smoother 160→320 | Control 0,950874787600 → 0,950877025580; +2,237980 ppm | Candidate 0,95236; gốc 0,95237 | INCONCLUSIVE, không promote; control train lại chưa có public. Nguồn: reports/19_SmootherL2_FULL_results_20261130.md; cell 0,4,8 |
| [20_Experimental_Fixed_Rank20](../../notebooks/20_Experimental_Fixed_Rank20.ipynb) | Phối rank80% control/rank20% offset XGB rồi khôi phục thang xác suất; dùng cache | 0,950860284044; delta −14,503555 ppm, 3/3 fold âm | Không có điểm candidate mới đã xác nhận trong báo cáo kết quả | REJECT. Nguồn: reports/20_Fixed_Rank20_FULL_results_20261130.md; cell 0,3,5 |
| [21_Experimental_Conditional_Rank20](../../notebooks/21_Experimental_Conditional_Rank20.ipynb) | Giữ rank20, đổi phạm vi rank sang nhóm CVV/cờ rủi ro | 0,950858090624; delta control −16,696975 ppm | Chưa có public candidate | REJECT; dừng hai cách rank20. Nguồn: reports/21_Results_and_23_Feature_Handoff.md; cell 0,3,5 |
| [22_Recover_H20_Cache_CPU](../../notebooks/22_Recover_H20_Cache_CPU.ipynb) | Đọc cache phiên bị ngắt, khôi phục OOF/checkpoint, không train bù | Mục tiêu recovery, không so chất lượng candidate mới | Không áp dụng | Công cụ kỹ thuật; chỉ khôi phục phần đã có và được manifest chứng thực. Nguồn: reports/20_21_CPU_CacheOnly_Handoff.md; cell 0,3,5 |
| [23_Experimental_RiskConditional_Atomic](../../notebooks/23_Experimental_RiskConditional_Atomic.ipynb) | Thêm risk-conditional support contrasts vào smoother control160 | 0,950875601501; +0,813901 ppm, chỉ 1/3 fold dương | 0,95236 | REJECT; không mang block này sang NB24. Nguồn: reports/23_Results_and_24_LocalTargetRisk_Handoff.md; cell 0,3,5 |
| [24_Experimental_LocalTargetRisk](../../notebooks/24_Experimental_LocalTargetRisk.ipynb) | Thêm bốn local target-risk contrasts crossfit, qua 20 basis; 108→128 cột smoother | **0,950897680630; +22,893030 ppm, 3/3 fold dương** | **0,95239** | **Giữ mốc public**; qua gate development, chưa có private. Nguồn: reports/24_Results_and_25_ContextRisk_Handoff.md; cell 0,3,5 |
| [25_Experimental_ContextLocalTargetRisk](../../notebooks/25_Experimental_ContextLocalTargetRisk.ipynb) | Thêm 20 cột risk theo context lên NB24, 128→148 | 0,950906144310; +8,463681 ppm vs24 | 0,95239 | INCONCLUSIVE; dưới pooled/macro gate dù public bằng mốc. Nguồn: reports/25_Results_Ceiling_Assessment_and_26_Handoff.md; cell 0,3,5 |
| [26_Experimental_MatchedReference_Inference](../../notebooks/26_Experimental_MatchedReference_Inference.ipynb) | Giữ model25, query basis dùng trung bình các inner reference map | 0,950901505519; −4,638791 ppm vs25 | 0,95237 theo ngữ cảnh, chưa xác nhận rõ tên CSV | REJECT; giảm drift feature nhưng không tăng AUC. Nguồn: reports/HANDOFF_S6E11_AFTER_NB26_20261130.md; cell 0,3,5 |
| [27_Experimental_OffsetXGB_LocalTargetRisk](../../notebooks/27_Experimental_OffsetXGB_LocalTargetRisk.ipynb) | Paired XGB input cũ vs thêm bốn raw LocalRisk24; anchor NB24 giữ riêng | 0,950904218441; +6,537812 ppm vs24 | 0,95239, tên CSV đã xác nhận | INCONCLUSIVE; control tái lập đúng nhưng gain dưới gate. Nguồn: reports/27_OffsetXGB_FULL_results_20261201.md; cell 0,3,5 |
| [28_Experimental_Curvature_LocalTargetRisk](../../notebooks/28_Experimental_Curvature_LocalTargetRisk.ipynb) | Thêm phạt độ cong vào 20 hệ số LocalRisk, giữ phần còn lại | 0,950896508875; −1,171755 ppm vs24 | 0,95239 theo ngữ cảnh, tên candidate chưa rõ | REJECT, dừng họ tinh chỉnh hiện tại. Nguồn: reports/28_FULL_results_and_branch_stop_20261201.md; cell 0,3,5 |
| [29_Experimental_LinearLeaf_LGB4](../../notebooks/29_Experimental_LinearLeaf_LGB4.ipynb) | Một thay đổi learner: constant leaves vs linear leaves, nhánh LGB4; NB24 là anchor | **Chưa có FULL trong repo đã rà** | Chưa có | Notebook/smoke đã bàn giao; chưa thể chọn giữ/loại chất lượng. Nguồn: reports/29_LinearLeaf_LGB4_Handoff.md; cell 0,3,5 |

Smoother là mô hình bù logit bằng các hàm cơ sở trơn; basis là cột biểu diễn của các hàm đó. Tăng số basis không đồng nghĩa có thêm dữ liệu độc lập. Trong chuỗi này, phần lớn learner nặng được giữ/cache, chỉ học lại smoother hoặc nhánh được đăng ký. Đối chứng control160 là **bản tái huấn luyện phương pháp**, không phải tự động đồng nhất nguyên byte với Experimental gốc. (Nguồn: reports/19, 23–28.)

<a id="ultimate"></a>
### 5.3 Notebook 30–37: Ultimate, C61/C68 và M_rebuilt

| NB/file | Ý tưởng/thay đổi | Validation hoặc điểm | Quyết định và nguồn |
|---|---|---|---|
| [30_Ultimate_Five_Ablations](../../notebooks/30_Ultimate_Five_Ablations.ipynb) | Năm arm độc lập: hierarchy, atomic-inner, constrained-meta, native-category CB, quantile-surprise; control Ultimate bốn pillar | Phiên bị ngắt; kết quả hai outer folds được NB31 đọc lại | Thí nghiệm nhiều arm được yêu cầu ở thời điểm đó; không phải một ensemble trộn cả năm. Nguồn: cell 0; reports/30_Ultimate_Five_Ablations_Plan.md, reports/31… |
| [30_Ultimate_Five_Ablations_Resume](../../notebooks/30_Ultimate_Five_Ablations_Resume.ipynb) | Thêm recovery vận hành; giữ model/driver/cache identity của 30 | Cùng thí nghiệm bị ngắt, không phải metric một kiến trúc mới | Không cộng hai file 30 thành hai chiến thắng/thí nghiệm độc lập. Nguồn: cell 0; reports/30_Timeout_Recovery_20261205.md |
| [31_H30_Partial_OOF_Audit_NoTrain](../../notebooks/31_H30_Partial_OOF_Audit_NoTrain.ipynb) | Đọc numeric cache, ghép partial OOF không fit | 279.984 held IDs, hai folds; control 0,9509900527; H33 +6,615 ppm | H32/H34 vi phạm worst-fold gate; H30/H31 chưa rõ; chọn H33 để kiểm phần còn lại, chưa promote. Nguồn: reports/31_Kaggle_Audit_Results_20261206.txt; cell 0 |
| [32_H33_Confirmation](../../notebooks/32_H33_Confirmation.ipynb) | Khóa đúng thay đổi native categories CB, kiểm các fold còn lại | Sau bốn fold: control 0,9524911621, H33 0,9524893128; confirmation folds 2/3 đều âm | Dừng promotion: không thể đạt gate 2/3 thắng confirmation dù chạy fold cuối. Full5 chưa đo. Nguồn: reports/34_H33_Confirmation_Decision_20261207.txt; cell 0 |
| [35_Champion_FullRefit_Only](../../notebooks/35_Champion_FullRefit_Only.ipynb) | Giữ fitted C61, đổi tỷ lệ test 70%refit/30%fold-average thành 100/0 | Gốc public/private 0,95158/0,94861; rerun70/30 0,95159/0,94861; 100/0 0,95167/0,94858 | Không thay C61: public tăng nhưng private giảm; metaCV cũ không xác nhận ratio production. Nguồn: reports/36_NB35_FULL_Decision_20261207.txt; cell 0 |
| [36_Champion_Balanced_Replicas](../../notebooks/36_Champion_Balanced_Replicas.ipynb) | Tăng replica có cân bằng hai cấu hình: seeds42/137 →42/137/73/181; giữ geometry weights và ratio | **Chưa có FULL trong hồ sơ**; smoke hai arm alias cùng bank một seed nên không đo gain replica | Thử nghiệm đã viết, chưa là mô hình production. Seed cũ còn chọn geometry nên không gọi chênh42/137 là thuần nhiễu seed. Nguồn: cell 0; reports/36_Balanced_Replicas_Kaggle_Handoff_20261207.txt |
| [37_Rebuild_MLDL_Blend_Champion68](../../notebooks/37_Rebuild_MLDL_Blend_Champion68.ipynb) | Nhận C68 mới; train lại M từ source; hai tỷ lệ C68/M75/25 và50/50 khóa trước | M metaOOF 0,9517736692; C68 private 0,94868;75/25 private 0,94880;50/50 private 0,94882; public blends chưa có | Giữ đúng CSV50/50 là private cao nhất đã báo có artifact; chưa có matched championOOF. Nguồn: reports/38,40; cell6,8 |

C61/C68 đến từ một nhánh Ultimate được nhận từ nguồn của nhóm, không phải đổi tên NB24. C68 nguồn là notebook tám pillar và CSV được hash xác minh trong `outputs/champion94868_drive_audit_20261207/`. M source của thành viên được nhúng trong NB37. Phần đầy đủ về source/output của hai endpoint có ở [mục 6.2](02_models.md#lineage).

### Năm arm NB30 đã đo được gì ở hai fold?

| Arm | Thay đổi | Delta pooled AUC vs control trên phần đã có |
|---|---|---:|
| H30 hierarchy | Hierarchy/Markov và unknown backoff | −2,7442 ppm |
| H31 atomic-inner | Tạo lại supervised atomic feature trong inner GLM scope | −5,7114 ppm |
| H32 constrained-meta | Thêm ràng buộc tổng hệ số residual | −41,5704 ppm |
| H33 native-cat | Khai báo raw categories cho residual CatBoost | +6,6150 ppm |
| H34 quantile-surprise | Thêm surprise theo các phân vị có điều kiện | −102,5399 ppm |

Nguồn: [reports/31_Kaggle_Audit_Results_20261206.txt](../31_Kaggle_Audit_Results_20261206.txt). Các delta chỉ trên hai fold đã xong; không phải full OOF. H33 thắng hai fold đầu không đủ để kết luận tổng quát, và confirmation về sau đã không ủng hộ promotion.

<a id="validation"></a>
### 5.4 Notebook 38–44: thử thách champion hiện tại

| NB/file | Một thay đổi/công việc | Kết quả đúng scope | Kết luận và nguồn |
|---|---|---|---|
| [38_Regularized_C68_M_Blend_Nested](../../notebooks/38_Regularized_C68_M_Blend_Nested.ipynb) | Học trọng số M bằng BCE regularized, cùng hai recipe; validation lồng đòi train lại nhiều | Có paired jobs dùng P373.312 để predict H186.656; chưa full nested OOF; phiên sau bị dừng vì chi phí 12 giờ | Đóng hướng vì chi phí, không resume chỉ để cứu cùng giả thuyết; giữ cache dùng cho NB39. Nguồn: reports/43_NB38_PARTIAL_Results_20261208.txt, reports/48_NB38_Cost_Decision_20261209.txt; cell0,6 |
| [39_Cached_Holdout_Weight_Screen](../../notebooks/39_Cached_Holdout_Weight_Screen.ipynb) | Dùng hai endpoint held predictions có sẵn; fit scalar alpha trên 5 meta-fold trong H | Fixed50 AUC0,950115658423; learned0,950079083826; −36,575 ppm;1/5fold thắng | REJECT screen; default/reference nguyênbyte NB37. Đây là conditional holdout của một cặp recipe, không OOF toàn train. Nguồn: reports/47_NB39_Holdout_Results_20261208.txt; cell0,6 |
| [40_MLDL_Margin_Calibration_Screen](../../notebooks/40_MLDL_Margin_Calibration_Screen.ipynb) | Platt crossfit trainingmargin F02e; querymargin giữ gốc | Primary pillar +2,503 ppm; secondary M +0,698 ppm | Không qua pooled/macro gate; không candidate production. Nguồn: reports/53_NB40_NB41_FULL_Results_20261209.txt; cell0,4,6 |
| [41_MLDL_RealMLP_32_Screen](../../notebooks/41_MLDL_RealMLP_32_Screen.ipynb) | RealMLP n_ens 16→32; các phần khác giữ | Primary +16,045 ppm; macro +7,000 ppm;5/10 fold thắng; secondary M −2,470 ppm | Không qua ổn định/gate dù pooled pillar tăng. Nguồn: reports/53; cell0,4,6 |
| [42_MLDL_EBM_Digit_Nominal_Screen](../../notebooks/42_MLDL_EBM_Digit_Nominal_Screen.ipynb) | Đổi cả10digit EBM continuous→nominal | Primary −422,707 ppm;1/10 fold thắng; secondary M −6,149 ppm | Loại cấu hình; control khớp NB37 sau float32, chưa thấy drift giải thích thất bại. Nguồn: reports/58_NB42_FULL_Results_20261209.txt; cell0,5,7 |
| [43_MLDL_F03a_Clean_Indicator_Screen](../../notebooks/43_MLDL_F03a_Clean_Indicator_Screen.ipynb) | Append is_clean=all(sáu flags==0) vào F03a;254→255cột | Primary −165,563 ppm;3/10 fold thắng; secondary M −17,679 ppm | Loại; không phải bằng chứng nhóm clean không thể cải thiện bằng cơ chế khác. Nguồn: reports/63_NB43_FULL_Results_20261210.txt; cell0,5,7 |
| [44_NB37_Fixed_Champion_Outer_Validation](../../notebooks/44_NB37_Fixed_Champion_Outer_Validation.ipynb) | Kiểm toàn recipe fixed50/50 trên outer-held tương thích; không học alpha | Mới outer 0,37/63 main units; C68 query xong, M chưa query cuối. C68 riêng held AUC0,950261162012; blend chưa có | PARTIAL; chưa paired championOOF. Resume cùng outer 0 là công việc đã chuẩn bị trong hồ sơ, không được lượt tài liệu này chạy. Nguồn: reports/68_NB44_Partial_Checkpoint_and_Resume_Decision_20261210.txt; cell0,2,6 |

“Primary” ở NB40–43 là so OOF **pillar thay đổi**; “secondary” là M legacy metaCV ghép các pillar còn lại từ cache. Cả hai **không là OOF C68/M champion**. Delta giữa các thí nghiệm có control riêng không được cộng thành hiệu ứng của một bản kết hợp. (Nguồn: reports/53,58,63.)

<a id="story"></a>
### 5.5 Câu chuyện phát triển và bài học

**Giai đoạn nền: giữ đúng file trước khi cải tiến.** A là Grandmaster gốc, V5.1 full-refit là một endpoint khác, B là công thức logit80/20 cố định. NB00 kiểm phép phối và việc ghép ID; NB01–09 mở các họ mô hình bổ sung. Hồ sơ của nhiều nhánh đầu chỉ chứng minh smoke, nên người mới không nên kể chúng như các mô hình đã thắng FULL. Hai reference giải thích nguồn nền; version V7.3 đã có thử inner3/inner5 nên không lặp lại như một ý tưởng mới. (Nguồn: AGENTS; experiment_log đầu; references.)

**Giai đoạn hậu-stack: cách đưa tín hiệu vào quan trọng như bản thân tín hiệu.** NB10 thay preprocessing sâu trong lõi rồi không vượt mốc. NB11 chuyển sang bổ sung trên nền đã khóa; NB12 cho thấy OOF đẹp hơn của robust density/OptMeta không chuyển thành public đẹp hơn. NB13 khai thác một số feature không nhãn ở tầng hai và đạt mốc mới lịch sử, trong khi NB14/15 cho thấy thêm họ mô hình hay meta phức tạp không tự động tốt hơn. Những nhận định về “vì sao” trong log là giả thuyết cơ chế trừ khi có ablation cô lập; không coi đó là chứng minh nhân quả. (Nguồn: experiment_history NB10–15; experiment_log mục18–22.)

**Giai đoạn Atomic/LocalRisk: dùng lại cache để cô lập thay đổi nhỏ.** NB17 thử CQ12 rồi không đủ gain. ZIP95.237 đem đến một nhánh khác gồm AtomicV2 và smoother. NB19 tạo control phương pháp có đầy đủ cache; NB20/21 rank20 thất bại; NB23 support-conditional không đủ; NB24 target-risk local có gain development đủ gate và public 0,95239. NB25–28 cho gain nhỏ/âm, giữ mốc thay vì dò tiếp tham số. Đây là lý do gọi “dừng họ tinh chỉnh hiện tại”, không gọi “bài toán đạt trần AUC”. (Nguồn: reports17–28.)

**Giai đoạn Ultimate: tăng public có thể giảm private.** NB30 thử nhiều cơ chế nhưng phải recovery vì chi phí; NB31/32 cho thấy hai fold đẹp có thể không được confirmation ủng hộ. NB35 train đủ dữ liệu không phải một phát minh mới: champion vốn đã có full refit; thay đổi chỉ là tỷ lệ phối. Public/private của thử nghiệm đi khác hướng. NB36 còn thiếu FULL. (Nguồn: reports31,34,36; NB36 cell0.)

**Giai đoạn champion hiện tại: đa dạng recipe thay vì quét hệ số.** C68 có endpoint private 0,94868. NB37 rebuild một hệ M khác họ feature/model/meta và thử hai tỷ lệ khóa trước;50/50 đạt 0,94882 theo người dùng. Các screen sau đó không đủ thay mốc. Công việc còn mở về phương pháp là validation toàn recipe tương thích; NB44 hiện mới partial. Kết quả thực tế được giữ đúng file, đồng thời giới hạn của OOF được công khai. (Nguồn: reports38,40,47,53,58,63,64,68.)

**Điều không nên kể:** “mỗi notebook sau luôn kế thừa và tốt hơn notebook trước”, “điểm OOF giữa mọi bảng so được trực tiếp”, hoặc “đã thử nhiều lần nên gain private chắc chắn có ý nghĩa thống kê”. Những câu đó đều vượt quá bằng chứng lịch sử.

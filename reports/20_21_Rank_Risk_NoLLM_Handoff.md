# H20 và H21 thử rank blending theo nhóm rủi ro

**Đã thay đường chạy GPU của NB20 bằng CPU cache-only sau NB19. Hướng dẫn hiện hành ở
[20_21_CPU_CacheOnly_Handoff.md](20_21_CPU_CacheOnly_Handoff.md). Các bước GPU bên dưới
được giữ làm lịch sử phiên cũ, không dùng để khởi chạy NB20 bản mới.**

Hai notebook này dùng mô hình tabular và thống kê, **không dùng LLM, embedding ngôn ngữ,
pretrained language model, nhãn do LLM tạo hoặc API LLM**. Nền có GLM, GBDT, EBM và
RealMLP tabular. RealMLP không phải mô hình ngôn ngữ. Source nhúng được scan imports;
phép kiểm có chủ đích `from transformers import AutoModel` đã bị guard từ chối.

Theo yêu cầu trực tiếp mới về nhiều notebook, lượt này bàn giao hai phép đối chiếu
nối tiếp, mỗi notebook một thay đổi. Không tạo một grid tuning nhiều mô hình.

## Những gì ảnh cho biết

| Tên file nhìn thấy | Public hiển thị |
|---|---:|
| great_grandmaster_xgb20_rank_blend_risk.csv | 0,95239 |
| great_grandmaster_final_residual_xgb20.csv | 0,95237 |
| great_grandmaster_final_residual_global10.csv | 0,95235 |
| great_grandmaster_final_residual_oof.csv | 0,95234 ở hai submission cùng tên |
| great_grandmaster_residual_mlp_add30.csv | 0,95227 |
| great_grandmaster_residual_mlp_wide_risk.csv | 0,95226 |
| great_grandmaster_cat_rebalance.csv | 0,95224 |
| great_grandmaster_neighborhood.csv | 0,95219 |

Chênh hiển thị giữa bản đầu và xgb20 là 20 ppm AUC. Các điểm đã làm tròn, không có
nhãn test hay score chưa làm tròn. Tên file gợi ý ưu tiên hướng rank/XGB/risk, không
cho biết chắc objective, dữ liệu, weights hoặc cách tính risk. Các file có thể khác
nhiều yếu tố; không suy ra tăng giảm nhân quả hay kết luận một họ mô hình vô ích.
Hai bài cùng tên oof không phải hai xác nhận độc lập về phương pháp.

Chưa có source/OOF/CSV của bài 0,95239. Không đồng nhất file xgb20 trong ảnh với
Experimental ZIP chỉ vì cùng điểm 0,95237. Mốc Experimental người dùng đã xác nhận
vẫn là SHA `ebe92e9dcdf17e7738273b34bdf81fc35fbed73fc25a29b28c79cf9b5147aabe`.
Không thay hoặc gộp các mốc A, B và Champion Layer-2 lịch sử.

Bản ảnh đã được sao chép trong `outputs/20_21_rank_research/source_submission_screenshot.png`;
bảng chép số nằm tại `screenshot_public_scores.csv`. Notebook không truy cập Kaggle,
không dò nhãn từ leaderboard và không tự submit.

## Notebook 20

File: `notebooks/20_Experimental_Fixed_Rank20.ipynb`.

Control là phương pháp Experimental được train lại, gồm sáu nhánh, Atomic V2 và
smoother penalty160. Chỉ thêm block postprocess:

```text
uC = midrank(control_logit) / batch_size
uX = midrank(offset_XGB_V2_logit) / batch_size
mixed = 0.8*uC + 0.2*uX
candidate_probability = empirical_quantile(control_probability, midrank(mixed))
```

Trong code, midrank dùng `(rank_average - .5)/n` và quantile nội suy trên cùng lưới đó.
Tỷ lệ20% cố định trước khi chạy, không tìm weights từ nhãn hay thử liên tiếp trên LB.
XGB vốn đã nằm trong ensemble ở trọng số24%; H20 tăng ưu tiên thứ hạng của nó, không
giới thiệu một model độc lập mới. Khôi phục thang xác suất nhằm tránh coi rank thuần
trên[0,1] là xác suất fraud. Tie dùng midrank nên không cam kết bảo toàn nguyên multiset
probability khi nhiều score hỗn hợp đồng hạng.

Source nền lấy từ notebook19/17 đã có; V2/smoother đúng hash byte ZIP. Các module
upstream gốc của người bạn chưa đủ để chứng thực binary equality. Vì vậy control có
tên reproduced; Public0,95237 không tự chuyển sang control refit. Không tuyên bố
notebook tái lập bài 0,95239 trong ảnh.

FULL chạy Outer3 seed2027 và full-refit. Các arms dùng chung toàn bộ model. L1 có5
fold trong mỗi outer fit,10fold cho full-refit, inner offset3; không thêm holdout15%
riêng. Các giới hạn meta-stack/cặpEDA lịch sử trong audit vẫn được công bố, không
gọi dataset cũ là xác nhận độc lập mới.

**Kaggle20:** gắn competition `playground-series-s6e11` và Experimental CSV gốc hoặc
`S6E11_Final_Results_95.237.zip`; chọn GPU, Internet nếu thiếu package. Nếu Kaggle đã
giải nén ZIP, notebook tìm CSV bên trong và kiểm tra SHA. Để AUTO, Run All.

Nếu có output19 hoặc20 cũ chứa runs/, gắn làm input rồi điền `REUSE_H19_OR_H20_DIR`.
Common pipeline giữ nguyên fingerprint19 nên có thể reuse cache đúng scope/source/
environment. ZIP đã giải nén phải có runs/, không chỉ CSV summary. Hỗ trợ riêng cache
L1/Cat/spline/RealMLP của NB17 bằng `REUSE_NB17_DIR` khi thật sự khớp. Không có cache
thì lần đầu vẫn có thể mất nhiều giờ; chưa benchmark FULL20 tại local.

Output chính trong `/kaggle/working/h20_rank20/`:

- `submission_h20_global_rank20.csv`: ứng viên thử H20, chưa có public score.
- `submission_control_reproduced.csv`: control cùng phương pháp, không phải CSV gốc.
- `payload_oof.csv`, `payload_test.csv`, `payload_manifest.json`: đầu vào cho21.
- `results_h20.zip`: toàn bộ bằng chứng và prediction cache cần đem về/gắn cho21.
- `submission.csv`: nguyên byte Experimental gốc0,95237, không phải candidate mới.

## Notebook 21

File: `notebooks/21_Experimental_Conditional_Rank20.ipynb`.

Control là global rank20 của H20. **Chỉ đổi phạm vi tính rank/quantile**, giữ tỷ lệ20%:

```text
risk_group = 2*(cvv_retry_count > 0) + any(six provided risk flags)
```

Có bốn nhóm từ hai điều kiện binary. Mỗi nhóm đủ512 hàng dùng rank80/20 và probability
mapping riêng; nhóm nhỏ giữ nguyên Experimental-method. Ngưỡng512 và công thức nhóm
khóa trước khi xem nhãn. SMOKE dùng ngưỡng8 để kiểm tra nhánh kỹ thuật trên mẫu nhỏ.
Group dựa predictor có sẵn; không phải classifier/LLM phân loại mức rủi ro.

Đây là giả thuyết rằng calibration/ranking giữa các vùng risk khác nhau cần được giữ
riêng. Không có bằng chứng nó tốt hơn global rank trước khi chạy FULL; suffix risk
trong ảnh chỉ gợi hướng, không phải xác nhận công thức này.

**Kaggle21:** sau khi20 hoàn tất, gắn `results_h20.zip` và competitionCSV; chọn CPU,
để AUTO và Run All. Không cần train lại, không cần GPU hoặc ZIP95.237 riêng. Gói20 phải
đủ ba outer folds và test. Gói smoke hoặc partial bị từ chối trong FULL21.

H21 kiểm tra hash payload, ID/nhãn/riskgroups với competitionCSV, assignment seed2027,
fit/held certificates, rồi tái tính global rank20 để kiểm tra khớp trước khi chấm.
Các kiểm tra này chứng minh tính nhất quán artifact; không thay thế việc chạy lại
model nếu cần xác minh quá trình fit.

Output trong `/kaggle/working/h21_conditional_rank20/`:

- `submission_h21_conditional_rank20.csv`: ứng viên H21.
- `submission_h20_global_rank20.csv`: đối chứng H20 tái tính từ payload.
- `oof_predictions.csv`, `test_predictions.csv`, `fold_metrics.csv`, diagnostics nhóm.
- `results_h21.zip`: gói đem về cùng results_h20.zip.
- `submission.csv`: vẫn là nguyên byte Experimental gốc0,95237.

## Leakage, metric và quy tắc quyết định

Rank/CDF của OOF chỉ được tính **trong từng outer-held batch riêng**. Không tính rank
trên toàn OOF concatenated vì score các fold khác có thể đến từ model đã học nhãn
của hàng đang chấm. Test xử lý riêng trên batch test không nhãn. Các phép biến đổi
phụ thuộc batch, không phải suy luận độc lập từng hàng.

Lưu pooled AUC, macro fold AUC, delta từng fold, AP, LogLoss và paired placement/DeLong
CI có điều kiện trên fixed scores. Không gọi CI là toàn bộ bất định refit/selection
hoặc xác suất thắng Private. Đây là development trên dataset đã được nghiên cứu.

Gate cho mỗi đối chiếu: pooled>=10ppm, macro>=5ppm, ít nhất2/3fold dương, worstfold>=−25ppm,
deltaLogLoss<=2e−6, deltaAP>=−1e−4. H21 thêm điều kiện không giảm pooledAUC so Experimental-
method. Không đổi ngưỡng hoặc weights sau khi xem kết quả. SMOKE/partial không chọn
winner; không đủ bằng chứng thì INCONCLUSIVE. Bài gốc được giữ riêng, không tự promote.

## Kiểm tra local thực sự đã chạy

Lệnh qua `notebooks/run_smoke.py --timeout 300`, mỗi notebook trong process CPU mới:

| Notebook | Runner thời gian lần cuối | Dữ liệu | Trạng thái |
|---|---:|---|---|
|20|1,742giây|2048train thật/34fraud,2fold,512prediction test thật|PASS kỹ thuật|
|21|1,082giây|payload20:2048OOFproxy,512testpredictionthật|PASS kỹ thuật, khôngtrain|

Phần Atomic V2/SciPy smoother và rank transforms chạy thật trong20. L1 và sáu nhánh
nặng ở OOF smoke là proxy; không dùng score mẫu để chọn mô hình. Prediction test
smoke lấy từ Experimental và offset-XGBV2 thật trong ZIP, có manifest provenance.
Fixture payload21 trong smoke_inputs/ ghi modeSMOKE và không được dùng cho FULL.

Đã kiểm tra thực tế: identity, permutation, ties, small-group fallback; đổi score
fold khác không ảnh hưởng fold hiện tại; đổi nhãn held không đổi rank; chặn import LLM;
FULL ngoài Kaggle bị từ chối; OOF ID/y/fold/coverage khớp; mọi submission512ID đúng
schema/thứtự/range/finite; CRCZIP hợp lệ; candidate được đọc lại và tái tính đúng từ
512vector thật; submission mặc định giữ nguyên byte fixture. Notebook lưu output
SMOKE đã chạy.

Heavy FULL20, FULL21 trên699960OOF, cache reuseFULL và visual notebook viewer
**NOT_RUN**. Không có independent agent review mới. Không có KaggleCLI/API/browser,
push hoặc submit. Source/data gốc được giữ nguyên.

Evidence: `outputs/20_21_rank_research/smoke_final_verification.json`, execution
records/stdout/stderr20/21, source/builder/verifier; output thực trong
`outputs/smoke/20_Experimental_Rank20/` và `outputs/smoke/21_Conditional_Rank20/`.

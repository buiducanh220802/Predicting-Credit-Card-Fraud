# 13. Từ điển và nguồn lý thuyết

**[Kiến thức nền]** Các thuật ngữ được định nghĩa ở lần dùng trong bài; bảng này để tra nhanh. Công thức và lab là diễn giải dạy học, không giả là lần chạy model gốc.

Mục lục: [Từ điển](#terms) · [Nguồn](#sources) · [Lưu ý về version](#versions). [Lộ trình](00_START_READING.md), [kiểm chứng](99_full_verification_log.md).

<a id="terms"></a>
## Từ điển

| [Kiến thức nền] Thuật ngữ | Nghĩa trong giáo trình |
| --- | --- |
| Feature / design matrix | Đặc trưng và ma trận các cột số thực sự đưa vào model; không đồng nghĩa chỉ raw CSV. |
| Margin / logit / sigmoid | Margin là score chưa sigmoid; logit(p)=log(p/(1−p)); sigmoid đổi score về0–1. |
| BCE / log loss | Loss xác suất nhị phân; không đồng nghĩa ROC-AUC. |
| ROC-AUC | Tỷ lệ cặp khác nhãn được xếp đúng, tính nửa điểm khi hòa; không chọn threshold0.5. |
| Gradient / Hessian | Đạo hàm bậc nhất / bậc hai của loss theo margin trong các lab nhị phân. |
| Leaf / split / gain | Lá là nhóm cuối của cây; split chia nhóm; gain là lợi ích giảm objective theo quy tắc thuật toán. |
| Histogram / bin | Gom giá trị thành khoảng rồi cộng thống kê; không phải mô hình EBM. |
| Leaf-wise / symmetric tree | Ưu tiên lá có split tốt / dùng cùng điều kiện tại mọi nhánh của cùng tầng. |
| Offset / base_margin / baseline | Điểm nền cấp vào quá trình học; quy tắc cộng lại khi predict tùy API. |
| Regularization / L1 / L2 | Hạn chế độ tự do bằng penalty; L1 theo trị tuyệt đối, L2 theo bình phương hệ số. |
| Cross-fitting / OOF | Mỗi dòng nhận biến đổi hoặc prediction được fit từ một phần khác; phải ghi scope cụ thể. |
| Outer / inner fold | Vòng kiểm định ngoài / các split nội bộ nằm trong phần được phép train của vòng ngoài. |
| Meta-model / stacking | Học từ các score nền; khác base model học từ đặc trưng giao dịch. |
| Simplex / SLSQP | Ràng buộc weights không âm, tổng1 / thuật toán tối ưu có ràng buộc source dùng. |
| Platt calibration | Logistic một input score; không trực tiếp thêm raw feature hoặc tự nâng AUC đơn điệu. |
| Seed averaging / bagging | Trong dự án thường average theo seed; không tự đồng nghĩa bootstrap sampling cổ điển. |
| Fold average / full refit | Mean test qua các fit CV / fit model cuối trên toàn train; hai policies khác nhau. |
| Leakage / selection optimism | Thông tin validation đi vào học / điểm winner có thể lạc quan vì đã chọn theo noise. |
| Paired bootstrap | Resample cùng các chỉ số cho hai predictors; vẫn có điều kiện trên predictions đã có. |
| Ablation / LOO model | Thử bỏ một thành phần để đo marginal effect; ở đây LOO model không bỏ một row. |
| Transductive không nhãn | Dùng phân phối/vocabulary x của cả train+test; phải phân biệt với dùng nhãn test. |
| Serialization / artifact | Lưu đối tượng/model hoặc kết quả trung gian để truy vết; có final CSV chưa đủ tái tạo mọi coefficient. |

<a id="sources"></a>
## Nguồn đối chiếu thuật ngữ/API

**[Kiến thức nền]** Đã mở tài liệu chính thức ngày13/12/2026 để đối chiếu các điểm API dưới đây. Không lấy version website hiện tại làm pin package của một run lịch sử.

- [Sklearn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression): logistic classifier và dạng mục tiêu.
- [Sklearn TargetEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html): khác biệt fit_transform/cross-fitting và fit().transform().
- [Sklearn SplineTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html): B-spline basis, knots, include_bias.
- [Sklearn histogram boosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting): họ HGB độc lập và categorical support.
- [LightGBM Features](https://lightgbm.readthedocs.io/en/stable/Features.html): histogram và leaf-wise growth.
- [XGBoost Intercept](https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html): base_margin theo dòng và thang margin.
- [XGBoost Prediction](https://xgboost.readthedocs.io/en/stable/prediction.html): native early-stopping prediction và iteration_range.
- [CatBoost common parameters](https://catboost.ai/docs/en/references/training-parameters/common): SymmetricTree, one_hot_max_size, boosting_type.
- [CatBoost baseline format](https://catboost.ai/docs/en/concepts/input-data_baseline): baseline dùng RawFormulaVal.

<a id="versions"></a>
## Giới hạn version và chứng cứ

**[Từ repo]** Mọi giá trị hyperparameter hoặc điểm lịch sử trong giáo trình lấy từ code/log/manifest của workspace, không từ default website hiện tại. Source có tham số không truyền tường minh; default có thể phụ thuộc package/device. Những phần đó được ghi thiếu pin thay vì tự điền số.

**[Từ repo]** Đặc biệt V1 comment nói Natural cubic spline nhưng lời gọi chỉ có SplineTransformer degree3 và linear extrapolation. Các report giải thích quantile-tail cần đọc đúng như lịch sử/giả thuyết; không biến chúng thành bằng chứng constructor V1 đã truyền knots=quantile. V3 truyền rõ uniform/quantile trong fit scope. Nguồn: V1 cell 7 dòng 74–80; V3 cell 10 dòng 145–151.

**[Từ repo]** Các nguồn gốc có thể đọc offline trong evidence/source_views; source_manifest lưu quan hệ tới notebook/cell gốc. Các file nguồn không được import/train trong lượt dạy học này. [Full verification](99_full_verification_log.md) phân biệt source checks, toy calculations và artifact thật.

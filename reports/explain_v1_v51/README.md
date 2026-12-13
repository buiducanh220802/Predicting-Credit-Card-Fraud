# Bộ giải thích V1 → V3 → V5.1

Mục lục: [Đọc theo nhu cầu](#read) · [Phạm vi và kết luận](#scope) ·
[Hình và cách tái lập](#figures) · [Nguồn và đường dẫn](#sources) · [Bàn giao](#delivery).

Bộ này phục vụ hiểu mô hình và thuyết trình, được viết bằng tiếng Việt từ source/output có
trong dự án. Các phần giải thích cơ chế, sự thật quan sát và suy luận thiết kế có nhãn riêng.

<a id="read"></a>
## Đọc theo nhu cầu

| File | Dùng khi nào? |
|---|---|
| [00_version_map.md](00_version_map.md) | Tra vị trí từng notebook/nhánh; bản đã chốt ở bước trước được giữ nguyên |
| [01_overview.md](01_overview.md) | Đọc trước để nắm câu chuyện, metric và các giới hạn chính |
| [02_data.md](02_data.md) | Hiểu schema, encoding, feature, fold, seed và scope dùng nhãn |
| [03_models.md](03_models.md) | Học cơ chế từng họ mô hình và kỹ thuật, đối chiếu config thật |
| [04_version_by_version.md](04_version_by_version.md) | Đi end-to-end từng phiên bản, từ input tới CSV, rồi nối hạn chế với thay đổi tiếp theo |
| [05_limitations_and_future.md](05_limitations_and_future.md) | Biết các thử nghiệm chưa giúp và hướng kiểm chứng tiếp |
| [06_presentation_kit.md](06_presentation_kit.md) | Dàn ý slide, hai kịch bản nói, hỏi đáp và những điều tránh khẳng định |
| [07_glossary.md](07_glossary.md) | Tra thuật ngữ A–Z |
| [08_inconsistencies_and_gaps.md](08_inconsistencies_and_gaps.md) | Xem mọi điểm chưa rõ, mâu thuẫn và cách giải quyết |
| [99_verification_log.md](99_verification_log.md) | Xem nguồn đã đối chiếu và kết quả kiểm cuối |

**[Suy luận]** Nếu chuẩn bị nói ngay, đọc 01 → 04 → 06 → 08; nếu học để hiểu sâu, đi lần
lượt từ dữ liệu qua cơ chế. Kịch bản là bản thảo lời nói, không phải deck PowerPoint đã dựng.

<a id="scope"></a>
## Phạm vi và ba kết luận quan trọng

**[Sự thật từ repo]** Luồng chuẩn là **Frozen V1 → V3 research → V5.1 full refit**.
V3 được phát hành trong thư mục tên V2; điều này được đối chiếu bằng notebook/artifact và
submission cùng byte. V5.1 dùng bank V3. NB37 thuộc họ C68/M khác.
Nguồn: `reports/V1_V3_V51_Canonical_Flow_20261213.md`;
`outputs/v3_to_v51_lineage_20261213/lineage_audit.json`.

**[Sự thật từ repo]** V5.1 thay cách tạo test bằng fit toàn train; tầng phối vẫn học từ OOF
(out-of-fold, dự đoán ngoài fit base) của V3. Public được ghi là **0,95123**, nhưng chưa có
OOF riêng xác nhận toàn policy full refit. Nguồn: `references/V5_01_Full_Refit.ipynb`,
cells5,10–12; `version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb`, cell0.

**[Sự thật từ repo]** Raw-scratch V3 chưa tự export đầy đủ bank NPY/NPZ/manifest mà V5.1
cần. Đường restore có bank lịch sử; đường nối raw-scratch cần bridge export rõ contract.
Nguồn: notebook V3 gốc trong `outputs/v3_to_v51_lineage_20261213/sources/`, cells7,9,21;
V5.1 cell5. Không biến khoảng trống này thành lời hứa “Run All là tái lập hoàn toàn”.

**[Kiến thức nền]** Kiểm source và prediction giúp xác nhận đang nói đúng mô hình. Nó khác
với chạy lại huấn luyện, chứng minh gain ngoài fit hay triển khai model cho giao dịch mới.

<a id="figures"></a>
## Hình minh họa và cách tái lập

Các hình dùng dữ liệu thật đã lưu; không dùng biểu đồ để điền một điểm CV chưa tồn tại:

- [CV legacy và public](figures/01_cv_public.png): tách hai phạm vi; V5.1 để thiếu OOF riêng.
- [Trọng số V3](figures/02_v3_weights.png): weight, chưa phải ablation gain.
- [Tương quan OOF](figures/03_v3_oof_correlation.png): tính lại từ rank array gốc.
- [Fold V1/V3](figures/04_v1_v3_folds.png): các fold đã fit, chưa phải CI toàn nghiên cứu.

Nguồn mỗi số được ghi trong các chương và [_evidence/full/facts.json](_evidence/full/facts.json).
Script [make_figures.py](figures/make_figures.py) cần Python với NumPy và Pillow, đọc facts
đã đóng gói nên không cần train model hay tải input Kaggle để vẽ lại. Trên Windows script
dùng Arial từ thư mục font hệ thống; nếu chạy hệ khác cần thay đường dẫn font phù hợp.

Kiểm sâu bằng [verify_full_package.py](_evidence/full/verify_full_package.py) còn cần pandas,
các source/input/ZIP đúng vị trí trong workspace và Downloads. Chạy từ gốc repo:

```powershell
& $pyExplain reports/explain_v1_v51/figures/make_figures.py
& $pyExplain reports/explain_v1_v51/_evidence/full/verify_full_package.py
& $pyExplain reports/explain_v1_v51/_evidence/full/package_bundle.py
```

`$pyExplain` là đường dẫn Python của môi trường có các package vừa nêu. Lượt bàn giao dùng
runtime Python sẵn có của Codex; không cài thêm thư viện và không truy cập Kaggle.

<a id="sources"></a>
## Nguồn và tính di chuyển của gói ZIP

**[Sự thật từ repo]** Mọi path source trong nội dung mặc định tính từ
`D:/Antigravity_S6E11`, trừ path Downloads ghi tuyệt đối. Cell được đánh từ **0**, tính cả
Markdown. Cú pháp `archive.zip::member/path` chỉ một member đã đọc trong archive.

ZIP chứa bộ giải thích, figures, script và evidence tạo cho bộ này. Thư mục
`_evidence/tmp_final95237/` là bản giải nén tạm có kiểm của archive kết quả mà prompt yêu
cầu đọc; không được coi mọi file trong đó là bước canonical. Các dữ liệu lớn/bank/ZIP nguồn
ở ngoài thư mục tài liệu không được sao chép thêm vào gói này. Muốn audit lại nguồn cần giữ
workspace cùng Downloads, không chỉ giải nén báo cáo trên một máy trống.

Không sửa các notebook, CSV, log có sẵn hay bản đồ Step1. Kiểm hash bảo toàn nguồn nằm trong
[verification log](99_verification_log.md) và JSON chi tiết của nó.

<a id="delivery"></a>
## Bàn giao và phần còn thiếu bằng chứng

**[Sự thật từ repo]** Không tìm thấy `pandoc` trong PATH nên bỏ qua Word theo prompt, không
cài thêm gì. ZIP cuối ở `D:/Antigravity_S6E11/reports/explain_v1_v51.zip`.
Danh sách **mọi đường dẫn tuyệt đối** của file trong bộ bàn giao, gồm script/evidence,
ở [_evidence/full/created_paths_final.txt](_evidence/full/created_paths_final.txt).
Kiểm CRC và nội dung archive ở [_evidence/full/bundle_verification.json](_evidence/full/bundle_verification.json).

Những mục chưa xác nhận được giữ rõ trong [08](08_inconsistencies_and_gaps.md): header của
**0,94843** trên ảnh; OOF của policy full refit và matched OOF của B; output ZIP gốc các
run V5.3–V5.6; bridge export và fitted objects/environment phục vụ tái lập. Chúng không cản
việc học cơ chế và trình bày các kết quả đã có nguồn.

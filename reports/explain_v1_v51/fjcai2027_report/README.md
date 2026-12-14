# Báo cáo LaTeX theo FJCAI2027-Template

Mục lục: [Overleaf](#overleaf) · [Nội dung](#noi-dung) · [Chỉnh sửa](#chinh-sua) ·
[Mẫu và nguồn](#mau-va-nguon) · [Kiểm chứng](#kiem-chung).

<a id="overleaf"></a>
## Dùng trên Overleaf

1. Chọn **New Project → Upload Project**, tải ZIP báo cáo lên.
2. Đặt **main.tex** làm tài liệu chính.
3. Chọn compiler **XeLaTeX**, sau đó Recompile.

`main.tex` và `IEEEtran.cls` nằm ngay thư mục gốc của ZIP. Không cần chạy Python, BibTeX,
train mô hình, tài khoản Kaggle hoặc dữ liệu ngoài để biên dịch báo cáo. Các package LaTeX
được môi trường Overleaf cung cấp.

<a id="noi-dung"></a>
## Nội dung đã chuyển thành báo cáo

Báo cáo giữ tiếng Việt của bộ tài liệu gốc và tập trung vào luồng **V1 → V3 → V5.1**:

- Phạm vi bằng chứng, dữ liệu, mất cân bằng và ROC-AUC.
- Raw/key/feature, target encoding, smoothing, frequency, spline và kiểu dữ liệu.
- GLM, LightGBM, XGBoost, CatBoost, offset, multi-seed, meta và Platt.
- Pipeline từng phiên bản, rounds, kết quả OOF/public và các screen không được giữ.
- Giới hạn đánh giá, tái lập và hướng kiểm chứng tiếp.
- Phụ lục bảng thay đổi, cấu hình, tương quan và thuật ngữ.

Đây là bản báo cáo chi tiết có phụ lục, không tự áp một giới hạn trang chưa được người dùng
chỉ định. Kết quả lịch sử giữ nhãn đúng phạm vi, không gán OOF V3 thành OOF riêng V5.1.

<a id="chinh-sua"></a>
## File cần chỉnh

| File/thư mục | Nội dung |
|---|---|
| `main.tex` | Tiêu đề, tác giả, tóm tắt, thứ tự các phần |
| `preamble.tex` | Bố cục kế thừa template và thiết lập Unicode |
| `sections/` | Nội dung báo cáo và phụ lục |
| `references.tex` | Tài liệu tham khảo, chủ yếu nguồn notebook/artifact của dự án |
| `data/` | Số liệu và mã hình có thể sửa |
| `figures/` | Bốn PNG gốc để tham chiếu hoặc thay cho biểu đồ native |
| `evidence/` | Bản sao nguồn chính, manifest, summary và facts |
| `template_original/` | Template gốc để đối chiếu |
| `verification/` | Kết quả biên dịch, kiểm nguồn và kiểm ZIP |

Điền tên thật, đơn vị và email vào `\author{...}` trong `main.tex`. Có thể dùng
`\IEEEauthorblockN` và `\IEEEauthorblockA` theo ví dụ của mẫu. Bản hiện tại không tự gán
tác giả và đã bỏ tên/email minh họa của template khỏi bài viết.

Nếu biên dịch trên máy có TeX Live/MiKTeX:

```text
latexmk -xelatex main.tex
```

Hoặc chạy `xelatex main.tex` hai lần để cập nhật tham chiếu. Không chọn pdfLaTeX cho bản
Unicode này. Python chỉ phục vụ tái tạo dữ liệu và đóng gói tại workspace gốc.

<a id="mau-va-nguon"></a>
## Mẫu và bằng chứng

Mẫu sử dụng đúng archive `D:/Antigravity_S6E11/FJCAI2027-Template.zip`.
`IEEEtran.cls` sao nguyên byte, cùng các tùy chọn `9pt, conference, a4paper, compsocconf`.
Giữ nguyên kích thước trang, lề, khoảng cách header/footer, voffset và cỡ chữ tiêu đề của
mẫu. Các thay đổi tương thích được liệt kê trong [TEMPLATE_CHANGES.md](TEMPLATE_CHANGES.md).

Header sự kiện được chép từ template, không được dùng làm một xác minh độc lập về lịch
hội thảo. Ngôn ngữ báo cáo giữ tiếng Việt theo tài liệu đang làm. Những đoạn tiếng Anh
minh họa nội dung trong mẫu đã được thay bằng phân tích của dự án.

Nguồn và cell định vị trong [SOURCES.md](SOURCES.md) và `references.tex`. Các file LaTeX
dùng asset tương đối bên trong ZIP. Đường dẫn workspace trong tài liệu tham khảo phục vụ
truy nguyên nguồn; chúng không phải input bắt buộc lúc biên dịch.

<a id="kiem-chung"></a>
## Kiểm chứng và phạm vi

Bộ kiểm LaTeX của Codex xác nhận biên dịch thành công; receipt ở
`verification/desktop_compile.json`. Tool này không xuất PDF ra thư mục, vì vậy ZIP bàn
giao là project nguồn, người dùng tạo PDF bằng Overleaf hoặc XeLaTeX.

`verification/package_checks.json` ghi kiểm class/lề mẫu, asset, citation, dữ liệu chart,
bảo toàn nguồn và ZIP CRC. Không huấn luyện lại V1/V3/V5.1 trong lượt tạo báo cáo.

Bộ slide LaTeX và các ZIP báo cáo đã bàn giao trước đó giữ nguyên.

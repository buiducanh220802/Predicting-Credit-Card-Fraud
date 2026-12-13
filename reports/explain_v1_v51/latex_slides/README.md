# Slide LaTeX: Frozen V1 đến V5.1

Gói này gồm **15 slide chính và 7 slide phụ lục**, tiếng Việt, tỷ lệ 16:9.
`main.tex` là tài liệu chính. Bảng và sơ đồ là mã LaTeX/TikZ. Các biểu đồ chính đọc CSV
trong `data/`, nên có thể sửa giá trị và biên dịch lại.

## Dùng trên Overleaf

1. Chọn **New Project → Upload Project** và tải file ZIP lên.
2. Chọn tài liệu chính **main.tex**.
3. Trong Settings/Menu, chọn compiler **XeLaTeX** rồi Recompile.

ZIP đặt `main.tex` ngay ở thư mục gốc để Overleaf nhận đúng tài liệu chính.
Không cần tài khoản Kaggle, dữ liệu train hoặc huấn luyện lại để biên dịch slide.

## Chỉnh nội dung

- `main.tex`: nội dung từng slide, các bảng, sơ đồ và ghi chú `\speak{...}{...}`.
- `style.tex`: màu, font, cỡ chữ, vị trí footer.
- `data/generated.tex`: số đếm và kết quả đã lấy từ nguồn được kiểm.
- `data/weights.csv`, `folds.csv`, `cv_public.csv`: dữ liệu biểu đồ.
- `data/correlation_tikz.tex`: heatmap TikZ có thể chỉnh từng ô/chữ.
- `images/`: bốn hình tham chiếu gốc, có thể dùng thay chart bằng `\includegraphics`.
- `SOURCES.md`: nguồn theo mã S01–S12, đúng đường dẫn/cell/member ZIP.
- `speaker_notes.md`: gợi ý nói cho từng slide và cách dùng bản rút gọn.

Điền tên vào `\author{...}` trong `main.tex` nếu cần, rồi thêm `\insertauthor` ở trang bìa
tại vị trí muốn hiển thị. Bản mặc định không tự gán tên tác giả hay trường học.

Font ưu tiên TeX Gyre Heros. Nếu máy không có, source tự thử Arial rồi Latin Modern Sans.
Không cần tải font độc quyền lên Overleaf. Font thay đổi có thể làm khác ngắt dòng, nên xem
lại PDF sau khi đổi font hoặc sửa nội dung.

## Ghi chú thuyết trình và phụ lục

Mặc định PDF chỉ có slide. Trong `style.tex`, đổi `hide notes` thành `show notes` để Beamer
thêm trang ghi chú. Nguồn và lời dẫn cũng nằm trong từng lệnh `\speak` của `main.tex`.

Phần chính kết thúc ở slide 15. Sau `\appendix` là:

- A: raw, key, feature và kiểu dữ liệu.
- B: Target Encoding và smoothing.
- C: Early Stopping (ES).
- D: meta và calibration.
- E: cấu hình full refit.
- F: tương quan OOF.
- G: nguồn và giới hạn kiểm chứng.

## Biên dịch trên máy cá nhân

Nếu đã có TeX Live hoặc MiKTeX với XeLaTeX:

```text
latexmk -xelatex main.tex
```

Hoặc chạy `xelatex main.tex` hai lần. Với Tectonic đã có sẵn:

```text
tectonic --keep-logs --outdir build main.tex
```

Không dùng pdfLaTeX cho project Unicode này. Các package dùng trong source: beamer,
fontspec, iftex, amsmath, amssymb, booktabs, array, graphicx, tikz, pgfplots.

`prepare_data.py` chỉ cần Python chuẩn để chuẩn bị lại chart từ repo gốc. Nó phụ thuộc
đường dẫn workspace và chỉ phục vụ người phát triển; Overleaf không chạy script này.
Các file đã sinh trong ZIP là đủ để compile độc lập.

## Phạm vi kết quả

V3 research từng được archive dưới tên release V2. V5.1 giữ bộ thành viên của V3, học phối
từ OOF V3 và tạo test mới bằng full refit. Bộ này giữ rõ giới hạn: chưa có OOF riêng xác nhận
toàn bộ full-refit policy và chưa xác minh vai trò cột 0,94843 trên ảnh thiếu header.
Nguồn số và đánh giá nằm trong `SOURCES.md`, không tự suy điểm còn thiếu.

Tình trạng biên dịch và kiểm gói nằm trong `verification/package_checks.json`.

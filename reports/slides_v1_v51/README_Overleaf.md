# Hướng dẫn biên dịch trên Overleaf — Bộ slide Frozen V1 → V3 → V5.1

## 1. Cấu trúc gói upload

Nén sẵn tại `reports/slides_v1_v51_overleaf.zip` với cấu trúc phẳng ngay từ gốc ZIP:

- `main.tex` — Tài liệu chính (20 slide chính + 3 slide phụ lục A1–A3, **ẩn ghi chú** khi trình chiếu).
- `main_notes.tex` — Phiên bản **kèm ghi chú diễn giả** (`\setbeameroption{show notes on second screen=right}`) để luyện tập hoặc in kèm phần nguồn trích dẫn.
- `theme_purple.tex` — Giao diện Beamer tím (16:9, `Madrid`, font Latin Modern Sans, footer 2 phần gọn gàng).
- `sections/01_cover_overview.tex` .. `sections/07_appendix.tex` — 7 tệp nội dung theo đúng 10 phần của bài trình bày.
- `figures/` — 7 biểu đồ PNG 300 DPI sinh từ dữ liệu thật (`fig0_eda_signals.png` .. `fig6_rejected_branches.png`) kèm `make_figures.py` và bảng dữ liệu trích xuất trong `figures/data/`.
- `00_story_outline.md`, `99_verification_log.md`, `TODO.md` — Dàn ý cấu trúc, nhật ký đối chiếu nguồn và các mục thiếu số liệu/mâu thuẫn.

## 2. Cách upload và biên dịch trên Overleaf

1. Đăng nhập Overleaf → chọn **New Project → Upload Project** → tải tệp `slides_v1_v51_overleaf.zip` lên.
2. Mở **Menu** (góc trên bên trái):
   - **Main document:** chọn `main.tex` (hoặc `main_notes.tex` nếu muốn xem ghi chú diễn giả).
   - **Compiler:** bắt buộc chọn **`XeLaTeX`** (hoặc `LuaLaTeX`) để `fontspec` nạp font `lmsans10-*.otf` và hiển thị đầy đủ dấu tiếng Việt. **Không dùng `pdfLaTeX`.**
3. Bấm **Recompile** để xuất PDF.

## 3. Điền thông tin nhóm ở trang bìa (`% TODO`)

Mở `sections/01_cover_overview.tex` (Slide 1), sửa trực tiếp:
- Tên môn học, đơn vị/năm nếu cần.
- Bảng thành viên nhóm (Họ tên, MSSV, Vai trò chính, % đóng góp).

## 4. Tái lập biểu đồ và kiểm tra tĩnh

- Trên máy Windows local hiện chưa cài `xelatex`/`tectonic`, nên gói đã được kiểm tra tĩnh tự động (ngoặc, môi trường, escape `&`/`_`/`%`, số cột `tabular`, tồn tại file/ảnh, 40/40 đối chiếu nguồn) bằng `verify_slides.py`.
- Có thể chạy lại `python figures/make_figures.py` bằng Python chuẩn để tái tạo cả 7 biểu đồ từ `data/train.csv` và các JSON/ZIP gốc.

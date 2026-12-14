# Beamer tím, bám đúng 06_presentation_kit

Mục lục: [Mở và biên dịch](#compile) · [Nội dung](#content) · [Chỉnh sửa](#edit) ·
[Mẫu và nguồn](#sources) · [Kiểm tra](#checks).

<a id="compile"></a>
## Mở và biên dịch

- Xem ngay bản dựng bằng `slides.pdf` trong ZIP.
- Trên Overleaf: **New Project → Upload Project → chọn main.tex → compiler XeLaTeX → Recompile**.
- Nếu máy có TeX Live/MiKTeX: `latexmk -xelatex main.tex`.

Project có đúng **15 frame**, tỷ lệ 16:9. Chỉ có `main.tex` là tài liệu chính. Không cần
Python hoặc dữ liệu Kaggle để compile; mọi asset đều nằm trong gói.

<a id="content"></a>
## Nội dung và cách đối chiếu với kit

`06_presentation_kit.md` là nguồn quyết định thứ tự, ý chính, hình minh họa và ghi chú.
Trang đầu đồng thời là slide câu hỏi nghiên cứu, dùng bố cục bìa tím của mẫu. Không thêm
một trang bìa riêng hoặc phụ lục vào deck chính.

Xem [KIT_MAPPING.md](KIT_MAPPING.md) và `kit_mapping.json` để đối chiếu đủ 15 hàng của kit.
Đặc biệt:

- Slide 9 có **cả trọng số và tương quan OOF**.
- Slide 10 có **fold AUC cùng so sánh OOF/public V1–V3**.
- Slide 12 có **bảng rounds và đường sigmoid minh họa**.
- Slide 13 tách **OOF legacy/public**, giữ rõ thiếu OOF riêng V5.1 và header chưa xác minh.
- Slide 15 có **ba kết luận và một hướng thí nghiệm tiếp**, không hứa gain mới.

Bản kit gốc giữ nguyên byte trong `notes/06_presentation_kit.md`, gồm kịch bản 10/5 phút,
30 câu hỏi và trả lời, 8 điều tránh khẳng định. Thời lượng từng trang giữ theo kit, là kế
hoạch tập nói chứ chưa phải thời gian đo thực tế.

<a id="edit"></a>
## Chỉnh sửa

| File | Chỉnh gì? |
|---|---|
| `main.tex` | Nội dung từng frame, sơ đồ, ghi chú nói và nguồn |
| `theme_purple.tex` | Font, màu, header, block bo góc/bóng, footer |
| `data/` | Số liệu CSV và hình native PGFPlots/TikZ |
| `figures/` | Các PNG gốc của kit để tham chiếu |
| `notes/06_presentation_kit.md` | Kit nguyên văn để ôn và đối chiếu |
| `SOURCES.md` | Mã nguồn S01–S12 và phạm vi số liệu |

Mỗi frame có `\speak{lời dẫn}{nguồn}`. Mặc định `hide notes` để PDF vẫn có 15 trang.
Muốn in trang ghi chú để tập, đổi thành `show notes` trong theme; bản có notes sẽ thêm
trang ghi chú sau slide và không phải PDF chính đã bàn giao.

<a id="sources"></a>
## Mẫu và nguồn

Hình thức được **dựng lại bằng Beamer từ PDF `draft.pdf` người dùng gửi**:

- Khổ 453,543 × 255,118 pt, tỷ lệ 16:9.
- Latin Modern Sans, tiêu đề đậm trắng trên nền tím.
- Tím chính `#662378`, tím block `#9753A6`, nền block `#F2EBF5`.
- Block bo góc có bóng, footer hai vùng và bộ đếm trang.

Do đầu vào là PDF, đây là một bản dựng lại có thể chỉnh sửa, không phải file `.tex/.sty`
gốc của mẫu. Nội dung bảo hiểm trong PDF chỉ làm tham chiếu hình thức. Thông tin trường
học/tác giả trong PDF mẫu không được tự gán làm thông tin của báo cáo gian lận.

Nguồn số liệu và giới hạn kết luận giữ như kit. Các biểu đồ chính là mã native để chữ rõ
hơn khi đặt cạnh nhau; backing data khớp hình PNG gốc.

<a id="checks"></a>
## Kiểm tra

PDF xuất trực tiếp từ mã Beamer bằng Tectonic/XeTeX, được render từng trang để kiểm hình.
`verification/package_checks.json` ghi kiểm kit, trang/font/màu, source, chart data và ZIP.
Không huấn luyện lại model và không sửa kit hoặc các bản bàn giao trước.

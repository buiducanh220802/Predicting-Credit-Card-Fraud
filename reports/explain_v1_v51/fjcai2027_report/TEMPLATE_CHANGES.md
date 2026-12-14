# Đối chiếu mẫu FJCAI2027 và phần tương thích

Mục lục: [Giữ nguyên](#giu-nguyen) · [Điều chỉnh](#dieu-chinh) · [Nội dung](#noi-dung).

<a id="giu-nguyen"></a>
## Giữ nguyên từ mẫu đã cung cấp

- `IEEEtran.cls` V1.7a, giữ toàn bộ byte và thông báo bản quyền/LPPL.
- Class options `9pt, conference, a4paper, compsocconf`, bố cục hai cột.
- Lề trên 2,7 cm, dưới 5,4 cm, trái 2,72 cm, phải 2,85 cm.
- `headsep=0.7cm`, `headheight=1.0cm`, `footskip=1.0cm`, `voffset=-0.74cm`.
- Nội dung header sự kiện của template và chế độ không hiển thị số trang.
- Tiêu đề 16/18 pt, khối tác giả 9/3,5 pt và khoảng cách 4em trong macro title.
- Nhãn Tóm tắt/Từ khóa tiếng Việt, phần thân 9/10 pt và cấu trúc caption/bảng IEEE.

Nguồn gốc là `FJCAI2027_Template_LaTeX.tex` trong archive; toàn bộ archive và bản `.tex`
mẫu được giữ ở `template_original/`. `verification/template_provenance.json` ghi hash.

<a id="dieu-chinh"></a>
## Điều chỉnh mã để biên dịch Unicode

1. Thay package `vietnam` legacy bằng `fontspec` với compiler XeLaTeX.
2. Dùng Times tương thích mẫu: ưu tiên TeX Gyre Termes, sau đó Times New Roman. Fallback
   cuối là Latin Modern Roman nếu môi trường thiếu cả hai; cần kiểm lại bố cục nếu rơi vào
   fallback cuối. Overleaf thông thường cung cấp TeX Gyre Termes.
3. Nạp `graphicx` một lần, để engine chọn driver. Bỏ nhánh ép `pdftex`/`dvips` trong mẫu
   vì engine XeTeX cần driver tương ứng của nó.
4. Bỏ các dòng nạp trùng package và tổ hợp `subcaption`/`subfig` không được báo cáo dùng.
   Giữ `caption` cùng thiết lập kích thước/chính giữa của mẫu.
5. Đặt header trang tiêu đề trong parbox bằng đúng text width để dòng dài có thể xuống hàng.
   Không đổi text header, kích thước trang, lề hay vùng thân.
6. Thêm hyperlink, citation và macro nhãn sự thật/kiến thức/suy luận để truy nguồn rõ.

File class không thay đổi. Các sửa đổi trên nằm trong `preamble.tex`, đã có chú thích đây
là phần thích nghi từ template; không nhận là nguyên byte của preamble gốc.

<a id="noi-dung"></a>
## Nội dung đã thay

Thay tiêu đề, tác giả mẫu, abstract mẫu, ví dụ hình và đoạn hướng dẫn bằng báo cáo của dự án.
Không dùng `ex.jpg` của mẫu làm bằng chứng nghiên cứu. Tác giả thật chưa được điền.

Phần chính nói về luồng canonical. Các nhánh phụ có kết quả âm được giữ như bằng chứng
screen, không gộp thành các bước cải tiến thành công của V5.1. Phụ lục phục vụ việc đọc
sâu, không tự nhận đã đáp ứng một giới hạn trang của đợt nhận bài cụ thể.

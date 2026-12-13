# Dùng Antigravity với dự án S6E11

Giải nén ZIP và mở thư mục **Antigravity_S6E11** bằng **File → Open Folder** trong Antigravity. Chọn đúng thư mục có AGENTS.md, run_smoke.py và các thư mục notebooks/, references/. Bạn có thể bắt đầu ngay với dữ liệu mẫu đã có.

## 1. Cấu hình một lần

1. Trong phần quyền của dự án, chọn **Default** nếu giao diện có mục Permission Preset. Các lệnh trong sandbox sẽ chạy tự động. Với giao diện dùng tùy chọn cũ, bật **Enable Sandbox Mode**, chọn **Proceed in Sandbox** cho Terminal Command Auto Execution. Nếu bản Windows không có sandbox, giữ **Request Review** và duyệt lệnh Python chạy mẫu. Bạn có thể chọn cấu hình riêng cho dự án nếu có **Settings → Projects**.
2. Bên dưới ô chat, mở danh sách model. Nếu có **Orchestrator (Neon)** hoặc **Orchestrator**, chọn để một model lập kế hoạch và một model triển khai. Nếu tài khoản có một model coding khả dụng, chọn model đó và dùng cùng prompt. Nếu thích dùng Claude riêng để review, mở cuộc trò chuyện thứ hai trên cùng workspace sau khi phiên viết code đã xuất notebook, dùng prompt review ở mục 3.
3. Antigravity đọc quy tắc trong AGENTS.md ở gốc workspace. Trong IDE có thể xem phần **… → Customizations → Rules**. Phần mềm không cần quyền truy cập Kaggle để hoàn tất công việc local.
4. Trong terminal PowerShell của Antigravity, đứng ở thư mục dự án và chạy lần đầu (máy đã cài Python 3 có lệnh py).

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas
.\.venv\Scripts\python.exe run_smoke.py
```

Nếu Python của bạn dùng lệnh `python`, thay dòng đầu bằng `python -m venv .venv`. Notebook mẫu dùng NumPy và pandas. Agent sẽ đọc dependencies của thuật toán khi viết một notebook huấn luyện mới.

## 2. Có gì trong gói

| Tệp | Cách dùng |
| --- | --- |
| references/S6E11_Grandmaster.ipynb | Mã Grandmaster gốc để agent xem cách tạo 7 dự đoán và ghép stack |
| references/V5_01_Full_Refit.ipynb | Mã V5.1 gốc để xem cách huấn luyện lại và tạo dự đoán trên test |
| kaggle_inputs/gm_test.csv và v51_refit_test.csv | Hai CSV gốc dùng để dựng các mốc; đã đặt tên riêng để tránh chọn nhầm giữa các phiên bản |
| smoke_inputs/ | 512 ID test thật và hai lát cắt dự đoán tương ứng. CSV V5.1 được xáo thứ tự để kiểm tra việc ghép ID |
| notebooks/00_GM80_V51_20.ipynb | Notebook đầu tiên. Local chạy mẫu. Trên Kaggle tự nhận chế độ FULL và ghép toàn bộ dự đoán |
| run_smoke.py | Chạy từng cell Python trong process mới, mặc định giới hạn 5 phút |
| AGENTS.md | Quy tắc agent sẽ dùng cho các phiên nghiên cứu sau |

Chạy smoke thành công sẽ in `Mode: SMOKE`, báo 512 ID duy nhất và ghi CSV vào `outputs/smoke/`. Dữ liệu này là dự đoán test, nên không có nhãn để tính ROC-AUC. Khi muốn agent phát triển đặc trưng hay tái huấn luyện, bổ sung một mẫu train thật tối đa 4.096 dòng có đủ hai lớp và đúng các cột gốc vào `smoke_inputs/train.csv`. Các notebook hay output cũ khác có thể đặt vào `runs/`.

## 3. Prompt dùng trong Antigravity

**Lượt đầu — dán vào chat chính**

> Đọc AGENTS.md và START_HERE.md. Đối chiếu mã Grandmaster và V5.1 full refit trong references/. Tự dùng Python của .venv chạy notebook 00 trên 512 ID thật bằng run_smoke.py. Đọc lại output, xác nhận phép blend trên logit và việc ghép theo ID khi V5.1 bị xáo thứ tự. Sau đó nghiên cứu một cải tiến mới so với cả Grandmaster và GM80/V51refit20. Đọc kết quả cũ trước khi chọn, giải thích vì sao giả thuyết đáng một lượt Kaggle, chỉ thay đổi một yếu tố. Viết notebooks/01_experiment.ipynb có hai chế độ SMOKE và FULL. Tự chạy SMOKE, sửa lỗi và ghi lại phần nào thực sự đã chạy. Khi xong, cho tôi tên notebook, input cần gắn trên Kaggle, cấu hình CPU/GPU và tên output cần đem về. Tôi sẽ tự chạy FULL và tự submit.

**Nếu dùng thêm Claude hoặc Gemini để review**

> Đọc AGENTS.md, notebooks/01_experiment.ipynb và báo cáo smoke. Rà từng cell liên quan đến fold, leakage, thang logit, ghép ID, giới hạn local, input bắt buộc và đường dẫn ghi trên Kaggle. Ghi phát hiện theo cell, tác động và cách sửa. Hãy hoạt động ở vai trò reviewer, để phiên triển khai xử lý patch.

**Sau một lượt chạy Kaggle**

> Tôi đã đặt output lần chạy vào runs/. Đọc log, số dòng, OOF và điểm từng fold nếu có. So sánh đúng các đối chứng đã đăng ký. Phân biệt OOF full-data, kết quả trên test và điểm public do tôi cung cấp. Quyết định giữ, sửa hoặc dừng giả thuyết; nếu đáng chạy tiếp, xuất đúng một notebook mới rồi smoke-test như lần trước.

## 4. Chạy notebook 00 trên Kaggle

1. Tạo hoặc mở notebook thuộc cuộc thi **Playground Series S6E11**. Import/upload `notebooks/00_GM80_V51_20.ipynb`.
2. Gắn input cuộc thi **playground-series-s6e11** để có `sample_submission.csv`. Tạo một Kaggle Dataset riêng tư chứa **hai CSV bên trong kaggle_inputs/** và thêm dataset đó vào notebook. Giữ nguyên tên hai tệp. Không cần đưa thư mục smoke lên Kaggle.
3. Dùng CPU, giữ `MODE = "AUTO"`, rồi **Save Version → Save & Run All**. Nếu gắn nhiều bộ dữ liệu có các tên trùng nhau, điền GM_PATH, V51_PATH và SAMPLE_PATH trong cell cấu hình bằng đường dẫn được hiển thị trong mục Input của notebook.
4. Trong Output, `submission.csv` là mốc blend logit 80/20; `baseline_grandmaster.csv` là mốc Grandmaster; `candidate_probability_80_20.csv` là phép thử đổi sang thang xác suất; `diagnostics.csv` so sánh thay đổi xếp hạng. Với notebook 00, FULL có nghĩa là xử lý 299.984 ID test từ dự đoán đã có, không cần train lại hai pipeline. Nếu có CSV 80/20 từng nộp, gắn thêm file và chỉ định HISTORICAL_BLEND_PATH để kiểm tra chúng khớp số học trong dung sai ghi ở notebook.
5. Bạn chọn file để submit thủ công nếu muốn. Mốc cũ dùng để đối chiếu. Ứng viên chỉ đổi công thức và vẫn cần đánh giá; smoke test không đo được điểm thi.

### Tài liệu chính thức

- [Quy tắc workspace của Antigravity](https://antigravity.google/docs/rules?tab=ide)
- [Cấu hình quyền cho agent](https://antigravity.google/docs/agent-settings)
- [Bộ chọn mô hình](https://antigravity.google/docs/models)
- [Định dạng submission và metric của cuộc thi](https://www.kaggle.com/competitions/playground-series-s6e11/overview/evaluation)

# NB44 auto all folds — thiết kế vận hành 12/12/2026

Yêu cầu: tự chạy hết các outer folds còn thiếu với ngân sách GPU hiện có
25 giờ; đóng gói để mang sang phiên/tài khoản khác nếu hết thời gian.
Tiếp tục H54_FIXED_CHAMPION_VALIDATION. Thay đổi duy nhất là điều phối và
checkpoint; giữ nguyên source C68/M, seed, folds, blend và engine SHA
`4dae78c72ba830f2077fbfe05623d7aa71f82488c870ab9876b76c6dd74907a6`.

## Thiết kế đã chọn

- Một notebook mới: `44_NB37_Auto_All_Folds_25h.ipynb`, tự chứa code.
- Input lần đầu: competition + NB37 reference CSVs + checkpoint fold1
  partial 369554380 bytes/SHA7edcbbb10...44711. Khôi phục fold0 và C68fold1,
  23 M main/30 helpers; không train lại từ đầu.
- FULL chỉ Kaggle. Tự chọn outer fold nhỏ nhất chưa đủ hai query. Không
  nhìn AUC để chọn thứ tự. Chạy frozen engine theo chunks <=14400 giây,
  <=63 started units; expected budget pause tự tiếp cùng fold nếu còn giờ.
- Tổng allowance25h tính từ lần autorun đầu này, không cộng những lần
  chạy thủ công đã xong. Mang ledger theo ZIP; resume tiếp phần còn lại.
  Session cap cấu hình25h, reserve900s để đóng gói; đây là ngân sách của
  notebook, không khẳng định nền tảng cho phép một phiên liên tục25h.
- Checkpoint độc lập mỗi300s, snapshot chỉ đọc manifest/receipts đã commit.
  Ghi ZIP tạm, kiểm hash/CRC, atomic replace; ZIP tốt trước được giữ nếu
  snapshot gặp race/thiếu payload. Không sửa hàm số của engine hoặc live cache.
- Background snapshot không tranh ghi ZIP của engine. Query chưa commit,
  input CSV có nhãn, Python và model source không vào recovery packet.
  Unit đang chạy hoặc commit sau snapshot cuối có thể cần chạy lại khi
  bị tắt cứng; không hứa resume từ bên trong một estimator chưa checkpoint.
- Packet tương thích NB44_RESUME cũ, thêm autorun_state/report/ledger và
  ba CSV tham chiếu đúng SHA. Sau lần autorun đầu, notebook + ZIP mới +
  competition đủ input; source learner đã nhúng trong notebook.
- Môi trường/source/data phải khớp; pin versions của package còn thiếu
  theo context cũ trước khi train, không nới cache identity khi đổi tài khoản.
- Lỗi thật vẫn fail sau khi cố giữ checkpoint. Chunk không có tiến độ
  commit/query sẽ dừng, không lặp vô hạn unit4h. Chỉ đủ5fold/699960ID mới FULL.

## Kiểm chứng cần chạy trước bàn giao

1. Regression cho scheduler: tự chuyển fold, partial resume cùng fold,
   budget/reserve hết, no-progress, real error, complete bỏ qua fitting.
2. Snapshot commit consistency, corrupt/unsafe payload rejected, atomic
   last-good ZIP preserved, packet reload, accounting ledger across resume.
3. CPU child thực ghi commit trong lúc snapshot, timeout/packaging và
   checkpoint sau gián đoạn. Fixture nhỏ ghi rõ tổng hợp, không GPU.
4. Fresh run_smoke <=300s trên2048train/512test thật, CPU2threads/seed42/
   2folds; synthetic feature-only endpoints,0original-model fits.
5. Replay thật checkpoint fold1 bằng notebook mới, toàn bộ53payloadSHA,
   query ID/byte parity; compile FULL source và numerical engine signature.
6. Giữ nguyên notebook/ZIP/CSV nguồn. Ghi đúng phần chưa chạy Kaggle/GPU.

So sánh chính vẫn mean-fold delta AUC fixed50−C68; M/75 phụ, pooled CI có
điều kiện theo fitted scores. Không tuning, candidate hoặc private score mới.

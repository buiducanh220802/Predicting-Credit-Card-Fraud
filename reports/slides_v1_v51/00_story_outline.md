# Dàn ý bộ slide Beamer S6E11 — Lộ trình V1 → V3 → V5.1 (20 slide chính + 3 phụ lục)

Thiết kế bám theo giao diện tím `theme_purple.tex` (`Madrid` 16:9, tiêu đề đánh số 1 dòng không subtitle, chữ `\normalsize`/`\small` thoáng, nguồn đặt trong speaker note `\speak{...}`):

1. **Slide 1 — Trang bìa:** Tiêu đề đề tài, môn học (`% TODO`), đơn vị, bảng thành viên & phần trăm đóng góp (`% TODO`). (`sections/01_cover_overview.tex`)
2. **Slide 2 — 1. Giới thiệu tổng quan dự án & Bài toán:** Mục tiêu xếp hạng rủi ro `is_fraud` trên 999.944 giao dịch và giá trị cho 4 nhóm đối tượng.
3. **Slide 3 — 2. Tổng quan cuộc thi Kaggle S6E11 & Metric ROC-AUC:** Mất cân bằng 1,6700% (`11.689 / 699.960`), minh họa 2×2 bản chất xếp hạng ROC-AUC, ranh giới Public vs Private LB (`[THIẾU SỐ LIỆU]`).
4. **Slide 4 — 3. Dữ liệu đầu vào & Cấu trúc 24 đặc trưng:** `699.960` train, `299.984` test, `0` ô thiếu, phân loại 13 biến số + 5 phân loại + 6 cờ nhị phân. (`sections/02_data_eda_fe.tex`)
5. **Slide 5 — 4. EDA tổng quan: Tín hiệu gian lận mạnh nhất:** Biểu đồ `fig0_eda_signals.png` (`cvv_retry_count=2` 41,73%, `ip_country_mismatch` 16,50%, `is_ai_generated_scam` 15,22%, `Biometric` 0,50%; các biến phẳng như `channel`/`device_type`).
6. **Slide 6 — 5. Đuôi MRS phi đơn điệu & Feature Engineering:** Biểu đồ `fig2_mrs_tail.png` (`q90=51,6`, đuôi `(70,100]` nhảy `15,52% → 4,14% → 7,20%`) và 4 trụ cột FE (Spline kép, khóa chữ số `float64`, `bin-freq`/`merchant-rel`, TE làm trơn).
7. **Slide 7 — 6. Giao thức chia dữ liệu & Kiểm soát rò rỉ nhãn:** Sơ đồ 3 lớp (Outer 5-fold `seed=42`, Inner OOF TE trừ cả nhóm, Inner 5-fold GLM Offset) và cổng kiểm định đa fold.
8. **Slide 8 — 7. Tổng quan lộ trình cải tiến: V1 → V3 → V5.1:** Sơ đồ lộ trình đầy đủ, làm rõ bí danh phát hành `V2 = V3` (SHA `2cfae2ca`), tách nhánh `V4–V6` bị loại và hệ ngoài luồng (`GM A`, `Mốc B`, `NB37`). (`sections/03_roadmap_v1.tex`)
9. **Slide 9 — 8. Kiến trúc Frozen V1 & Kết quả nền tảng:** Sơ đồ 3 họ (GLM 45%, LGB 20%, XGB 3-seed 35%) + rank blend (`0,9508989` OOF, `0,95069` Public).
10. **Slide 10 — 9. Phân tích bốn hạn chế của Version V1:** Mù nút quantile trên MRS, lỗi `float32` & sót `lead2` (`+60,3 chi^2`), fit `train+test`/hoán vị chung, đầu ra rank mean `0,500`.
11. **Slide 11 — 10. V3 khắc phục các hạn chế của V1 như thế nào?:** Bảng đối ứng Trước → Sau (Spline 10U+7Q, `float64` 93 khóa / 69 cột cây, fit nội `fit_rows`, 10 thành viên `simplex_stdlogit` + Platt `0,016599`). (`sections/04_v3.tex`)
12. **Slide 12 — 11. Kiến trúc V3: GLM Offset sạch & Cây nông 3–5 lá:** Sơ đồ cơ chế Offset `A3` (`C2` đạt `0,9508547`), song hành Standalone, bài học tránh cây sâu `B4` và offset lệch prior.
13. **Slide 13 — 12. Phân tích trọng số & Đa dạng 10 thành viên V3:** Biểu đồ `fig4_v3_weights_corr.png` — vì sao `D1` CatBoost đơn yếu nhất (`0,9498938`) vẫn nhận `13,27%` trọng số.
14. **Slide 14 — 13. Kết quả kiểm định V3 & Nút thắt dữ liệu:** Biểu đồ `fig3_v1_v3_folds.png` (thắng `5/5` fold, OOF `0,9510771` `+1,78 bp`, `p=0,0080`, Public `0,95092`) và nút thắt chỉ dùng 72–80% train.
15. **Slide 15 — 14. Cải tiến ở V5.1: Full Refit 100% & Khóa vòng pilot:** Bảng so sánh V3 vs V5.1 + `fig5_v51_pilot_rounds.png` (`round(1,10 × median pilot)`, biến động `C2`/`D2`). (`sections/05_v51.tex`)
16. **Slide 16 — 15. Kiến trúc End-to-End V5.1 & Kỷ luật học Meta:** Sơ đồ 2 luồng (78 fits 100% train + giữ `bank[m][0]` V3, `PLATT_COEF > 0.0`, mean prob `0,016663`) + snippet cell 12.
17. **Slide 17 — 16. Kết quả V5.1 & Đối chiếu chuỗi V1 → V3 → V5.1:** `fig1_cv_public.png` + bảng tổng hợp (Public `0,95123`, khuyết OOF riêng, Private `[THIẾU SỐ LIỆU]`, `0,94843` thiếu tiêu đề cột, Mốc B `0,95162`).
18. **Slide 18 — 17. Thử nghiệm mở rộng trên các nhánh V4–V6:** `fig6_rejected_branches.png` (`V4.1`, `V4.4`, `V5.2`, `V6`, nhắc `V5.3–V5.6` ngoài workspace) + kỷ luật cổng kiểm định. (`sections/06_branches_conclusion.tex`)
19. **Slide 19 — 18. Kết luận, đánh giá cuối & Hướng phát triển:** 3 kết luận cốt lõi, 4 giới hạn hiện tại, 3 hướng ưu tiên tiếp theo.
20. **Slide 20 — 19. Cảm ơn, Hỏi đáp & Thảo luận:** Banner cảm ơn, 3 mốc điểm tóm tắt và danh mục 3 phụ lục sẵn sàng chiếu.
21. **Phụ lục A1–A3 (`sections/07_appendix.tex`):**
    - **A1:** Siêu tham số đầy đủ 10 thành viên V3 & V5.1.
    - **A2:** Đối chiếu mâu thuẫn, danh mục `[THIẾU SỐ LIỆU]` & ranh giới GM/V7.3/NB37.
    - **A3:** Trả lời nhanh 5 câu hỏi phản biện chuyên sâu.

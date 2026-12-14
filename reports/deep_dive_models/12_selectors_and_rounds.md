# 12. Bộ chọn: hill climbing, pruning, bootstrap và rounds

**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).

Mục lục: [1. Một câu duy nhất](#s1) · [2. Vấn đề nó giải quyết](#s2) · [3. Trực giác đời thường và giới hạn](#s3) · [4. Từ nền tảng, từng bước](#s4) · [5. Toán và thuật toán](#s5) · [6. Ví dụ số đã chạy kiểm tra](#s6) · [7. Ánh xạ code với khái niệm](#s7) · [8. Siêu tham số trong dự án](#s8) · [9. Loss và metric cuộc thi](#s9) · [10. Khi mô hình sai](#s10) · [11. Thay đổi qua các phiên bản](#s11) · [12. Hiểu lầm thường gặp](#s12) · [13. Ba câu hỏi vặn](#s13) · [14. Đầu vào chính xác và phạm vi nhãn](#s14) · [15. Mô phỏng trọn một lần chạy](#s15).

<a id="s1"></a>
## 1. Một câu duy nhất

**[Kiến thức nền]** Bộ chọn dùng một quy tắc trên metric để quyết định giữ model, cách trộn hoặc số vòng; nó là một phần của quá trình học cần đánh giá ngoài mẫu.

<a id="s2"></a>
## 2. Vấn đề nó giải quyết

**[Kiến thức nền]** Có nhiều model không tự trả lời nên dùng model nào. Chọn AUC cao nhất, bỏ thành viên không bổ sung, hay chốt rounds đều dùng thông tin nhãn. Càng thử nhiều cấu hình, kết quả đứng đầu càng có cơ hội hưởng noise của validation. Một bộ chọn không tạo tín hiệu mới từ raw feature nhưng thay predictor được mang ra test.

<a id="s3"></a>
## 3. Trực giác đời thường và giới hạn

**[Kiến thức nền]** Một đội chạy thử nhiều đôi giày trên cùng đường rồi chọn thời gian nhanh nhất. Người chọn không trực tiếp làm đôi giày nhanh hơn, nhưng quyết định đôi mang đi thi; đường thử đã trở thành một phần huấn luyện. Giới hạn: bootstrap trên các thời gian đã có không mô phỏng lại toàn bộ việc thiết kế mọi đôi giày.

<a id="s4"></a>
## 4. Từ nền tảng, từng bước

**[Kiến thức nền]** Bước1: định metric và đối chứng. Bước2: lọc artifact sai shape/thang hoặc lệch phân phối score. Bước3: so các phương pháp hoặc thêm dần thành viên. Greedy hill climbing là thử thêm từng cột vào blend hiện tại rồi chọn bước tăng metric nhiều nhất. Bước4: leave-one-model-out thử bỏ từng cột và fit lại meta của subset. Bước5: kiểm độ nhạy, hoặc dùng một tập outer validation không tham gia chọn để đánh giá cả quy trình.

**[Từ repo]** V1 có gate bootstrap; V3 research có hygiene, argmax method và pruning; V5.1 có pilot chọn rounds median×1.10, không phải một vòng chọn kiến trúc mới. Nguồn: V1 cell 21/23; exp_e_ensemble.py; V51 cell 12/13.

<a id="s5"></a>
## 5. Toán và thuật toán

**[Kiến thức nền]** Hill climbing bắt đầu từ cột tốt nhất, rồi xét:

```text
new_score_j = (N_current*score + column_j)/(N_current+1)
chọn j có AUC lớn nhất; dừng nếu gain < tolerance
w_j = số lần cột j được chọn / tổng lần chọn
```

**[Kiến thức nền]** Công thức này nghĩa là mỗi bước thêm một phiếu cho một thành viên; nó không bảo đảm tìm weight tối ưu toàn cục. Với pruning, phải so AUC sau khi refit meta subset, không chỉ đặt weight cột bị bỏ về0 rồi để nguyên mọi thứ.

```text
Pilot rounds: r_final=max(1,round(1.10*median(r_0,...,r_4)))
```

**[Kiến thức nền]** Công thức này nghĩa là lấy vòng điển hình của năm pilot rồi tăng theo heuristic10%; median bớt nhạy một pilot cực đoan, nhưng không chứng minh10% là mức tối ưu.

<a id="s6"></a>
## 6. Ví dụ số đã chạy kiểm tra

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Ba cột probability đặt tay từ bài 07; AUC từng cột trên tám nhãn toy=[0.937500, 1.000000, 1.000000]. Hill climbing chọn weight=[0.000000, 1.000000, 0.000000].

| Dòng | y | Ba score nền | Hill output | Rank45/35/20 | Rank50/50 | Sau gate toy |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.000000 | [0.100000, 0.150000, 0.250000] | 0.150000 | 0.218750 | 0.250000 | 0.250000 |
| 1 | 0.000000 | [0.200000, 0.050000, 0.300000] | 0.050000 | 0.256250 | 0.375000 | 0.375000 |
| 2 | 1.000000 | [0.400000, 0.650000, 0.550000] | 0.650000 | 0.568750 | 0.562500 | 0.562500 |
| 3 | 0.000000 | [0.300000, 0.200000, 0.150000] | 0.200000 | 0.325000 | 0.250000 | 0.250000 |
| 4 | 1.000000 | [0.800000, 0.750000, 0.600000] | 0.750000 | 0.806250 | 0.812500 | 0.812500 |
| 5 | 1.000000 | [0.700000, 0.850000, 0.700000] | 0.850000 | 0.862500 | 0.812500 | 0.812500 |
| 6 | 0.000000 | [0.600000, 0.450000, 0.200000] | 0.450000 | 0.506250 | 0.437500 | 0.437500 |
| 7 | 1.000000 | [0.900000, 0.800000, 0.950000] | 0.800000 | 0.956250 | 1.000000 | 1.000000 |

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Gate toy resample64 lần, seed 42, cùng chỉ số cho cả hai predictor; tail fraction delta≤0=1.000000, lower order statistic=0.000000, gate=False. Lab dùng order statistics đơn giản để nhìn cơ chế, không gọi đó là percentile CI chính thức hoặc kiểm định đủ cho model selection. Kết quả selected là fallback khi gate không qua. Đây là điểm discovery, không đánh giá heldout trên dữ liệu mới.

<a id="s7"></a>
## 7. Ánh xạ code với khái niệm

**[Từ repo]** `research_v3.zip!research_v3/scripts/exp_e_ensemble.py`, dòng 73–89; [bản đọc](evidence/source_views/exp_e_ensemble.py).

```python
def hill_climb_ranks(R: np.ndarray, y_part: np.ndarray, max_steps: int = 100, tol: float = 1e-6) -> np.ndarray:
    scores = [roc_auc_score(y_part, R[:, j]) for j in range(R.shape[1])]
    counts = np.zeros(R.shape[1], dtype=int)
    best_j = int(np.argmax(scores))
    counts[best_j] = 1
    blend = R[:, best_j].copy()
    best = scores[best_j]
    for _ in range(max_steps):
        total = int(counts.sum())
        trial = [roc_auc_score(y_part, (blend * total + R[:, j]) / (total + 1)) for j in range(R.shape[1])]
        j = int(np.argmax(trial))
        if trial[j] - best < tol:
            break
        counts[j] += 1
        blend = (blend * total + R[:, j]) / (total + 1)
        best = trial[j]
    return counts / counts.sum()
```

**[Từ repo]** `research_v3.zip!research_v3/scripts/exp_e_ensemble.py`, dòng 291–305; [bản đọc](evidence/source_views/exp_e_ensemble.py).

```python
    while len(active) > 3:
        loo_results = []
        for rem in active:
            sub = [n for n in active if n != rem]
            auc_sub, _, _, f_sub, _ = nested_eval(sub, cands, y_all, fold_vec, best_m[0], C_lr=best_m[1])
            loo_results.append((auc_sub - cur_auc, auc_sub, rem))
        loo_results.sort(reverse=True)
        best_drop_delta, new_auc, drop_name = loo_results[0]
        # Prune if removing does not hurt (> -0.000003)
        if best_drop_delta >= -3e-6:
            print(f"  [PRUNE] Dropping {drop_name:24s} -> Nested AUC becomes {new_auc:.7f} (delta={best_drop_delta:+.7f})", flush=True)
            active.remove(drop_name)
            cur_auc = new_auc
        else:
            print("  [STOP PRUNING] Every remaining member adds > +0.000003 Nested OOF AUC:", flush=True)
```

**[Từ repo]** Hill dòng 74–78 chọn cột tốt nhất; 80–88 thử thêm và kiểm gain; 89 đổi counts thành weights. Pruning dòng 293–296 fit lại mỗi subset; 298–303 chọn cột bỏ và chấp nhận nếu delta≥−3e-6. Dòng291 giữ tối thiểu hơn ba cột khi còn tiếp tục. V1 gate khác ở cell 23; V5.1 rounds ở cell 13 dòng 4–6.

<a id="s8"></a>
## 8. Siêu tham số trong dự án

| Quy tắc | [Từ repo] Tham số thật | Tăng / giảm; lý do |
| --- | --- | --- |
| Hygiene | drift<.005; spread∈[.90, 1.10] | Nới ngưỡng cho nhiều candidate qua nhưng ít lọc lệch thang hơn; siết ngược lại. Không dùng test fraud labels. |
| Hill climbing | max_steps100; tol1e-7 ở nested calls | Tăng bước thử nhiều hơn; tol nhỏ chấp nhận gain nhỏ hơn, nhạy noise. |
| Prune | delta≥−3e-6; loop khi members>3 | Nới ngưỡng âm cho bỏ nhiều hơn dù có thể mất AUC; siết giữ nhiều hơn. |
| V1 bootstrap | FULL500, seed 42, 2.5/97.5 percentiles | Thêm resamples giảm Monte Carlo noise, không tạo nhãn mới/validation mới. |
| V1 gate | lower>0 và p<.05 | Gate chặt hơn ít chọn ensemble; p source là fraction bootstrap delta≤0. |
| V3 bootstrap | N_BOOT1000; seed 42 | Chẩn đoán prediction cố định, chưa bao phủ refit/selection uncertainty. |
| Secondary split | seed 7 | Kiểm độ nhạy split meta; không train lại base trong outer nesting mới. |
| Pilot V5.1 | 5 fold, seed 42, median×1.10 | Nhiều pilot tăng compute; hệ số cao hơn thêm rounds, chưa chắc cải thiện. |

**[Từ repo]** Nguồn: exp_e_ensemble.py dòng 25–89, 195–211, 287–308; V1 cell 21/23; V3 cell 3/18; V51 cell 12/13. Không có selector Holm/private-simulation của các notebook khác trong predictor này.

<a id="s9"></a>
## 9. Loss và metric cuộc thi

**[Kiến thức nền]** Selector có thể trực tiếp dùng AUC dù base model tối ưu BCE. Tuy vậy AUC sau khi chọn trên một bank đã dùng nhiều lần vẫn là metric có điều kiện trên quá trình chọn đó. Paired bootstrap giữ cặp prediction cùng dòng và nhãn; resampling không độc lập hóa những lựa chọn đã diễn ra trước đó.

**[Từ repo]** Tên trường p_value trong source không đủ để gọi là bằng chứng tuyệt đối về mọi bất định toàn pipeline; nó được tính từ tỷ lệ bootstrap deltas≤0 cho các prediction đã có. Nguồn: V3 cell 18 dòng 120–134.

<a id="s10"></a>
## 10. Khi mô hình sai

**[Kiến thức nền]** Winner's curse là hiện tượng ứng viên được chọn thắng có thể hưởng phần noise tích cực. Bỏ/thêm model dựa trên nhiều AUC gần nhau, rồi lại bootstrap chính winner, có thể bỏ sót uncertainty do chọn. Dừng sớm theo validation nhỏ có thể chọn rounds rất khác giữa folds.

**[Từ repo]** Pilot C2/D2 dao động mạnh đã được lưu; điều này giúp đặt câu hỏi về tính ổn định rounds, không cho phép khẳng định public/private gap do một thành viên. Nguồn: rounds_5 fold.csv. Không mở thí nghiệm mới để “sửa” vấn đề trong lượt dạy học này.

<a id="s11"></a>
## 11. Thay đổi qua các phiên bản

| Phiên bản | Bộ chọn |
| --- | --- |
| [Từ repo] V1 | Gate tri-model so với best single, fallback50/50. |
| [Từ repo] V3 research | Hygiene → pool → method grid → LOO pruning → method argmax → diagnostic bootstrap. |
| [Từ repo] V3 notebook | 10 members cố định, so3 rules và LOO kiểm lại; không tự tái hiện toàn discovery history. |
| [Từ repo] V5.1 | Chọn rounds refit qua pilot; giữ simplex/recipe nền V3. |

**[Từ repo]** Nguồn: V1 cells21–23; exp_e_ensemble.py; V3 cell 18; V51 cells12–13.

<a id="s12"></a>
## 12. Hiểu lầm thường gặp

- **[Kiến thức nền]** “Bộ chọn không phải model nên không cần validation.” Nó dùng nhãn để quyết định predictor.
- **[Kiến thức nền]** “Bootstrap thêm số mẫu độc lập.” Nó tái lấy mẫu các dòng đã có.
- **[Từ repo]** “LOO là bỏ một dòng train.” Ở đây bỏ một model/cột.
- **[Kiến thức nền]** “Greedy tìm global optimum weights.” Nó chỉ cải thiện theo đường đi đã chọn.
- **[Kiến thức nền]** “Median×1.10 là định luật full-refit.” Đó là heuristic source đã chốt.

<a id="s13"></a>
## 13. Ba câu hỏi vặn

**[Kiến thức nền]** Hỏi: Vì sao dùng paired bootstrap? Đáp: hai predictor phải được chấm trên cùng dòng resample để giữ cấu trúc so sánh cặp.

**[Kiến thức nền]** Hỏi: Nếu thử100 rules rồi winner gain rất nhỏ? Đáp: cần đánh giá quy trình chọn ngoài tập đã dùng chọn; một p nhỏ cho winner cố định chưa xử lý toàn bộ100 lần thử.

**[Từ repo]** Hỏi: V5.1 chọn thêm EBM bằng gate này không? Đáp: TASK refit không chạy các variants; nó giữ10 thành viên và đổi scope/rounds. Nguồn: V51 cell 16 dòng 20–34.

<a id="s14"></a>
## 14. Đầu vào chính xác và phạm vi nhãn

**[Từ repo]** Selector research nhận prediction OOF cho từng candidate và y; hygiene còn đọc score test để đo drift/spread không nhãn. Pilot nhận raw train theo split nội bộ và nhãn phần fit/validation. Không được coi test distribution hygiene là một phép chấm AUC test. Toy mục6 có tám hàng×ba cột base scores và y riêng; số dòng nhỏ chỉ nhằm nhìn từng thao tác.

<a id="s15"></a>
## 15. Mô phỏng trọn một lần chạy

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám base rows → AUC ba cột → chọn cột khởi đầu → thử thêm từng cột, dừng khi gain dưới1e-7 → lấy weight counts. Một nhánh khác: đổi rank → tạo tri/fallback → resample cùng pos/neg indices64 lần → tính delta đối chứng → lower/tail fraction → gate=False → cột selected ở mục6. Lần chạy minh họa này không dùng score ấy để tuyên bố cải tiến trên cuộc thi.

**[Từ repo]** Ví dụ pilot thật C0: `[2750,2173,2312,2159,2515]` → median 2312 → ×1.10=2543.2 → round2543; đã kiểm bằng code. Nguồn: V5.1 rounds_5 fold.csv và rounds_full.json.

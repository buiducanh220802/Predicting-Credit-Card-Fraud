"""Biên soạn phần tiếp theo từ source gốc và các phép tính đã chạy.

Chỉ ghi file mới của giáo trình, bảo vệ nguyên byte 28 file bàn giao bước 1.
Chạy sau run_lesson_labs.py và read_real_examples.py; không train model.
"""
from pathlib import Path
import json
import re

OUT=Path(__file__).resolve().parents[1]
NUM=json.loads((OUT/'evidence/full_course/lesson_numbers.json').read_text(encoding='utf8'))
REAL=json.loads((OUT/'evidence/full_course/real_examples.json').read_text(encoding='utf8'))
SOURCES=json.loads((OUT/'evidence/source_manifest.json').read_text(encoding='utf8'))
PROTECTED=json.loads((OUT/'evidence/full_course/protected_before.json').read_text(encoding='utf8'))
CREATED=[]

def fmt(v):
    if isinstance(v,float): return f'{v:.6f}'
    if isinstance(v,list): return '['+', '.join(fmt(x) for x in v)+']'
    return str(v)

def table(rows,columns):
    lines=['| '+' | '.join(label for key,label in columns)+' |','| '+' | '.join('---' for _ in columns)+' |']
    for r in rows: lines.append('| '+' | '.join(fmt(r[key]).replace('|','/').replace('\n',' ') for key,label in columns)+' |')
    return '\n'.join(lines)

def code(key,cell1,start,end):
    entry=SOURCES['notebooks'][key]
    nb=json.loads(Path(entry['source']).read_text(encoding='utf8'))
    lines=''.join(nb['cells'][cell1-1]['source']).splitlines()
    assert 1<=start<=end<=len(lines),(key,cell1,start,end,len(lines))
    return f"**[Từ repo]** `{Path(entry['source']).name}`, cell {cell1}, dòng {start}–{end}; [bản đọc](evidence/source_views/{key}_code.py).\n\n```python\n"+'\n'.join(lines[start-1:end])+"\n```"

def script_code(filename,start,end):
    lines=(OUT/'evidence/source_views'/filename).read_text(encoding='utf-8-sig').splitlines()
    assert 1<=start<=end<=len(lines)
    return f'**[Từ repo]** `research_v3.zip!research_v3/scripts/{filename}`, dòng {start}–{end}; [bản đọc](evidence/source_views/{filename}).\n\n```python\n'+'\n'.join(lines[start-1:end])+'\n```'

def write(name,text):
    path=OUT/name
    assert str(path) not in PROTECTED, 'Không sửa file bàn giao trước: '+str(path)
    if name.endswith('.md'):
        lines=[]; fenced=False
        for line in text.splitlines():
            if line.startswith('```'):
                fenced=not fenced; lines.append(line); continue
            if not fenced:
                # Chỉ biên tập prose; giữ nguyên trích code, inline code và link targets.
                parts=re.split(r'(`[^`]*`|\]\([^)]+\))',line)
                for i in range(0,len(parts),2):
                    parts[i]=re.sub(r'([,;:])(?=\S)',r'\1 ',parts[i])
                    parts[i]=re.sub(r'(\d)(?=(?![eE][+-]?\d)(?!D\b)[A-Za-zÀ-ỹ])',r'\1 ',parts[i])
                    parts[i]=re.sub(r'(\d)(?=(?:cột|dòng|folds?|seeds?|vòng|lá|features?|models?|rounds?|scalars?|lần|bước|rules?|members?|pilots?|bins?|coefficients|raw|train|validation|probability|margin|score|logit)\b)',r'\1 ',parts[i])
                    parts[i]=re.sub(r'\b(seed|fold|bài|cell|dòng|depth|median|cap|patience|AUC|OOF|ID|test|bước|câu|phiếu|từ|lên|xuống|giảm|gồm|chấm|đủ|cả|rồi|max_depth|num_leaves|L2|nhận|dùng|có|trên|trước|sau|thành|hơn|bằng|với|nhân|đổi|chọn|gốc|fit|còn|điểm|lưu|tại|chỉ|vào|ra|trừ|bỏ|thêm|đặt|theo|cột)(?=\d)',r'\1 ',parts[i])
                    parts[i]=parts[i].replace('rowfold','row fold').replace('chấmfold','chấm fold').replace('gồmfold','gồm fold').replace('yfold','y fold').replace('khácfold','khác fold')
                line=''.join(parts)
            lines.append(line)
        text='\n'.join(lines)
    path.write_text(text.rstrip()+'\n',encoding='utf8'); CREATED.append(name)

HEADINGS=['Một câu duy nhất','Vấn đề nó giải quyết','Trực giác đời thường và giới hạn','Từ nền tảng, từng bước',
          'Toán và thuật toán','Ví dụ số đã chạy kiểm tra','Ánh xạ code với khái niệm','Siêu tham số trong dự án',
          'Loss và metric cuộc thi','Khi mô hình sai','Thay đổi qua các phiên bản','Hiểu lầm thường gặp','Ba câu hỏi vặn']

def lesson(name,title,sections,extra=None):
    assert len(sections)==13,(name,len(sections))
    heads=HEADINGS+(['Đầu vào chính xác và phạm vi nhãn','Mô phỏng trọn một lần chạy'] if extra else [])
    body=['# '+title,'', '**[Từ repo]** Thuộc giáo trình V1 → V3 research (= release V2) → V5.1. Cell bắt đầu từ 1, tính cả Markdown. [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [pipeline](10_pipeline_end_to_end.md), [tự kiểm tra](20_self_test.md).', '',
          'Mục lục: '+' · '.join(f'[{i}. {h}](#s{i})' for i,h in enumerate(heads,1))+'.','']
    for i,(h,text) in enumerate(zip(heads,sections+(extra or [])),1):
        body += [f'<a id="s{i}"></a>',f'## {i}. {h}','',text,'']
    write(name,'\n'.join(body))

def chapter_glm():
    g=NUM['glm_encoding']
    sections=[
    '**[Kiến thức nền]** Hồi quy logistic cộng các đóng góp của feature trên thang log-odds rồi đổi tổng thành xác suất; spline và target encoding giúp các đóng góp ấy diễn tả quan hệ phức tạp hơn một đường thẳng trên dữ liệu thô.',
    r'''**[Kiến thức nền]** Nếu chỉ cộng trực tiếp amount, velocity và các cờ, mô hình buộc mỗi biến số có tác động tuyến tính lên log-odds. Một rủi ro tăng rồi giảm theo merchant risk không vừa với một hệ số duy nhất. Ta có thể biểu diễn cùng một biến bằng nhiều cột đường cong và nhóm rủi ro, sau đó vẫn học một bộ hệ số tuyến tính.

**[Từ repo]** V1 dùng LogisticRegression trên các block đã biến đổi, không phải logistic raw 24 cột. V3 A3/A4 tiếp tục dùng logistic; phần thay đổi lớn là representation, phạm vi fit và averaging. Nguồn: V1 cell 13 dòng 41–127; V3 cell 10 dòng 138–166, 254–255.''',
    r'''**[Kiến thức nền]** Hãy nghĩ tới bảng tính chấm điểm giao dịch: mỗi dấu hiệu đóng góp một số điểm, cộng cả mức nền, rồi dùng một bảng đổi điểm sang xác suất. Spline giống nhiều thước đo mềm cho các vùng của một biến; TE giống bản tóm tắt rủi ro của một nhóm từ hồ sơ được phép xem. Giới hạn: hệ số không phải ý kiến chủ quan hay bằng chứng nhân quả; các cột tương quan có thể chia nhau một tác động.''',
    r'''**[Kiến thức nền]** Bước 1: học một điểm `z=b+βx` để giữ thứ tự mức rủi ro. Điểm này có thể âm hoặc lớn hơn một, nên cần bước 2: dùng sigmoid đưa nó về 0–1. Bước 3: cần quyết định bộ hệ số nào tốt; log loss phạt cả độ tự tin sai. Bước 4: nhiều cột hoặc cột hiếm dễ tạo hệ số quá lớn, nên thêm regularization. Bước 5: một đường thẳng trên x không uốn được, nên đổi x thành các basis spline và TE rồi cộng trên các cột ấy.

**[Kiến thức nền]** “Tuyến tính” ở đây là tuyến tính theo hệ số trên design matrix cuối, không buộc đồ thị xác suất theo amount thô là đường thẳng. Design matrix là ma trận từng dòng giao dịch, từng cột biểu diễn số đưa vào solver. [Bài encoder](06_target_encoding_splines.md) giải thích cách tạo các cột này.

**[Từ repo]** A3 gọi recipe `A1,C=1.0`; A4 gọi `A4,C=0.5`. A1 thí nghiệm một seed trước đó dùng `C=0.5`, nên tên recipe A1 không đồng nghĩa artifact A1 và A3 giống nhau. Nguồn: V3 cell 10 dòng 254–255; exp_a_glm.py dòng 373,393.

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: logistic đơn giản ở quy tắc cộng, nhưng chất lượng phụ thuộc các cột được đưa vào phép cộng.''',
    r'''**[Kiến thức nền]** Với dòng i và cột j, `x_ij` là feature, `β_j` là hệ số, b là intercept, `y_i∈{0,1}` là nhãn:

```text
z_i = b + Σ_j β_j x_ij
p_i = 1/(1+exp(-z_i))
L = mean_i[log(1+exp(z_i)) - y_i z_i] + λ/2 Σ_j β_j²
∂L/∂β_j = mean_i[(p_i-y_i)x_ij] + λβ_j
∂L/∂b = mean_i[p_i-y_i]
```

**[Kiến thức nền]** Công thức này nghĩa là so xác suất hiện tại với nhãn, quy lỗi về mỗi cột bằng cách nhân giá trị cột, rồi điều chỉnh hệ số theo hướng giảm loss. λ là độ phạt tự quy ước trong biểu thức toán; không tự đồng nhất `λ=1/C` nếu chưa xét cách sklearn chuẩn hóa loss và sample weight.

```text
Fit: chỉ fit encoder/scaler/spline trên train được phép → tạo X_fit
     tìm β,b giảm loss → lưu cả transform và hệ số
Predict: transform dòng mới bằng các phép đã fit → z → sigmoid(z)
```

**[Từ repo]** V3 solver là `lbfgs`, một thuật toán dùng thông tin độ cong xấp xỉ để tìm nghiệm; không chạy đúng một bước gradient tay như lab. Nguồn: V3 cell 10 dòng 164–166. Định nghĩa logistic được đối chiếu với [sklearn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression).''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám dòng sau khởi tạo w=b=0, nên p=0.5. Chỉ một feature x, chưa có penalty trong bước minh họa.\n\n'+table(g['rows'],[('i','Dòng'),('x','x'),('y','y'),('p0','p ban đầu'),('g','p−y'),('gx','(p−y)x'),('z1','z sau bước'),('p1','p sau bước')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Trung bình cột `(p−y)x` = {fmt(g['gradient_w'])}; trung bình `(p−y)` = {fmt(g['gradient_b'])}. Với bước học tự đặt 0.4: `w=0−0.4×(−0.5)=0.2`, b=0. Loss giảm từ {fmt(g['loss_before'])} xuống {fmt(g['loss_after'])}. Đây là phép tính đã chạy trong `course_math.logistic_encoding`, không phải CV AUC hoặc một lần fit sklearn. Dòng 2 có nhãn 1 nhưng z âm, cho thấy một bước đơn giản chưa sửa hết lỗi.",
    code('V3',10,138,166)+r'''

| Dòng code | Ý nghĩa |
| --- | --- |
| [Từ repo] 139 | Tạo block TE và thống kê tương đối với fit_rows, apply_rows rõ ràng. |
| [Từ repo] 140–143 | Học mean/std của block tuyến tính và log trên fit_rows. |
| [Từ repo] 145–151 | Học knots và scaler của hai nhóm spline trong scope fit. |
| [Từ repo] 153–158 | Chuẩn hóa TE và học OHE; apply không được fit lại. |
| [Từ repo] 160 | Ghép mọi block thành X_fit. Đây mới là input logistic. |
| [Từ repo] 164–166 | Đặt ngân sách solver, khởi tạo LogisticRegression và fit bằng nhãn fit_rows. |

**[Từ repo]** Dòng 170–180 dùng `.transform` trên apply_rows và `decision_function`, nên trả margin. A3/A4 lấy trung bình margin qua seed, không lấy trung bình β của các mô hình có encoding khác nhau.''',
    r'''**[Từ repo]** Bảng ghi các giá trị được truyền tường minh; tham số mặc định thư viện không tự coi đã khóa. Nguồn: V1 cell 13 dòng 64–126; V3 cell 10 dòng 145–165,254–255; V51 cell 9.

| Tham số | Giá trị thật | Tăng / giảm điều gì? | Lý do khả dĩ |
| --- | --- | --- | --- |
| C | V1=1; A1/A2=0.5; A3=1; A4=0.5 | Tăng thường giảm phạt hệ số; giảm tăng shrinkage. | [Suy luận] Cân bằng độ uốn do nhiều cột và phương sai; A3/A4 có sàng lọc C trong script. |
| max_iter | V1=500; V3/FULL=600 | Tăng cho solver thêm bước; giảm có thể dừng trước hội tụ. Không trực tiếp tăng capacity như thêm cây. | [Suy luận] Giới hạn thời gian fit. |
| solver, tol | V3=`lbfgs`,1e-4 | Đổi solver thay thuật toán tìm nghiệm; tol nhỏ đòi nghiệm chính xác hơn. V1 không ghi hai giá trị này tường minh. | [Suy luận] Dữ liệu dense phù hợp solver trơn. |
| n_knots / degree | Uniform=10; quantile=7; degree=3 | Thêm knots tăng khả năng uốn; bớt knots làm trơn hơn. | [Từ repo] Risk tail thiếu knots được ghi trong RESEARCH_STATE, mục Diagnostics. |
| knots / extrapolation / include_bias | uniform hoặc quantile; linear; False | Đây là lựa chọn kiểu, không có hướng “tăng/giảm”. Quyết định đặt knots, ra ngoài miền và cột basis bỏ đi. | [Suy luận] Tránh dư intercept và kiểm soát vùng ngoài train. |
| OneHotEncoder | drop=first; sparse_output=False; handle_unknown=ignore; dtype=float32 trong V3 | Không phải tham số tăng/giảm; quyết định mã hóa và bộ nhớ. | [Suy luận] Ghép được các block dense, xử lý category apply chưa thấy. |
| Seed / averaging | A3/A4 5 seed; inner margins 2 seed | Thêm seed giảm một phần biến thiên encoding, tăng số fit; không tăng nhãn. | [Suy luận] Ổn định TE. |

**[Từ repo]** Alpha TE, clip, permutation và các block feature liệt kê đầy đủ ở [bài 06](06_target_encoding_splines.md); đây là siêu tham số encoder, không phải hệ số β được học.''',
    r'''**[Kiến thức nền]** BCE liên quan xác suất: dự đoán 0.99 cho nhãn 0 bị phạt mạnh hơn 0.6. AUC chỉ xét ai đứng trước ai giữa fraud và non-fraud. Hạ BCE có thể giữ nguyên, tăng hoặc giảm AUC; không được đổi tên loss thành AUC vì notebook in `roc_auc_score`.

**[Từ repo]** GLM dùng LogisticRegression; AUC được tính sau fit trong hàm đăng ký/evaluate. A3 margin còn được dùng làm offset, nên calibration/độ lớn margin có ảnh hưởng tới cây residual, vượt ra ngoài trọng số ensemble trực tiếp. Nguồn: V3 cell 8 dòng 39–63, cell 10 dòng 215–249.''',
    r'''**[Kiến thức nền]** Underfit xảy ra khi design matrix thiếu dạng cong hoặc tương tác cần thiết. Overfit xảy ra khi cột hiếm cho phép hệ số bám vào quá ít nhãn; tương quan giữa cột làm hệ số riêng lẻ kém ổn định. Không chuẩn hóa hoặc không hội tụ cũng có thể làm dự đoán lệch mà không phải thiếu capacity.

**[Từ repo]** A2 thêm lưới OHE 2D và có OOF lịch sử 0.9504059, thấp hơn A1 0.9504560; report quy đây là biến thiên ở Fold 4, rồi thiết kế A4 slim. Đây là dấu hiệu trong lần thử đã lưu, không phải chứng minh mọi OHE 2D đều xấu. Nguồn: experiments.jsonl dòng 1–2; FINAL_RESEARCH_REPORT §4.2. V1 TargetEncoder không truyền random_state, nên không hứa train scratch sẽ tái tạo byte-identical. Nguồn: V1 cell 13 dòng 65–75.''',
    r'''| Phiên bản | Cấu hình/đầu vào/vai trò |
| --- | --- |
| [Từ repo] V1 | Logistic + TE sklearn + spline một biến fit trước CV; base duy nhất của họ tuyến tính. |
| [Từ repo] V3 A1 → A3 | A1 một seed, C=0.5; A3 năm seed, C=1, cùng recipe A1; A3 còn dựng margin nền. |
| [Từ repo] V3 A2 → A4 | A2 có OHE 2D; A4 bỏ block này, giữ TE digit/tương tác gọn hơn, C=0.5, năm seed. |
| [Từ repo] V5.1 | Giữ A3/A4; fit GLM apply trên 100% train, train offset vẫn inner OOF. |

**[Từ repo]** Nguồn: V1 cells 7/13; V3 cell 10; exp_a_glm.py dòng 372–395; exp_a4_b6.py dòng 22–48; V51 cell 11 dòng 5–19.''',
    r'''- **[Kiến thức nền]** “Logistic là đường thẳng xác suất.” Đúng là tuyến tính trên margin theo các cột cuối; sigmoid và basis làm đồ thị xác suất cong.
- **[Từ repo]** “A3 là recipe A3.” Lệnh gọi là recipe A1, C=1, năm seed.
- **[Kiến thức nền]** “C lớn là phạt mạnh.” Với tham số C truyền trong code này, hướng regularization ngược lại.
- **[Kiến thức nền]** “TE chỉ là format dữ liệu.” TE học nhãn và phải giữ scope fit.
- **[Kiến thức nền]** “Mean hệ số bằng mean prediction.” Các encoder khác nhau và sigmoid phi tuyến khiến phép đổi chỗ này không hợp lệ nói chung.
- **[Từ repo]** “209/248 cột là bất biến.” Đây là metadata lịch sử; category hiện diện trong fold có thể làm shape thay đổi.''',
    r'''**[Kiến thức nền]** Hỏi: Vì sao logistic học được đuôi rủi ro không đơn điệu? Đáp: vì đầu vào có nhiều basis spline; hệ số cộng các basis thành một đường cong. Không phải solver tự biến một cột raw thành spline.

**[Từ repo]** Hỏi: Vì sao A3 weight trực tiếp thấp chưa đủ kết luận có thể bỏ? Đáp: A3 còn cung cấp margin cho B5/B6/C2/D2; ablation chỉ bỏ cột A3 không xóa toàn bộ phụ thuộc đó. Nguồn: V3 cells 10,12,14,16,18.

**[Kiến thức nền]** Hỏi: Tăng max_iter có chữa overfit không? Đáp: nó chủ yếu giúp hội tụ tới mục tiêu đã đặt. Muốn đổi overfit cần xét representation, regularization và validation; dừng solver sớm không thay thế thiết kế đó.'''
    ]
    lesson('01_logistic_glm.md','01. GLM: hồi quy logistic trên các cột đã biến đổi',sections)

def chapter_lightgbm():
    t=NUM['trees']
    sections=[
    '**[Kiến thức nền]** LightGBM cộng nhiều cây nhỏ, mỗi cây phân vùng những giao dịch còn cần sửa điểm rủi ro, và chọn lá đáng tách tiếp theo để giảm loss.',
    r'''**[Kiến thức nền]** Một mô hình cộng như GLM có thể cần ta viết sẵn nhiều tương tác. Cây tự hỏi các điều kiện nối tiếp, chẳng hạn rủi ro merchant cao rồi CVV bất thường, để chia các nhóm có cách sửa khác nhau. Một cây sâu dễ nhớ quá nhiều trường hợp; boosting cho phép cộng nhiều cây nông với bước sửa nhỏ.

**[Từ repo]** B2/B3 học độc lập; B5/B6 bắt đầu từ GLM margin. Các cột cây V3 là 69 feature, gồm raw và encoding chứ không phải 10 prediction ensemble. Nguồn: V3 cell 12 dòng 9–59,62–137.''',
    r'''**[Kiến thức nền]** Hình dung một nhân viên kiểm tra danh sách giao dịch theo từng nhóm. Lần đầu họ sửa nhóm dễ thấy nhất; lần tiếp theo sửa phần danh sách còn sai nhiều nhất. Leaf-wise giống quyết định tập trung vào nhóm có ích nhất để chia tiếp, thay vì bắt buộc chia mọi nhóm ở cùng một tầng. Giới hạn: cây tối ưu một tiêu chí số trong dữ liệu, không hiểu ý nghĩa gian lận và không có khả năng suy luận nguyên nhân.''',
    r'''**[Kiến thức nền]** Bước 1: cây quyết định chia theo điều kiện rồi gán một điểm cho mỗi lá, tức nhóm cuối. Bước 2: một cây có thể quá thô, nên cộng thêm cây sửa lỗi hiện tại. Bước 3: đối với xác suất, lỗi cần sửa tính trên margin bằng gradient của log loss, không chỉ đếm số dòng đoán nhãn sai. Gradient là đạo hàm bậc nhất: hướng loss tăng khi đổi margin; Hessian ở bài này là đạo hàm bậc hai: độ cong theo margin. Bước 4: hãm giá trị lá và bước học để tránh sửa quá mạnh. Bước 5: histogram gom giá trị thành bin để tìm split nhanh hơn; leaf-wise ưu tiên lá có gain lớn nhất.

**[Kiến thức nền]** Bin là một khoảng giá trị; histogram lưu tổng gradient/Hessian theo bin. Gain là mức giảm mục tiêu xấp xỉ khi thay một lá bằng hai lá. LightGBM vẫn tăng cây theo leaf-wise khi có max_depth. Hai giới hạn num_leaves và max_depth cùng ràng buộc cấu trúc. [Tài liệu Features chính thức](https://lightgbm.readthedocs.io/en/stable/Features.html).

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: “nhiều cây” không đồng nghĩa “mỗi cây sâu”; trong dự án các cây chỉ có vài lá.''',
    r'''**[Kiến thức nền]** Mô phỏng nhị phân dùng p=sigmoid(z), nhãn y và regularization λ:

```text
g_i = p_i-y_i; h_i = p_i(1-p_i)
G_leaf = Σ_i∈leaf g_i; H_leaf = Σ_i∈leaf h_i
v_leaf = -G_leaf/(H_leaf+λ)
gain = 1/2 [G_L²/(H_L+λ)+G_R²/(H_R+λ)-G_parent²/(H_parent+λ)]
z_new = z_old + η v_leaf(x)
```

**[Kiến thức nền]** Công thức này nghĩa là gom sai lệch có dấu và độ cong trong một nhóm, tìm mức sửa có phạt, chọn cách chia nhóm làm lợi nhất rồi chỉ áp một phần η của mức sửa. Đây là công thức Newton leaf đơn giản để học cơ chế; cấu hình/lựa chọn của thư viện còn có ràng buộc số dòng, bin, sampling và các chi tiết khác.

```text
Khởi tạo z hoặc dùng GLM offset
Lặp: tính g,h → quét split → tách lá tốt nhất còn hợp lệ
     gán v cho các lá → cộng ηv vào z → theo dõi validation nếu có
Dự đoán: đi qua từng cây → cộng score; với offset cộng nền đúng một lần
```''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dùng tám dòng bài 01, z ban đầu 0, λ=1 và η=0.3 để dễ nhìn thay đổi; đây không phải min_child_samples/learning_rate của FULL. Tất cả ngưỡng được quét:\n\n'+table([dict(threshold=c['threshold'],GL=c['left']['G'],HL=c['left']['H'],GR=c['right']['G'],HR=c['right']['H'],gain=c['gain']) for c in t['split_candidates']],[('threshold','Ngưỡng x≤'),('GL','G trái'),('HL','H trái'),('GR','G phải'),('HR','H phải'),('gain','Gain')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Split đầu chọn −1.5: lá trái có G=1,H=0.5 nên v=−1/1.5=−0.666667; lá phải v=0.4. Lần tách tiếp ưu tiên một lá, cuối cùng có ba lá như bảng đầu ra.\n\n"+table(t['rows'],[('i','Dòng'),('x','x'),('y','y'),('g','g'),('h','h'),('leaf_value','v lá cuối'),('z1','ηv'),('p1','p mới')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Loss trước {fmt(t['loss_before'])}, sau {fmt(t['loss_after'])}. `course_math.trees()` còn lưu ids, G, H từng lá; người học có thể cộng lại đúng các dòng. Một lần giảm toy loss không xác nhận AUC cuộc thi tăng.",
    code('V3',12,114,125)+r'''

| Nhóm dòng | Ánh xạ |
| --- | --- |
| [Từ repo] 114–115 | Dataset có nhãn gốc và init_score GLM; không đổi nhãn thành residual. |
| [Từ repo] 117 | Loss binary và metric AUC là hai chức năng khác nhau. |
| [Từ repo] 118–120 | Giới hạn capacity, sampling, penalty, seed và CPU threads. |
| [Từ repo] 122 | Chọn best_iteration theo validation nội bộ; không dùng outer validation ở đây. |
| [Từ repo] 124–125 | Prediction raw của residual tree được cộng m_va/m_te thủ công. |

**[Từ repo]** Với B2/B3, dòng 79–82 của cùng cell dùng LGBMClassifier và predict_proba, nên output là probability. B5/B6 cùng nhận margin nhưng trung bình tập seed khác nhau ở dòng 131–137.''',
    r'''**[Từ repo]** Các giá trị FULL được truyền trong V1 cell 15; V3 cell 12; V51 cell 11 dòng 34–53. Giá trị B0/B1/B4 ở exp_b_lgb.py dòng 168–228.

| Tham số | V1 / B2 / B3 / B5–B6 | Tăng lên / giảm xuống | Giải thích chọn |
| --- | --- | --- | --- |
| max_depth | 2 / 2 / 2 / 2 | Sâu hơn cho nhiều tổ hợp; nông hơn hạn chế tương tác. | [Suy luận] Hạn chế phương sai. |
| num_leaves | 4 / 3 / 4 / 4 | Nhiều lá chia nhóm chi tiết hơn; ít lá làm thô hơn. | [Từ repo] B2/B3 giữ hai topology khác nhau. |
| n_estimators hoặc cap | 2000 / 2800 / 2200 / cap3000 | Thêm vòng có thêm cơ hội sửa và overfit; giảm có thể underfit. | [Từ repo] Offset có early stopping 150; V5.1 chốt 376 vòng. |
| learning_rate | .03 / .03 / .03 / .025 | Tăng mỗi lần sửa mạnh hơn; giảm thường cần thêm cây. | [Suy luận] Ghép với số vòng và regularization. |
| subsample, subsample_freq | .8 và 1 ở cả bốn | Tăng tỷ lệ thấy nhiều dòng hơn mỗi lượt; giảm tăng nhiễu lấy mẫu. freq điều khiển chu kỳ, không phải tỷ lệ. | [Suy luận] Đa dạng hóa và giảm phương sai. |
| colsample_bytree | .8 / .70 / .75 / .55 | Tăng thấy nhiều cột mỗi cây; giảm thêm randomization nhưng có thể bỏ lỡ cột mạnh. | [Suy luận] Các TE tương quan cần capacity có kiểm soát. |
| min_child_samples | 50 / 80 / 60 / 100 | Tăng làm khó tạo lá nhỏ; giảm cho nhóm hiếm, dễ nhiễu. | [Suy luận] Nhãn fraud hiếm khiến lá nhỏ kém ổn định. |
| reg_lambda | V1 không truyền / 2 / 1 / 5 | Tăng co giá trị lá; giảm cho sửa mạnh. | [Suy luận] Offset chỉ cần sửa phần còn lại. |
| objective, metric | Offset/FULL: binary, auc | Lựa chọn loại, không tăng/giảm. BCE để fit, AUC để dừng/đánh giá. | [Từ repo] V5.1 refit không chạy lambdarank. |
| seed và threads | V1 random_state=42+fold,n_jobs=−1; V3 sd+fold,n_jobs=6; V51 seed=s+tag,num_threads≤4 | Seed khác thay sampling; thêm thread không có nghĩa capacity lớn hơn. | [Từ repo] Đây là source gốc, không được thực thi training local. |
| verbose/verbosity | −1 | Điều khiển log, không điều khiển học. | [Từ repo] Giá trị tường minh trong source. |

**[Từ repo]** B0/B1 dùng 2.200 cây, depth2/leaves4, lr .03, subsample .8/freq1, colsample .8, min_child50, seed42; khác V1 ở số vòng. B4 dùng depth3/leaves6, 1.800 cây, lr .025, colsample .55, min_child180, reg_alpha2, reg_lambda10. Vì B4 đổi nhiều tham số cùng lúc, không quy mọi chênh lệch B4–B2 riêng cho depth. `reg_alpha` phạt L1; tăng có thể triệt mức sửa nhỏ mạnh hơn. Nguồn: exp_b_lgb.py dòng 168–228.''',
    r'''**[Kiến thức nền]** Binary loss học xác suất từng dòng; AUC xét cặp khác nhãn. Đặt `metric='auc'` không thay objective binary. Early stopping chọn một chiều dài chuỗi cây theo đường AUC validation, trong khi từng cây vẫn học gradient của binary loss.

**[Từ repo]** V3 B2/B3 không early stop trong hàm standalone; B5/B6 dùng inner 90/10 để dừng. V5.1 fit cuối toàn train với rounds cố định; pilot chọn số vòng trước. Nguồn: V3 cell 12 dòng 74–82,111–125; V51 cell 13 dòng 4–17.''',
    r'''**[Kiến thức nền]** Cây quá nhiều lá có thể tách nhóm chỉ có vài fraud. Quá ít lá hoặc quá nhiều regularization có thể không sửa được tương tác. Shift của exact/TE làm các khoảng rủi ro học ở train bớt phù hợp. Với offset, quên cộng m hoặc cộng m hai lần là lỗi thang dự đoán, không phải kết luận thuật toán kém.

**[Từ repo]** B4 có OOF lịch sử 0.9503099; B2 0.9506693. Report gọi B4 overfit, nhưng cấu hình B4 khác nhiều yếu tố; bằng chứng là kết quả cả recipe ấy. B6 pilot V5.1 dao động 242–958 vòng trong rounds_5fold.csv, cho thấy độ nhạy chọn vòng ở các split đã lưu.''',
    r'''| Mốc | Thay đổi |
| --- | --- |
| [Từ repo] V1 | Một LGB depth2/leaves4 trên raw+TE. |
| [Từ repo] B0/B1 | Thử recipe feature E5.1e rồi lead2/cents/bool6bit; quyết định cuối chỉ giữ nhóm lead2 bổ sung. |
| [Từ repo] B2/B3 | Hai cây độc lập 3/4 lá, năm seed; cùng feature final. |
| [Từ repo] B5/B6 | Cây offset GLM, trung bình ba/năm seed dùng chung fit. |
| [Từ repo] V5.1 | Refit toàn train; B2/B3 giữ rounds; offset dùng 376 vòng sau pilot. |

**[Từ repo]** Nguồn: V1 cell 15; V3 cell 12; exp_b_lgb.py; V51 cells 11–13.''',
    r'''- **[Kiến thức nền]** “max_depth=2 thì bắt buộc có bốn lá.” Cây có thể có ít hơn; num_leaves=3 còn giới hạn thêm.
- **[Từ repo]** “B5 là model fit độc lập B6.” Notebook cuối lấy cùng prediction ba seed của B6.
- **[Kiến thức nền]** “Metric AUC nghĩa là gradient AUC.” Gradient phụ thuộc objective.
- **[Từ repo]** “LightGBM raw_score residual đã chứa init_score apply.” Code phải cộng margin apply thủ công.
- **[Kiến thức nền]** “Năm seed là năm dữ liệu độc lập.” Chúng dùng cùng các dòng/nhãn với ngẫu nhiên khác nhau.''',
    r'''**[Kiến thức nền]** Hỏi: Vì sao chỉ ba lá vẫn hữu ích? Đáp: mỗi cây chỉ cần sửa một vài nhóm; nhiều vòng cộng các sửa nhỏ, trong khi TE đã mang thông tin nhóm.

**[Từ repo]** Hỏi: B5 có thể giữ cùng B6 dù trùng seed không? Đáp: predictor trung bình ba và năm seed khác nhau; source và log cho thấy cả hai được giữ. Nhưng phải đo đóng góp bằng ablation phù hợp, không coi chúng độc lập.

**[Kiến thức nền]** Hỏi: Bỏ offset có giữ nguyên model cây không? Đáp: không. Gradient và Hessian lúc train thay đổi, nên split và leaf thay đổi; chỉ trừ GLM margin khỏi output không tương đương train cây không offset.'''
    ]
    proposal=t['second_best_leaf_split']
    sections[5]+=f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Ở bước tăng từ hai lên ba lá, tách lá phải tại x≤{fmt(proposal['threshold'])}; gain={fmt(proposal['gain'])}. Hai lá con có (G,H)=({fmt(proposal['left']['G'])},{fmt(proposal['left']['H'])}) và ({fmt(proposal['right']['G'])},{fmt(proposal['right']['H'])}). Đây là tách bên trong cùng một cây, chưa phải thêm vòng boosting mới. Ba lá cuối:\n\n"+table(t['final_leaves'],[('ids','Rows'),('G','G'),('H','H'),('value','v')])
    lesson('02_lightgbm.md','02. LightGBM: cây nhỏ học nối tiếp và GLM offset',sections)

def chapter_xgboost():
    t=NUM['trees']; rows=t['offset_rows']; sp=t['offset_split']
    sections=[
    '**[Kiến thức nền]** XGBoost dùng sai lệch và độ cong của loss để chọn phân vùng cây và mức sửa margin; trong C2 nó sửa tiếp từ GLM base_margin.',
    r'''**[Kiến thức nền]** Boosting cần quyết định sửa nhóm nào và bao nhiêu. Chỉ nhìn phần dư p−y chưa cho biết cùng một mức sửa margin làm probability thay đổi mạnh tới đâu; độ cong h=p(1−p) bổ sung thông tin đó. Regularization và ràng buộc lá giúp tránh dùng một mức sửa quá mạnh cho nhóm thiếu dữ liệu.

**[Từ repo]** V1 XGB depth2 không offset; V3 giữ C0 không offset và C2 có offset, thử C1 rồi bỏ. Nguồn: V1 cell 17; V3 cell 14; exp_c_xgb.py dòng 207–225.''',
    r'''**[Kiến thức nền]** Hãy hình dung chỉnh bộ giảm xóc: sai lệch cho biết cần đẩy theo chiều nào, độ cong cho biết hệ thống nhạy đến đâu với lực đẩy. Cây gom những dòng có thể dùng chung một lực sửa. Giới hạn: Hessian là đạo hàm của hàm số, không là một đại lượng vật lý; phép so sánh chỉ giúp nhớ vai trò mẫu số.''',
    r'''**[Kiến thức nền]** Cần hiểu cây → tổng các cây → loss theo margin → xấp xỉ Taylor bậc hai → giá trị lá có phạt → split gain. Taylor là xấp xỉ sự thay đổi của hàm quanh điểm hiện tại bằng đạo hàm bậc nhất và bậc hai. Sau đó mới thêm histogram để gom ứng viên split.

**[Kiến thức nền]** `lossguide` chọn lá đem lại mức giảm loss tốt để tách; `depthwise` ưu tiên theo tầng. `max_depth=0` không phải “cây độ sâu bằng không”; trong cấu hình lossguide ở đây nó bỏ giới hạn depth đó, còn max_leaves tiếp tục giới hạn số lá. Quy tắc base_margin được đối chiếu với [XGBoost Intercept](https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html).

**[Từ repo]** C0 đặt max_leaves=3; C2=5. C0 chọn rounds qua pilot nội bộ rồi refit outer train; C2 early stop khi fit trên một phần outer train. Không nên mô tả cả hai cùng một scope fit chỉ vì cùng xgboost.train. Nguồn: V3 cell 14 dòng 20–49,71–90.''',
    r'''**[Kiến thức nền]** Với mức sửa `f_i` vào margin cũ, xấp xỉ thay đổi loss là `g_i f_i + 1/2 h_i f_i²`. Công thức này nghĩa là cộng hiệu ứng tuyến tính và hiệu ứng độ cong của một bước sửa. Trong một lá có cùng giá trị v:

```text
Q(v) = Gv + 1/2(H+λ)v²
v* = -G/(H+λ)
z_total(x) = m_GLM(x) + Σ_t η v_t,leaf(x)
p(x) = sigmoid(z_total(x))
```

**[Kiến thức nền]** Công thức này nghĩa là lấy điểm GLM làm nền, cộng từng sửa của cây rồi mới sigmoid một lần. λ co độ lớn lá; η co bước thêm cây. Không sigmoid m trước rồi truyền probability làm base_margin.

```text
Fit DMatrix(X_train, label=y, base_margin=m_train_OOF)
Lặp tính g,h trên margin tổng → chọn split/leaf → cập nhật
Predict DMatrix(X_apply, base_margin=m_apply), output_margin=True
Output đã là margin tổng; không cộng m_apply lần nữa
```

**[Từ repo]** Native Booster cần iteration_range để giới hạn đến best_iteration; source C2 truyền `(0,best_iteration+1)` tường minh. [Prediction guide](https://xgboost.readthedocs.io/en/stable/prediction.html); V3 cell 14 dòng 87–90.''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám margin nền dưới đây được tự đặt, λ=3, η=.025; mô phỏng một stump, không fit thư viện.\n\n'+table(rows,[('i','Dòng'),('y','y'),('margin','m nền'),('p0','sigmoid(m)'),('g','g'),('h','h'),('delta','ηv'),('total','m+ηv'),('p1','p cuối')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Quét các ngưỡng chọn x≤{fmt(sp['threshold'])}; lá trái G={fmt(sp['left']['G'])},H={fmt(sp['left']['H'])},v={fmt(sp['left']['value'])}; lá phải G={fmt(sp['right']['G'])},H={fmt(sp['right']['H'])},v={fmt(sp['right']['value'])}. Lab lưu mọi ứng viên. Loss đổi từ {fmt(t['offset_loss_before'])} thành {fmt(t['offset_loss_after'])}. Một số dòng có thể xấu đi dù loss trung bình giảm, vì dùng chung leaf correction.",
    code('V3',14,75,90)+r'''

| Dòng | Khái niệm |
| --- | --- |
| [Từ repo] 75–79 | Cùng feature, nhưng train/early-stop/apply có base_margin phù hợp từng tập. |
| [Từ repo] 81–86 | binary:logistic là loss; AUC chỉ là eval_metric; max_leaves giới hạn cấu trúc. |
| [Từ repo] 87 | Chọn số vòng trong inner validation, cap 3.500, patience150. |
| [Từ repo] 89–90 | Lấy margin ở best range, đã gồm baseline; test còn average qua folds. |''',
    r'''**[Từ repo]** Nguồn: V1 cell 3/17; V3 cell 14; exp_c_xgb.py dòng 207–219; V51 cell 11 dòng 54–72.

| Tham số | V1 / C0 / C1 nghiên cứu / C2 | Tăng / giảm và lý do |
| --- | --- | --- |
| max_depth, max_leaves, grow_policy | 2,không truyền,không truyền / 0,3,lossguide / 0,4,lossguide / 0,5,lossguide | Thêm depth/leaves tăng partition; giảm hạn chế tương tác. [Suy luận] C0/C2 giữ hai dạng tín hiệu. |
| learning_rate | .03 / .03 / .03 / .025 | Tăng sửa mạnh; giảm cần nhiều vòng. [Suy luận] Offset ưu tiên bước nhỏ. |
| num_boost_round | 3000 / cap4500 rồi pilot×1.08 clip600–4400 / cùng cơ chế C0 / cap3500 | Tăng ngân sách, không đảm bảo AUC tăng. V5.1 C0=2543,C2=844 từ median×1.10. |
| subsample | .8 tất cả | Tăng dùng nhiều dòng mỗi cây, giảm thêm nhiễu sampling. |
| colsample_bytree | .8 / .65 / .65 / .5 | Tăng dùng nhiều cột, giảm randomize mạnh hơn. |
| min_child_weight | V1 không truyền / 15 / 10 / 10 | Tăng yêu cầu Hessian lớn hơn trong lá; giảm cho phép lá yếu/hiếm. Đây không trực tiếp là số dòng. |
| reg_lambda | V1 không truyền / 3 / 2 / 3 | Tăng co leaf, giảm sửa mạnh hơn. |
| max_bin, max_cat_to_onehot | V1 không truyền / 256,8 cho V3 | Nhiều bin phân giải mịn hơn; threshold onehot đổi cách xử lý categorical, không là số feature luôn được thêm. |
| objective, eval_metric, tree_method | binary:logistic,auc,hist | Lựa chọn kiểu; classification loss, AUC validation, histogram splits. |
| device | V1/V3 tự phát hiện CUDA rồi fallback CPU; V51 USE_GPU mặc định False | Thiết bị thực thi, không tự tạo thêm nhãn hoặc kiến trúc. |
| seed, nthread | V1 seed+fold,−1; V3 seed+fold,6; V51 s+tag,≤4 | Seed thay sampling/TE; thread là tài nguyên, không “độ học”. |
| early_stopping_rounds | V1 không dùng; V3 pilot/C2=150 | Tăng chờ lâu hơn trước khi dừng, giảm dễ dừng sớm vì noise. |
| enable_categorical, output_margin, iteration_range | True; True; [0,best+1) ở C2 | Công tắc input/output, không có hướng tăng/giảm; thiếu margin hoặc sai range đổi prediction. |

**[Từ repo]** Source V5.1 có rank:pairwise khi `rank=True`, nhưng full_refit gọi mặc định False. Không gán loss ranking cho C2 của V5.1. Nguồn: V51 cell 11 dòng 57–72, cell 13 dòng 17.''',
    r'''**[Kiến thức nền]** Binary logistic loss tối ưu xác suất từng dòng. AUC không phân biệt hai score có cùng thứ hạng dù thang khác; Hessian và gradient lại phụ thuộc thang margin. Vì thế offset sai thang có thể làm quá trình học rất khác dù baseline xếp hạng khá.

**[Từ repo]** C2 nhận GLM margin chứ không probability. Biến thể ranking nằm ngoài TASK refit; không giải thích gain C2 bằng việc trực tiếp tối ưu AUC.''',
    r'''**[Kiến thức nền]** Lỗi thường gặp là đưa probability vào base_margin, quên cấp base_margin khi predict, cộng hai lần hoặc dùng train margin in-sample. Cây cũng có thể underfit nếu min_child_weight lớn hay cap quá thấp; overfit nếu partition bám vào noise.

**[Từ repo]** Pilot C2 V5.1 có số vòng `[767,74,191,1284,900]`; rounds cuối844. Đây là độ nhạy early stopping thật trong artifact, không chứng minh một nguyên nhân public/private. C1 thay cả số lá/min_child_weight/λ, nên so C1–C0 không phải ablation một yếu tố. Nguồn: rounds_5fold.csv; exp_c_xgb.py dòng 207–219.''',
    r'''| Mốc | Hành vi |
| --- | --- |
| [Từ repo] V1 | Depth2, ba seed, fit 90% outer train, 3.000 vòng; output margin. |
| [Từ repo] V3 C0 | Năm seed, lossguide3 lá; pilot chọn rounds rồi fit cả outer train. |
| [Từ repo] V3 C1 | Thử4 lá, min_child10,λ2; bị pruning. |
| [Từ repo] V3 C2 | Năm seed, GLM base_margin,5 lá, early stop nội bộ. |
| [Từ repo] V5.1 | Giữ C0/C2, fit toàn train với rounds chốt từ năm pilot. |

**[Từ repo]** Nguồn: V1 cell17; V3 cell14; exp_c_xgb.py; V51 cells11–13.''',
    r'''- **[Kiến thức nền]** “max_depth=0 là không có cây.” Với cấu hình này giới hạn lá vẫn hoạt động.
- **[Kiến thức nền]** “min_child_weight=10 là mười dòng.” Nó ràng buộc tổng Hessian.
- **[Từ repo]** “output_margin bỏ base_margin.” Khi DMatrix apply có baseline, code lấy margin tổng.
- **[Kiến thức nền]** “Giữ AUC GLM mà đổi thang margin không ảnh hưởng cây.” Gradient/Hessian thay đổi.
- **[Từ repo]** “C2 luôn train 80% toàn train.” V3 dùng inner early-stop subset; V5.1 final fit100%.''',
    r'''**[Kiến thức nền]** Hỏi: Vì sao dùng Hessian? Đáp: để lượng hóa độ cong loss, biến tổng sai lệch thành mức sửa có quy mô hợp lý trong lá.

**[Từ repo]** Hỏi: Vì sao source không cộng GLM ngoài predict như LightGBM? Đáp: XGBoost nhận baseline trong DMatrix apply và đưa nó vào margin output; cộng ngoài sẽ đếm hai lần. Nguồn: V3 cell14 dòng75–90.

**[Kiến thức nền]** Hỏi: Lấy margin của full GLM trên chính train làm offset có ổn không? Đáp: các dòng train sẽ thấy điểm nền được học từ nhãn của mình; cần margin ngoài mẫu và các encoder cũng phải fit đúng bên trong split.'''
    ]
    lesson('03_xgboost.md','03. XGBoost: gradient, Hessian và base_margin',sections)

def chapter_catboost():
    c=NUM['catboost_symmetry']
    sections=[
    '**[Kiến thức nền]** CatBoost trong họ cây của dự án tạo một cách phân vùng khác để sửa margin, với các cây đối xứng và khả năng nhận cột categorical.',
    r'''**[Kiến thức nền]** Các thư viện có thể dùng cùng loss nhưng tìm các phân vùng khác nhau do cấu trúc cây, mã hóa category và thuật toán tìm split. Một thành viên có AUC riêng thấp hơn vẫn có thể bổ sung cho ensemble nếu sửa những cặp mà các thành viên khác xếp sai.

**[Từ repo]** D1 là cây không offset; D2 dùng GLM baseline. Cả hai giữ trong 10 thành viên dù D1 có OOF riêng 0.9498938, thấp hơn nhiều thành viên khác. Nguồn: V3 cell16; experiments.jsonl dòng15–16; manifest members.''',
    r'''**[Kiến thức nền]** Cây đối xứng giống một phiếu kiểm tra: tất cả giao dịch trả lời cùng câu hỏi thứ nhất, sau đó cùng câu hỏi thứ hai, rồi điểm cuối phụ thuộc tổ hợp câu trả lời. Cây thường có thể hỏi câu khác nhau ở hai nhánh cùng tầng. Giới hạn: cùng điều kiện ở mỗi tầng không có nghĩa mọi lá có cùng điểm; dữ liệu trong các lá vẫn khác nhau.''',
    r'''**[Kiến thức nền]** Bắt đầu từ cây có hai nhánh. Thêm một tầng cho phép bốn tổ hợp; cây đối xứng dùng chung điều kiện tầng đó ở mọi nhánh. Sau đó cộng nhiều cây có cấu trúc như vậy bằng boosting. CatBoost còn có cách xử lý category bằng one-hot hoặc thống kê theo nhãn có kiểm soát. Không được gộp “ordered target statistics”, tức mã hóa bằng các mẫu đi trước trong một thứ tự, với “Ordered boosting”, tức một chế độ huấn luyện: đó là hai khái niệm liên quan nhưng khác nhau.

**[Kiến thức nền]** Grow policy SymmetricTree và one_hot_max_size được mô tả trong [CatBoost common parameters](https://catboost.ai/docs/en/references/training-parameters/common). Repo không truyền boosting_type hay grow_policy tường minh; vì vậy mô tả cơ chế symmetric theo policy mặc định được ghi trong tài liệu, nhưng không tự khẳng định run lịch sử đã ép Ordered boosting. Các TE tự viết trong 69 cột vẫn là bước riêng trước CatBoost.

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: CatBoost không đồng nghĩa mọi category luôn được target-encode, và tên thư viện không đủ xác định mọi default của lần chạy.''',
    r'''**[Kiến thức nền]** Đặt `q_d(x)` là câu trả lời 0/1 cho điều kiện tại tầng d. Cây đối xứng độ sâu D xác định:

```text
leaf_id(x) = Σ_(d=0..D-1) 2^d q_d(x)
z(x) = m(x) + Σ_t η v_t,leaf_id(x)
p(x) = sigmoid(z(x))
```

**[Kiến thức nền]** Công thức này nghĩa là ghép các câu trả lời thành chỉ số lá rồi cộng điểm lá của từng cây vào margin nền. Cách đánh số bit trong lab là quy ước dạy học; không khẳng định trùng internal leaf index của CatBoost. Công thức Newton lá từ bài 02 giúp nhìn một lần gán điểm; thư viện có leaf estimation và regularization chi tiết hơn.

```text
Tạo Pool với tên categorical và baseline nếu D2
Theo từng vòng: chọn điều kiện chung từng tầng → ước lượng điểm lá
Theo dõi eval_set để dừng nếu cần
Predict Pool apply có baseline; RawFormulaVal là margin tổng
```''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Cây depth2, câu hỏi tầng0 là `x>0.5`; tầng1 là `flag=1` trên cả hai nhánh. λ=1.5,η=.3 của lab tự đặt, không phải run CatBoost FULL.\n\n'+table(c['rows'],[('i','Dòng'),('x','x'),('flag','flag'),('y','y'),('split0','q0'),('split1','q1'),('leaf_id','q0+2q1'),('leaf_value','v'),('z','ηv'),('p','p')])+'\n\n'+table(c['leaves'],[('leaf_id','Lá'),('ids','Dòng trong lá'),('G','G'),('H','H'),('value','−G/(H+λ)')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Loss từ {fmt(c['loss_before'])} xuống {fmt(c['loss_after'])}. Lá có tổng gradient bằng không nhận correction bằng không trong mô phỏng này, dù chứa cả hai lớp. Xem `course_math.symmetric_tree`.",
    code('V3',16,79,92)+r'''

| Dòng | Khái niệm |
| --- | --- |
| [Từ repo] 79–82 | Tạo Pool train/es/validation/test với baseline tương ứng; cột categorical chuyển string tại prepare_cat_df. |
| [Từ repo] 84–88 | Khởi tạo model D2; giữ depth3, nhỏ hơn một cấu trúc cây tùy ý sâu. |
| [Từ repo] 89 | Dừng theo eval_set nội bộ. |
| [Từ repo] 91–92 | RawFormulaVal đã gồm baseline trong Pool; chỉ average, không cộng lại GLM. |

**[Từ repo]** D1 dùng Pool không baseline và thêm random_strength=1.5 ở dòng39–43 cùng cell.''',
    r'''**[Từ repo]** Nguồn: V3 cell16 dòng16–44,64–89; V51 cell11 dòng73–88; rounds_full.json.

| Tham số | D1 / D2 | Tăng / giảm và lý do |
| --- | --- | --- |
| depth | 3 / 3 | Thêm tầng có thể nhân đôi số lá; giảm làm câu hỏi ít tổ hợp hơn. [Suy luận] Kiểm soát phương sai. |
| iterations | cap4000 / cap3000 trong V3; FULL refit3611 /1178 | Tăng ngân sách cộng cây; giảm dễ underfit; phải xét early stopping. |
| learning_rate | .03 / .025 | Tăng bước sửa mạnh hơn; giảm cần thêm cây. |
| l2_leaf_reg | 10 /15 | Tăng hãm leaf values, giảm cho sửa mạnh hơn. [Suy luận] D2 sửa residual nên cần capacity vừa phải. |
| random_strength | D1=1.5; D2 không truyền | Tăng thêm nhiễu cho chọn split theo cơ chế thư viện; không phải dropout neural. Default D2 chưa được pin bằng source. |
| one_hot_max_size | 16 /16 | Tăng ngưỡng có thể đưa nhiều categorical sang one-hot; giảm có thể dùng cách mã hóa khác. Không thêm 16 cột cố định. |
| eval_metric | V3 CAT_EVAL_METRIC từ probe; V51 AUC | Metric dừng/đánh giá; không tự thay loss. D1/D2 không đặt loss_function tường minh. |
| metric_period | V3 FULL25 | Chu kỳ báo/tính metric; tăng thưa hơn. Không phải số vòng cuối. |
| task_type | V3 probe GPU/CPU; V51 USE_GPU quyết định, mặc định CPU | Thiết bị; default phụ thuộc môi trường cần kiểm lại nếu tái lập. |
| random_seed | sd+fold hoặc s+tag | Đổi seed thay ngẫu nhiên; không có hướng lớn/nhỏ tốt hơn. |
| early_stopping_rounds | 150 ở các fit có eval_set | Chờ lâu hơn/ít hơn trước khi dừng. Fit final dùng rounds chốt. |
| verbose,allow_writing_files | 0/False; V51 False/False | Điều khiển log/file phụ, không capacity. |
| thread_count | V51≤4; V3 constructor không truyền | Tài nguyên, không tham số học được. Không hứa source V3 đã giới hạn mọi estimator như notebook mới. |

**[Từ repo]** D1 ba seed, D2 năm seed; không có D2 3seed artifact riêng dù tên dự phòng xuất hiện trong pool script. Xem kiểm kê §5.''',
    r'''**[Kiến thức nền]** Mục tiêu nhị phân của CatBoost là học xác suất theo nhãn; AUC là metric evaluation ở code. Category handling và cấu trúc symmetric thay cách tìm hàm, không biến mục tiêu thành AUC pairwise. Với D2, baseline đi vào quá trình tính lỗi nên cây sửa phần GLM chưa giải thích tốt.

**[Từ repo]** Không có loss_function='AUC' trong constructor đang xét; không ghi CatBoost trực tiếp tối ưu AUC từ mỗi cây. Nguồn: V3 cell16 dòng39–43,84–88.''',
    r'''**[Kiến thức nền]** Một điều kiện chung mỗi tầng có thể quá hạn chế nếu các nhánh cần câu hỏi rất khác nhau. Ngược lại, tăng depth nhanh làm nhiều lá thiếu quan sát. Baseline sai thang, sai thứ tự hoặc cộng hai lần cũng tạo lỗi lớn dù CatBoost fit không báo exception.

**[Từ repo]** D2 pilot V5.1 là `[1553,63,31,1154,1071]`, median1071 rồi round×1.10=1178. Dao động 31–1553 vòng là bằng chứng độ nhạy trong run ấy. Không dùng nó làm bằng chứng nhân quả D2 gây gap public/private. Nguồn: rounds_5fold.csv và rounds_full.json.''',
    r'''| Phiên bản | CatBoost |
| --- | --- |
| [Từ repo] V1 | Không tham gia predictor ba họ của V1. |
| [Từ repo] V3 D1 | Cây độc lập ba seed; giữ để phối. |
| [Từ repo] V3 D2 | Cây GLM-baseline năm seed; giữ. |
| [Từ repo] V5.1 | Refit D1/D2 toàn train, chốt vòng trước; seed policy giữ. |

**[Từ repo]** Nguồn: V1 cells13–17; V3 cell16/18; V51 cell13.''',
    r'''- **[Kiến thức nền]** “Đối xứng là các lá cùng giá trị.” Chỉ điều kiện split mỗi tầng được dùng chung.
- **[Từ repo]** “CatBoost trong repo chắc chắn Ordered boosting.” Source không đặt boosting_type; không kết luận từ tên thư viện.
- **[Kiến thức nền]** “Category dưới ngưỡng one-hot luôn dùng target statistics.” Cách xử lý tùy ngưỡng và cấu hình.
- **[Từ repo]** “D2 cần cộng GLM sau RawFormulaVal.” Source Pool baseline đã có trong margin output.
- **[Kiến thức nền]** “AUC riêng thấp thì ensemble weight phải bằng không.” Đóng góp còn phụ thuộc sai số tương đối với các thành viên khác.''',
    r'''**[Kiến thức nền]** Hỏi: Vì sao symmetric trees có thể bổ sung cho LightGBM? Đáp: chúng hạn chế phân vùng khác nhau nên các cặp lỗi có thể khác; phải kiểm bằng OOF/ablation, không chỉ nói diversity.

**[Từ repo]** Hỏi: D1 dùng các input nào? Đáp: design_df 69 cột, năm raw categorical chuyển string, không baseline; D2 thêm baseline ngoài ma trận feature qua Pool. Nguồn: V3 cell12/16.

**[Kiến thức nền]** Hỏi: Nếu bỏ baseline lúc predict D2? Đáp: điểm apply không còn tương ứng điểm mà loss lúc fit dùng; phải truyền đúng baseline theo hợp đồng API, không trộn lẫn raw và probability.'''
    ]
    sections[5]+='\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Hai điều kiện split của lab được đặt sẵn để nhìn cấu trúc đối xứng và phép tính leaf; chưa chạy thuật toán chọn split thật của CatBoost. Giá trị lá dùng công thức Newton đơn giản, không giả là toàn bộ leaf estimation của thư viện.'
    lesson('04_catboost.md','04. CatBoost: cây đối xứng và baseline',sections)

def chapter_histgbdt():
    t=NUM['trees']
    sections=[
    '**[Từ repo]** D3 là HistGradientBoostingClassifier của sklearn, một họ cây histogram đã thử trong V3 research rồi loại, không phải EBM và không có trong predictor V5.1.',
    r'''**[Kiến thức nền]** Histogram giảm việc phải xem mọi ngưỡng giá trị liên tục khi tìm split: gom gần nhau vào bin, cộng gradient/Hessian theo bin, quét ranh giới bin. D3 được thử như một cách học cây khác trên cùng representation, không phải thêm nhãn hay feature bên ngoài.

**[Từ repo]** D3 nhận design_df từ V3 tree builder; code định nghĩa ở exp_d_cat_ebm.py dòng245–277. Tên file có EBM nhưng constructor là HistGradientBoostingClassifier.''',
    r'''**[Kiến thức nền]** Thay vì xem từng hóa đơn riêng khi tìm ranh giới nhóm, ta xếp hóa đơn vào các ngăn khoảng giá trị, rồi cộng số cần sửa trong mỗi ngăn. Quét bốn ngăn dễ hơn quét hàng nghìn giá trị. Giới hạn: gom bin có thể làm mất một ngưỡng tốt nằm bên trong ngăn; binning không bảo đảm chống overfit.''',
    r'''**[Kiến thức nền]** Cây → boosting → gradient/Hessian → bins → quét tổng tích lũy. Từ bài 02, giữ nguyên ý tưởng mức sửa theo lá; chỉ đổi tập ứng viên split sang các biên bin. `max_leaf_nodes` là số lá tối đa; `max_depth` chặn chiều dài đường đi; `min_samples_leaf` ngăn lá quá ít dòng. Early stopping nội bộ lại là một bước chọn số vòng.

**[Kiến thức nền]** HGB của sklearn là implementation riêng, được tài liệu ghi nhận chịu ảnh hưởng từ LightGBM, không phải LightGBM bị đổi tên. [Sklearn histogram boosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting).

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: “histogram” mô tả cách tìm split nhanh, không đồng nghĩa mô hình cộng tuyến tính EBM.''',
    r'''**[Kiến thức nền]** Với bin k, lưu `G_k=Σ g_i` và `H_k=Σ h_i`. Ở ranh giới b:

```text
G_L=Σ_(k≤b)G_k; H_L=Σ_(k≤b)H_k
G_R=G_total-G_L; H_R=H_total-H_L
v_L=-G_L/(H_L+λ); v_R=-G_R/(H_R+λ)
```

**[Kiến thức nền]** Công thức này nghĩa là tổng một phía có thể suy ra phía còn lại bằng phép trừ, rồi so lợi ích split. Lab dùng binary Newton leaf đơn giản; không tái cài toàn bộ HGB, categorical splits hoặc stopping của sklearn.

```text
Fit bins từ train → khởi tạo margin → mỗi vòng tạo histogram g,h
Quét biên bin hợp lệ → tạo cây → cộng shrinkage × leaf
Dừng nội bộ nếu metric không cải thiện → predict bằng bins đã fit
```''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám x của bài 01 được chia thành bốn bin, mỗi bin hai dòng.\n\n'+table(t['histogram'],[('bin','Bin'),('ids','Các dòng'),('G','Σg'),('H','Σh')])+'\n\n'+table([dict(boundary=s['boundary_after_bin'],gain=s['gain'],left=s['left']['value'],right=s['right']['value']) for s in t['histogram_candidates']],[('boundary','Biên sau bin'),('gain','Gain'),('left','v trái'),('right','v phải')])+'\n\n'+table(t['histogram_rows'],[('i','Dòng'),('bin','Bin'),('x','x'),('y','y'),('z','margin mới'),('p','p mới')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dùng λ=1,η=.3 tự đặt; loss sau stump = {fmt(t['histogram_loss_after'])}. Không mang min_samples_leaf80 của D3 áp vào tám dòng rồi nói đã fit được D3.",
    r'''**[Từ repo]** exp_d_cat_ebm.py dòng262–270; [bản đọc](evidence/source_views/exp_d_cat_ebm.py).

```python
hgb = HistGradientBoostingClassifier(
    max_iter=1500, learning_rate=0.03, max_leaf_nodes=4, max_depth=2,
    min_samples_leaf=80, l2_regularization=5.0, early_stopping=True,
    validation_fraction=0.1, n_iter_no_change=50, categorical_features=cat_cols,
    random_state=sd + fold,
)
hgb.fit(X_df.iloc[tr_i], y_all[tr_i])
oof_s[va_i] = hgb.decision_function(X_df.iloc[va_i])
test_s += hgb.decision_function(X_df.iloc[n_train:n_total]) / len(ctx['cv_splits'])
```

**[Từ repo]** Dòng262–267 cấu hình capacity/stopping và categorical;268 fit outer train;269 gán score ngoài fold;270 average test qua folds. Dòng257–275 lặp ba seed rồi average margin. Bản lab chỉ mô phỏng phép tính histogram, không import và chạy constructor này.''',
    r'''| Tham số | [Từ repo] Giá trị D3 | Tăng / giảm; lý do khả dĩ |
| --- | --- | --- |
| max_iter, learning_rate | 1500,.03 | Thêm vòng hoặc tăng bước sửa mạnh hơn; giảm có thể underfit. [Suy luận] Nhiều cây nhỏ có kiểm soát. |
| max_leaf_nodes,max_depth | 4,2 | Tăng cho nhiều phân vùng; giảm hạn chế tương tác. |
| min_samples_leaf | 80 | Tăng loại các nhóm nhỏ; giảm bắt tín hiệu hiếm nhưng tăng noise. |
| l2_regularization | 5 | Tăng co leaf, giảm cho sửa mạnh hơn. |
| early_stopping | True | Bật chọn số vòng nội bộ; tắt dùng đủ ngân sách. |
| validation_fraction | .1 | Tăng giữ nhiều dòng cho stopping, ít dòng trực tiếp fit; giảm ngược lại. |
| n_iter_no_change | 50 | Tăng chờ dài hơn; giảm dễ dừng vì biến thiên. |
| categorical_features | năm tên raw categorical | Danh sách loại cột, không phải thông số số lượng lá. |
| random_state,seeds | sd+fold;7,42,2026 | Thay ngẫu nhiên; không có hướng seed lớn tốt hơn. |

**[Từ repo]** Nguồn: script dòng250–277. `max_bins`, `loss` và các default khác không được truyền tường minh; ⚠️ KHÔNG TÌM THẤY pin default của environment D3 trong riêng đoạn code này.''',
    r'''**[Kiến thức nền]** Đây vẫn là classifier boosting nhị phân: bins thay việc tìm split, không đổi tiêu chí thành ROC-AUC. Kết quả AUC được tính khi evaluate_and_save sau prediction; không thể kết luận “histogram tối ưu AUC” từ một dòng log metric.

**[Từ repo]** Metadata output gọi `decision_function_logits`; đây là thang margin để đưa vào ứng viên meta, không phải probability. Nguồn: script dòng269–277.''',
    r'''**[Kiến thức nền]** Bin quá thô bỏ lỡ ranh giới quan trọng; bin quá mịn cộng với cây lớn có thể bám noise. Giới hạn lá lớn và stopping có thể underfit. Categorical conversion hoặc shape sai làm implementation thất bại trước khi có metric.

**[Từ repo]** D3 OOF lịch sử0.9501814; report ghi loại khỏi ensemble vì removal tăng khoảng0.000002. Đó là marginal selection trên pool đã thử, không chứng minh D3 vô dụng ở dữ liệu khác. Nguồn: experiments.jsonl dòng17; FINAL_RESEARCH_REPORT §5.2.''',
    r'''| Mốc | Trạng thái |
| --- | --- |
| [Từ repo] V1 | Không có D3 trong ba họ predictor. |
| [Từ repo] V3 research | Có source và checkpoint D3, ba seed. |
| [Từ repo] V3 final | Không có D3 trong MEMBERS. |
| [Từ repo] V5.1 | Không refit D3; có chữ EBM ở nhánh dùng chung khác nhưng TASK refit không chạy. |

**[Từ repo]** Nguồn: V1 cells13–17; exp_d_cat_ebm.py; V3 cell18; V51 cell4/16.''',
    r'''- **[Từ repo]** “D3 là EBM vì tên script.” Constructor xác định nó là HistGradientBoostingClassifier.
- **[Kiến thức nền]** “Có histogram nghĩa là giống hệt LightGBM.” Đó chỉ là một thành phần của thuật toán.
- **[Từ repo]** “Đã thử thì final phải có.” D3 không nằm trong MEMBERS.
- **[Kiến thức nền]** “Một bin chỉ chứa một nhãn.” Bin chứa các dòng theo feature, có thể cả hai lớp.
- **[Kiến thức nền]** “Binning làm train/test cùng phân phối.” Nó không có bảo đảm ấy.''',
    r'''**[Kiến thức nền]** Hỏi: Vì sao cộng histogram nhanh? Đáp: quét tổng theo số bin thay vì mọi giá trị độc nhất, và dùng tổng toàn trừ phía trái để lấy phía phải.

**[Từ repo]** Hỏi: Vì sao vẫn phải dạy D3? Đáp: nó là ứng viên có code/log trên luồng nghiên cứu V3, và là chỗ tên file dễ dẫn tới giải thích nhầm EBM.

**[Kiến thức nền]** Hỏi: Bỏ một model giúp AUC có chứng minh model đó overfit không? Đáp: chưa đủ; nó có thể không bổ sung trong pool hoặc khác thang. Cần validation và ablation phù hợp để tách nguyên nhân.'''
    ]
    sections[6]=script_code('exp_d_cat_ebm.py',262,270)+r'''

**[Từ repo]** Dòng262–267 cấu hình capacity/stopping và categorical;268 fit outer train;269 gán score ngoài fold;270 average test qua folds. Dòng257–275 lặp ba seed rồi average margin. Bản lab chỉ mô phỏng phép tính histogram, không import và chạy constructor này.'''
    lesson('05_histgbdt_research.md','05. HistGBDT: ứng viên D3 trong nghiên cứu V3',sections)

def chapter_encoding():
    e=NUM['glm_encoding']
    sections=[
    '**[Kiến thức nền]** Encoder và spline biến giá trị giao dịch thành những cột mà logistic hoặc cây dễ học, còn cross-fitting ngăn cột học nhãn của chính dòng cần dự đoán.',
    r'''**[Kiến thức nền]** Giá trị category không có độ lớn số tự nhiên; một số liên tục có thể mang pattern ở phần nguyên, thập phân hoặc vùng giá trị. Mã số category tùy tiện không nói được rủi ro. TE tóm tắt rủi ro của nhóm; spline cung cấp những đường cơ sở mềm. Chúng giải quyết representation, không tự quyết định AUC của predictor cuối.

**[Từ repo]** V3 GLM dùng exact/digit/interactions TE; cây dùng int/decimal/exact/lead2 TE và các feature không nhãn. Nguồn: V3 cell10 dòng58–130; cell12 dòng9–59.''',
    r'''**[Kiến thức nền]** TE giống đọc hồ sơ của những giao dịch khác trong cùng nhóm để đưa ra nhận xét về giao dịch hiện tại. Nếu nhìn luôn kết quả của chính hồ sơ đang chấm thì bài kiểm tra đã bị lộ đáp án. Smoothing giống hỏi ý kiến tỷ lệ chung khi hồ sơ nhóm quá ít. Spline giống bộ thước mềm đặt ở nhiều vùng trục x, rồi học cách cộng các thước. Giới hạn: nhóm giống nhau không có nghĩa nguyên nhân giống nhau; smoothing không tạo thêm quan sát thật.''',
    r'''**[Kiến thức nền]** Bước1: đếm số dòng n và số fraud s trong nhóm. Bước2: n nhỏ làm tỷ lệ s/n rất nhiễu, nên thêm prior có trọng số α. Bước3: đổi tỷ lệ thành log-odds để phù hợp phép cộng margin. Bước4: nếu dùng nhãn chính dòng train khi tạo cột, downstream model được nhìn đáp án gián tiếp; phải chia inner folds để mã hóa nó từ các fold còn lại. Bước5: khi apply sang validation/test, dùng bảng học từ toàn phần train được phép.

**[Kiến thức nền]** Cross-fitting là đổi chỗ phần dùng để fit và phần nhận encoding sao cho mỗi dòng nhận một kết quả ngoài phần fit của nó. Không phải cứ gọi fit rồi transform cùng X là có cơ chế này; sklearn TargetEncoder phân biệt rõ [fit_transform và fit().transform()](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html).

**[Kiến thức nền]** Với spline, thêm một hệ số raw x chỉ cho một hướng tác động cố định; nhiều basis cho tác động thay đổi theo vùng. Uniform knots chia đều khoảng giá trị; quantile knots phân bổ theo mật độ dữ liệu. [SplineTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html) tạo B-spline basis; không đồng nhất với natural spline chỉ vì comment.''',
    r'''**[Kiến thức nền]** Trong phần dữ liệu được phép fit F, prior π là mean nhãn trong F. Với nhóm c:

```text
p_c = (s_c + α π)/(n_c+α)
z_c = log(p_c/(1-p_c))
```

**[Kiến thức nền]** Công thức này nghĩa là trộn tỷ lệ nhóm với tỷ lệ chung, nhóm nhiều quan sát được tin hơn. Nhóm chưa thấy n=s=0 trả về π. Với dòng train ở inner fold k, cả s,n và π phải tính trên `F \ k`, không dùng prior đã nhìn chính nhãn bị loại.

```text
Fit outer train F: với từng key, chia inner folds
  Mỗi inner held: fit bảng/prior trên F trừ held → encode held
Apply outer validation/test: dùng bảng/prior từ F
Fit scaler/knots/OHE trên fit_rows của scope đang học
```

**[Kiến thức nền]** Cơ sở minh họa spline dùng `h_k(x)=max(x-k,0)^3`; công thức này nghĩa là một thành phần cubic chỉ bắt đầu hoạt động sau knot k. Không phải các giá trị basis của SplineTransformer trong repo.''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám dòng nhóm A/B/C/D, α=2, hai inner folds. Mỗi nhóm có hai dòng ở hai folds khác nhau.\n\n'+table(e['te_rows'],[('i','Dòng'),('group','Nhóm'),('fold','Fold nhận'),('y','y'),('n','n được phép'),('s','s được phép'),('prior','π ngoài fold'),('p','p TE'),('z','logit TE')])+r'''

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dòng0 chỉ nhìn dòng1 cùng nhóm và các nhóm ngoài fold0: n=1,s=0,π=.5 nên p=(0+2×.5)/(1+2)=1/3. Đổi nhãn dòng0 không đổi encoding dòng0; lab đã kiểm điều này. Khi apply, dùng cả tám dòng:

'''+table(e['te_apply'],[('group','Nhóm apply'),('n','n'),('s','s'),('p','p'),('z','z')])+r'''

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Cùng nhìn đường cong trên tám x nhỏ bằng `z=-1+.4x+.2h0−.3h1`:

'''+table(e['spline_hinge_rows'],[('x','x'),('h0','x³ sau0'),('h1','(x−1)³ sau1'),('z','z'),('p','sigmoid(z)')])+r'''

**[Kiến thức nền]** Các bảng được tạo bởi lab thư viện chuẩn; sklearn/SciPy không có trong interpreter audit nên chưa chạy lại B-spline transformer thật. Không ghi PASS cho việc tái tạo chính xác design matrix sklearn.''',
    code('V3',10,81,107)+r'''

**[Từ repo]** Dòng81–85 lần lượt chọn cột, tăng chỉ số key, chọn alpha, tạo permutation riêng và gọi encoder exact. Dòng87–91 lặp các key digit nền;93–107 chỉ thêm các key A4. Hai group biến tương đối/frequency phía sau không đọc nhãn. Hàm encoder cốt lõi ở V3 cell7 tính prior/count/positives từ các rows được truyền và ghi đè train rows theo inner fold. Không fit bảng bằng validation labels.

**[Từ repo]** Spline/scaler thực sự ở V3 cell10 dòng145–151 và OHE ở157–158, bên trong fit_predict_glm; riêng V1 cell7 dòng75–79 fit spline trước CV trên train+test không nhãn.''',
    r'''| Nhóm | [Từ repo] Giá trị thật | Tăng / giảm; lý do khả dĩ |
| --- | --- | --- |
| GLM V1 TargetEncoder | smooth50,cv5 | Smooth tăng kéo về prior; giảm nhạy nhóm. Thêm inner folds làm phần fit mỗi encoder lớn hơn nhưng tăng chi phí; không tự bảo đảm metric tốt. |
| GLM V3 exact | continuous α50; categorical/count/bool α30 | α tăng co mạnh hơn; giảm nhạy nhóm hiếm. [Suy luận] Các nhóm có độ hiếm khác nhau. |
| GLM digit / A4 thêm digit | α50; A4 interactions α30 | Cùng cơ chế smoothing, không phải logistic regularization C. |
| Tree V1/V3 int/dec | α100 | Co nhóm mạnh hơn exact. [Suy luận] Giảm noise của các phần số. |
| Tree exact / lead2 | α20 /50 | α thấp hơn cho exact không chứng minh exact luôn đáng tin hơn; là recipe đã chọn. |
| Số inner folds TE tự viết | 5; permutation theo key | Đổi số folds thay n của bảng và noise tương quan. Chưa có ablation mới trong lượt này. |
| Clip probability TE / meta | TE1e-6; V1 GLM logit clip1e-4 | Clip lớn hơn giới hạn tail margin mạnh hơn; nhỏ hơn cho tail lớn, nhạy giá trị sát0/1. |
| Spline | degree3;uniform10 cho risk/velocity;quantile7 nhóm khác;linear extrapolation;include_bias=False | Tăng degree/knots tăng độ linh hoạt và điều kiện số; kiểu knots/extrapolation là lựa chọn loại. |
| Frequency bins cây | 20 khoảng từ quantile edges | Thêm bin giữ chi tiết nhưng nhóm nhỏ hơn; giảm làm thô hơn. |
| OHE V3 | drop first,dense,float32,ignore unknown | Lựa chọn representation/bộ nhớ; không có thứ tự tăng/giảm. |

**[Từ repo]** Nguồn: V1 cell9/13; V3 cell7,10,12. Keybank/factorization dùng train+test không nhãn; các thống kê phụ thuộc nhãn phải theo fit_rows. [Suy luận] Chọn α nhằm kiểm soát phương sai là lý do thống kê hợp lý; không khẳng định repo chứng minh một α tối ưu chung.''',
    r'''**[Kiến thức nền]** Encoder Bayesian trong repo tính trực tiếp tỷ lệ có smoothing, không chạy một optimizer BCE riêng cho từng key. Downstream GLM/cây dùng các cột đó để tối ưu loss của mình. Spline cũng không học nhãn khi đặt knots theo x; β của các basis mới là phần fit theo y. AUC cuối phải đánh giá predictor ngoài mẫu, không chấm TE in-sample rồi coi đó là chất lượng mô hình.''',
    r'''**[Kiến thức nền]** Nhiễu nhóm hiếm, category chưa thấy và chuyển phân phối số làm TE kém ổn định. Cùng inner permutation ở nhiều key tương quan có thể khiến noise encoding đồng biến. Nhãn validation đi vào prior, group table hoặc phép chọn key đều có thể gây leakage, dù model.fit không thấy validation rows.

**[Từ repo]** V3 RESEARCH_STATE ghi negative pilot shared inner_ids và lỗi margin tạo chưa đúng nested scope; code cuối tách permutation và tạo clean margins. Đây là báo cáo lịch sử; lượt này chỉ kiểm self-exclusion trên toy và source, không chứng minh mọi nhánh lịch sử zero leakage.''',
    r'''| Phiên bản | Encoder/spline |
| --- | --- |
| [Từ repo] V1 | Sklearn TE cho GLM; TE NumPy cho cây; spline merchant risk fit train+test trước folds. |
| [Từ repo] V3 | TE NumPy trên nhiều key; permutation độc lập; GLM spline/scaler fit trong scope; A4 thêm TE tương tác. |
| [Từ repo] V5.1 | Cùng các recipe chính; train encoding cross-fit, test encoding dùng full train; margin train còn một tầng inner CV nữa. |

**[Từ repo]** Nguồn: V1 cells7/9/13/15; V3 cell10/12; V51 cells8/9/11. Thay đổi scope spline không đồng nghĩa đã định lượng riêng phần gain do scope ấy.''',
    r'''- **[Kiến thức nền]** “Không dùng validation trong model.fit là đủ.” Encoder/prior/selector cũng có thể đọc nhãn validation.
- **[Kiến thức nền]** “Cross-fit TE là chỉ bỏ chính dòng đó.” Code loại cả inner fold; phải dùng đúng tập ngoài fold.
- **[Kiến thức nền]** “Smoothing làm hết leakage.” Nó chỉ giảm độ nhạy, không xóa việc nhìn nhãn trái phép.
- **[Từ repo]** “Spline V1 được fit trong fold.” Code fit trên train+test trước CV.
- **[Kiến thức nền]** “Key code integer là ordinal risk.” Factorization chỉ định danh nhóm; TE mới ước lượng rủi ro.''',
    r'''**[Kiến thức nền]** Hỏi: Vì sao unseen group trả prior? Đáp: đặt s=n=0 vào công thức, còn απ/α=π.

**[Kiến thức nền]** Hỏi: Vì sao phải fit spline/scaler bên trong inner GLM khi dựng offset train? Đáp: inner held cần nhận cả representation và model được xây từ inner train; chỉ chia logistic cuối chưa đủ tái tạo quy trình ngoài mẫu.

**[Từ repo]** Hỏi: Category vocabulary từ train+test có phải cùng lỗi dùng test labels? Đáp: code dùng x không nhãn để factorize; đó là transductive preprocessing. Phải ghi đúng protocol, nhưng không gọi nó trực tiếp là đọc nhãn fraud test. Nguồn: V3 cell5/7.'''
    ]
    extra=[r'''**[Từ repo]** Encoder nhận cột key toàn raw dataframe, chỉ số fit_rows, vector nhãn được phép và inner_ids cho fit_rows; trả cột số. Với outer validation/test, bảng nhóm không đọc nhãn apply. Không có 10 cột OOF mô hình làm input encoder này. Mẫu tám dòng ở mục6 cho thấy rõ y chỉ dùng phía bên kia inner split.

**[Kiến thức nền]** Việc không dùng chính y_i mới chứng minh self-exclusion của encoder ở scope đó; không chứng minh toàn bộ model selection/stacking đã độc lập ngoài mẫu.''',
    r'''**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Một lần chạy: chia tám dòng theo fold0/1 → tính prior .5 ở phần ngoài fold → tính TE từng dòng bằng bảng khác fold → fit downstream trên tám cột train đã cross-fit → lập bảng từ tám dòng cho một apply group E → n=s=0 → p=.5 → logit0. Sau đó scaler của train và hệ số downstream đã fit mới biến logit này thành prediction cuối; không tự gọi TE .5 là xác suất cuối của ensemble.''']
    lesson('06_target_encoding_splines.md','06. Target encoding, spline và phạm vi học nhãn',sections,extra)

def chapter_blends():
    m=NUM['meta']; rows=m['rank_rows']
    sections=[
    '**[Kiến thức nền]** Blend phối nhiều ý kiến dự đoán trên một thang đã xác định; đổi thang hoặc đổi thứ tự lấy trung bình có thể đổi thứ hạng cuối.',
    r'''**[Kiến thức nền]** Model khác nhau có thể cùng xếp rủi ro tốt nhưng có độ tự tin rất khác. Lấy trung bình probability dùng cả thứ hạng và độ tự tin; lấy trung bình rank bỏ phần lớn thông tin khoảng cách score. Averaging qua seed cố giảm biến thiên của một recipe, còn ensemble nhiều họ tìm thêm thông tin bổ sung. Không có phép trung bình nào bảo đảm tốt hơn mọi thành viên.

**[Từ repo]** V1 dùng rank blend45/35/20; V3 chuyển sang standardized-logit simplex. B2/B3 vẫn average probability trước khi meta đổi logit; các thành viên còn lại average margin. Nguồn: V1 cell21/25; V3 cell8/10/12/14/16/18; V51 cell6 `matrix`.''',
    r'''**[Kiến thức nền]** Ba giám khảo dùng ba thang điểm khác nhau. Rank blend chỉ hỏi mỗi giám khảo xếp thí sinh thứ mấy; probability blend còn tin vào khoảng cách 0.1 so với0.9. Chuẩn hóa giống căn đơn vị đo trước khi cộng. Giới hạn: căn thang không tạo độc lập giữa ba ý kiến, và vị trí trong một lô có thể đổi khi thêm thí sinh.''',
    r'''**[Kiến thức nền]** Bắt đầu với mean của hai số. Khi đó là probability, mean vẫn trong0–1 nhưng không tự được calibration. Khi là margin, cần sigmoid sau cùng nếu muốn probability. Khi score lệch thang, đổi từng cột thành rank percentile hoặc standardized logit. Sau đó mới chọn weights cố định hay học weights.

**[Kiến thức nền]** Một phép biến đổi tăng đơn điệu giữ AUC của một cột, nhưng có thể thay kết quả khi cột ấy tham gia weighted sum. Ngoài ra `mean(sigmoid(z))` thường khác `sigmoid(mean(z))`, vì sigmoid không tuyến tính. Rank percentile còn phụ thuộc tập các dòng được xếp cùng nhau.

**[Từ repo]** V1 rank test sau khi đã average model qua folds/seeds, không average rank riêng từng seed ngay khi train. Nguồn: V1 cell17 dòng77–86; cell25 dòng5–10.''',
    r'''**[Kiến thức nền]** Với K thành viên, weight w_j tổng bằng1:

```text
Probability blend: p = Σ_j w_j p_j
Logit blend: p = sigmoid(Σ_j w_j logit(p_j))
Rank blend: s = Σ_j w_j rank(p_j)/n
```

**[Kiến thức nền]** Công thức này nghĩa là cộng trên ba loại đơn vị khác nhau. Rank s nằm trong0–1 nhưng mang nghĩa vị trí tương đối, không tự là xác suất của nhãn. Rankdata dùng thứ hạng trung bình nếu có hòa.

```text
Đọc prediction → xác minh ID/tập ID/thang → reindex theo sample
Average đúng đơn vị qua seed/fold → đổi thang theo rule
Phối weights → kiểm finite/schema/ID → xuất score hoặc probability đã ghi rõ
```

**[Từ repo]** Blend B của workspace là logit80/20 giữa A và V5.1; không phải rank blend V1 hoặc simplex V3. Nguồn: AGENTS.md; baseline00 cell4.''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Ba cột probability tám dòng; tạm gọi p1=GLM,p2=XGB,p3=LGB để tính V1 rule. Không phải prediction thật của ba model này.\n\n'+table(rows,[('i','Dòng'),('p1','p1'),('p2','p2'),('p3','p3'),('rank1','r1/n'),('rank2','r2/n'),('rank3','r3/n'),('v1_rank','.45r1+.35r2+.20r3'),('mean_p','Mean p'),('sigmoid_mean_z','Sigmoid mean logit')])+r'''

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dòng0 có rank1=.125,rank2=.25,rank3=.375 nên score=.21875. Mean probability=.166667 nhưng sigmoid mean logit=.157518. Các số được tính bằng `course_math.meta`, không được dùng để chọn một công thức thắng cuộc thi.''',
    code('V1',25,5,12)+r'''

**[Từ repo]** Dòng5–7 đổi ba vector test đã average thành rank;9 kiểm selector đã chọn tri-model;10 cộng đúng ba weights;12 là fallback. Trước đó cell21 dòng15 đặt weights45/35/20. Nguồn V3 đổi thang ở cell8 dòng10–17: to_logit nhận array probability thì clip1e-6 rồi logit, array margin giữ nguyên.''',
    r'''| Quy tắc | [Từ repo] Giá trị | Tăng / giảm và lý do |
| --- | --- | --- |
| V1 weights | GLM .45,XGB .35,LGB .20 | Tăng một weight phải giảm phần khác nếu giữ tổng1; không bảo đảm tăng AUC. Lý do từng tỷ lệ tối ưu: ⚠️ KHÔNG TÌM THẤY bằng chứng tối ưu toàn cục. |
| V1 fallback | .5 GLM+.5 LGB | Đổi tỷ lệ đổi cách xử lý bất đồng; bộ chọn gate quyết định dùng công thức nào. |
| Seed counts | XGB V1=3; V3/V5.1 đa số5, B5/D1=3 | Thêm seed tăng compute, giảm một phần noise; không thêm dữ liệu độc lập. |
| Fold count | V1/V3=5,seed42 | Đổi folds thay training size và prediction distribution; không sửa tùy tiện khi so artifact. |
| Rank tie method | rankdata mặc định trong source | Ties nhận rank trung bình; đây là lựa chọn loại, không tăng/giảm. |
| Probability clip meta | 1e-6 | Tăng clip chặn margin tail mạnh hơn, giảm cho tail cực đoan hơn. |
| B benchmark | .80 A+.20 V5.1 trên logit | Mốc đối chứng đã pin, không phải weight học ở đây. |

**[Từ repo]** Nguồn: V1 cells3/21/25; V3 cells3/8/12; V51 cell4/6/13; AGENTS.md.''',
    r'''**[Kiến thức nền]** Mean/rank blend cố định không tự fit một loss. Nó có thể được chọn bằng AUC, nhưng lựa chọn ấy là một tầng có nhãn cần validation. Đổi logit thành probability đơn điệu giữ thứ tự một score; lấy trung bình nhiều score sau phép đổi không giữ bất biến nói chung.''',
    r'''**[Kiến thức nền]** Blend có thể làm tệ hơn nếu kéo một tín hiệu mạnh về thành viên yếu hoặc đọc nhầm thang. Trộn theo vị trí khi CSV bị xáo ID là lỗi dữ liệu, thường không được phát hiện chỉ bằng việc mọi số đều trong0–1. Các model tương quan cao cũng có thể chỉ lặp một nguồn sai.

**[Từ repo]** Fixture V5.1 smoke đã xáo thứ tự, baseline00 align theo ID rồi mới blend; smoke đã xác nhận output đúng công thức. Đây là kiểm kỹ thuật, không xác nhận tăng AUC vì test không có nhãn. Nguồn: 99_verification_log.md.''',
    r'''| Phiên bản | Trộn |
| --- | --- |
| [Từ repo] V1 | Rank của ba predictor average; weights cố định, gate bootstrap. |
| [Từ repo] V3 | Seed/fold averaging ở base, sau đó standardized-logit simplex và Platt. |
| [Từ repo] V5.1 | Seed averaging của full fits; áp meta/calibration từ OOF V3 lên các test vectors mới. |

**[Từ repo]** Nguồn: V1 cell25; V3 cell18/20; V51 cell13.''',
    r'''- **[Kiến thức nền]** “Score0.8 của rank blend là fraud80%.” Nó là tổ hợp vị trí tương đối.
- **[Kiến thức nền]** “Average probability và logit như nhau.” Sigmoid không tuyến tính.
- **[Kiến thức nền]** “AUC bất biến đơn điệu nên mọi cách blend tương đương.” Bất biến áp dụng từng vector cố định.
- **[Từ repo]** “B2/B3 lưu margin như mọi thành viên.” Hai cột đó lưu probability, meta đổi logit sau.
- **[Kiến thức nền]** “5seeds×5folds là25lần validation độc lập.” Các tập train chồng lấp lớn.''',
    r'''**[Kiến thức nền]** Hỏi: Rank blend bỏ thông tin gì? Đáp: độ lớn khoảng cách score bên trong từng predictor, giữ chủ yếu thứ tự.

**[Từ repo]** Hỏi: Vì sao phải biết B2/B3 là probability? Đáp: nếu standardize trực tiếp probability cùng các margin, meta nhận geometry khác recipe; nếu logit các margin âm lại vô nghĩa. Nguồn: V51 cell6 matrix.

**[Kiến thức nền]** Hỏi: Nếu CSV cùng số dòng nhưng ID đảo thì sao? Đáp: phép cộng theo hàng trộn giao dịch khác nhau; phải kiểm tập ID, uniqueness và reindex theo sample.'''
    ]
    extra=[r'''**[Từ repo]** V1 rank blend nhận ma trận test `299984×3`: các cột test_glm probability,test_xgb margin,test_lgb probability được đổi rank riêng. Không dùng y test. B benchmark nhận hai cột probability A/V5.1 đã align ID. Những công thức cố định không fit nhãn; selector chọn chúng bằng OOF lại là bước có nhãn. Các cột OOF nền được tạo ngoài dòng train, nhưng lựa chọn rule vẫn có rủi ro reuse OOF.''',
    r'''**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Đọc bảng tám dòng ở mục6 → tính rank từng cột một lần trên tám dòng → dùng .45/.35/.20 → thu cột v1_rank → nếu gate không qua, dùng .5rank1+.5rank3. Với average margin, đổi mỗi p thành logit trước, cộng, rồi sigmoid sau; bảng đã cho output đầy đủ cả tám dòng. [Bài selector](12_selectors_and_rounds.md) chạy trọn gate toy và xuất selected score.''']
    lesson('07_rank_seed_fold_blends.md','07. Rank blend, probability blend và averaging',sections,extra)

def chapter_simplex():
    m=NUM['meta']; fit=m['simplex']; weights=json.loads((OUT/'evidence/source_views/v3_manifest.json').read_text(encoding='utf8'))['mean_weights']
    rows=[dict(i=r['i'],role=r['role'],z=r['z'],s=r['standardized'],score=r['score']) for r in m['rows']]
    sections=[
    '**[Kiến thức nền]** Simplex meta học cách chia tổng trọng số bằng một giữa các cột score đã căn thang, rồi dùng tổ hợp ấy làm score ensemble.',
    r'''**[Kiến thức nền]** Weight đều giả định mọi predictor bổ sung như nhau; weight tùy ý không ràng buộc dễ khuếch đại những cột tương quan hoặc triệt lẫn nhau. Simplex giữ weights không âm và tổng bằng một; standardization giúp weight không chỉ phản ánh đơn vị margin lớn hay nhỏ. Ràng buộc này giảm một số tự do nhưng không tạo validation độc lập.

**[Từ repo]** V3/V5.1 học 10 weights từ OOF V3, không từ label test hoặc prediction train full-refit. Nguồn: V3 cell18 dòng20–79; V51 cell6 blend; cell13 dòng23.''',
    r'''**[Kiến thức nền]** Mười cố vấn cùng báo một loại chỉ số sau khi đã căn đơn vị. Người điều phối phân một ngân sách tin tưởng tổng100%; không được vay thêm hoặc tin âm một cố vấn. Giới hạn: optimizer không hiểu chuyên môn của cố vấn; hai cố vấn dùng chung GLM không tự thành độc lập vì đều có weight.''',
    r'''**[Kiến thức nền]** Bước1: ghép một cột OOF cho mỗi thành viên. Bước2: mean/std mỗi cột khác nhau nên fit chúng trên meta-train rồi transform cả meta-validation/test. Bước3: tìm w có tổng1,không âm. Bước4: BCE cần một thang logistic phù hợp nên source fit thêm scale a và intercept b để chọn w. Bước5: hàm trả riêng w; blend tính score chuẩn hóa có trọng số, rồi một Platt khác được fit ở cuối.

**[Từ repo]** Vì a,b trong optimizer không được trả, không mô tả output blend như thể đã áp đúng `a*(Zs@w)+b` riêng từng fold. Nguồn: V3 cell18 dòng28–43,68–72. Source gọi “convex simplex”, nhưng tham số hóa chung a×w không tự có chứng minh strictly convex từ tên đó.

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: weight, chuẩn hóa từng fold và calibration là ba phần khác nhau.''',
    r'''**[Kiến thức nền]** Z_ij là logit/margin thành viên j cho dòng i; μ_j,σ_j fit trên meta-train; y_i là nhãn. K=10 trong repo:

```text
S_ij=(Z_ij-μ_j)/max(σ_j,1e-6)
u_i=Σ_j w_j S_ij; q_i=a u_i+b
L=mean[log(1+exp(q_i))-y_i q_i]+1e-4 Σ_j w_j²
w_j≥0; Σ_j w_j=1; .1≤a≤10; -10≤b≤0
```

**[Kiến thức nền]** Công thức này nghĩa là căn thang các ý kiến, phối bằng một phân bổ ngân sách, chọn phân bổ theo log loss có penalty rồi giữ score u. SLSQP của SciPy là solver có ràng buộc dùng trong repo.

```text
Mỗi meta fold: fit μ,σ,w trên OOF của meta-train
              out_oof[validation]=S_validation@w
              out_test += S_test@w / số folds
Fit Platt chung từ score OOF; apply lên mean test score
```

**[Kiến thức nền]** Các μ,σ,w từng fold mới là predictor cụ thể; mean weights của một report không đủ tái tạo predictor nếu thiếu các μ,σ và từng bộ w.''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Sáu dòng fit và hai dòng apply; ba cột score đặt tay từ bài07, không phải OOF thật của repo. Mean train = '+fmt(m['mu'])+'; std train = '+fmt(m['sd'])+'.\n\n'+table(rows,[('i','Dòng'),('role','Vai trò'),('z','Logit ba cột'),('s','Ba cột đã chuẩn hóa'),('score','Score cuối u')])+'\n\n'+table([dict(step=h['iteration'],L0=h['before'],L1=h['after'],w=h['w_after'],a=h['a_after'],b=h['b_after']) for h in fit['history']],[('step','Bước'),('L0','Objective trước'),('L1','Sau'),('w','w sau'),('a','a'),('b','b')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Solver lab là projected gradient có backtracking, không phải SLSQP và không tuyên bố nghiệm tối ưu toàn cục. Bắt đầu w đều,a1.5,b0; sau120 bước w={fmt(fit['w'])}; objective={fmt(fit['objective'])}. Lab kiểm weights không âm/tổng1 và loss không tăng qua các bước được lưu. Không áp a={fmt(fit['a'])} vào u khi mô phỏng blend repo; dùng Platt riêng ở bài09.",
    code('V3',18,28,43)+'\n\n'+code('V3',18,68,72)+r'''

| Dòng | Ánh xạ |
| --- | --- |
| [Từ repo] 29–33 | Tách w,a,b; tính u rồi logit phục vụ BCE+L2. |
| [Từ repo] 34–36 | Gradient theo w,a,b; độ nhạy w có hệ số a. |
| [Từ repo] 38–41 | Khởi tạo, bounds, điều kiện tổng1 và gọi optimizer. |
| [Từ repo] 42–43 | Cắt sai số âm số học và normalize; chỉ trả w. |
| [Từ repo] 69–72 | Fit bằng meta-train, căn thang và chấm va/test; test average năm fold scores. |''',
    r'''| Tham số | [Từ repo] Giá trị | Tăng / giảm; lý do |
| --- | --- | --- |
| L2 weights | 1e-4 | Tăng kéo weights bớt tập trung; giảm cho tự do tập trung. [Suy luận] Hãm phần tự do nhỏ trong các cột tương quan. |
| w bounds/sum | [0,1],Σw=1 | Đổi ràng buộc đổi họ meta; không có hướng “tăng tham số” thông thường. |
| a bounds / initial | [.1,10],1.5 | Mở bound cho scale rộng hơn; thu lại hạn chế logit fitting. |
| b bounds / initial | [−10,0],logit(prior clipped1e-4) | Mở bound cho intercept rộng hơn; prior dùng nhãn meta-train. |
| std floor | 1e-6 | Tăng giảm khuếch đại cột ít biến thiên; giảm nhạy cột gần hằng. |
| optimizer/maxiter/ftol | SLSQP/200/1e-8 | Thêm iterations/tol nhỏ hơn đòi tính kỹ hơn; không tự giảm overfit. |
| Meta folds / seed | 5/42; diagnostic split7 | Thay split thay train/validation distribution; seed7 chưa dựng lại base toàn pipeline. |

**[Từ repo]** Nguồn: V3 cell18 dòng20–43,107–112; V51 cell6 dòng33–58. V5.1 thêm kiểm convergence/finite sau optimizer. Weights lịch sử dưới đây là **mean qua meta folds V3**, không là feature importance hoặc một vector xác nhận riêng của V5.1:

'''+table([dict(member=k,weight=v) for k,v in weights.items()],[('member','Thành viên'),('weight','Mean weight V3')])+r'''

**[Từ repo]** Nguồn trọng số: v3_manifest.json `mean_weights`, khớp final_ensemble_summary; không thay các bộ w,μ,σ từng fold bằng một mean vector để giả tái lập CSV.''',
    r'''**[Kiến thức nền]** Simplex tối ưu BCE có scale/intercept để tìm w, không trực tiếp AUC. Một bộ w có BCE tốt có thể khác bộ w có AUC tốt; script còn chọn phương pháp bằng AUC OOF. Vì vậy có cả loss-level fitting và metric-level selection; phải tính bất định do cả quá trình nếu muốn đánh giá kiến trúc độc lập.''',
    r'''**[Kiến thức nền]** Cột tương quan làm weight không ổn định dù prediction tổ hợp gần nhau. Std rất nhỏ có thể phóng đại noise. Fit meta trên OOF rồi dùng nhiều lần để chọn thành viên/rule tạo selection optimism, tức điểm sau chọn dễ lạc quan hơn chất lượng ngoài mẫu.

**[Từ repo]** Primary meta dùng lại bank OOF đã tạo; base predictions cho các dòng meta-train ở fold khác có thể được tạo bởi base fit đã thấy nhãn của meta-validation fold. Vì vậy không coi meta split là outer-nested độc lập của toàn pipeline. Nguồn: V3 cell18 dòng46–112; exp_e_ensemble.py dòng120–192. Muốn kiểm toàn kiến trúc cần outer split ngoài cùng và dựng lại base/TE/meta trong outer train.''',
    r'''| Mốc | Meta |
| --- | --- |
| [Từ repo] V1 | Không học simplex; rank weights cố định. |
| [Từ repo] V3 research | So nhiều cách meta; chọn simplex_stdlogit sau pruning. |
| [Từ repo] V3 notebook | Có10 members cố định; so equal_rank,equal_stdlogit,simplex_stdlogit. |
| [Từ repo] V5.1 | Luôn gọi simplex trên OOF V3; test input thay bằng full-refit vectors. |

**[Từ repo]** Nguồn: V1 cell21; exp_e_ensemble.py; V3 cell18; V51 cell6/13.''',
    r'''- **[Kiến thức nền]** “Weight17% là góp17%AUC.” Weight trên cột chuẩn hóa không có diễn giải đó.
- **[Từ repo]** “a,b optimizer được dùng trong blend.” Hàm trả w; Platt cuối là fit khác.
- **[Kiến thức nền]** “Tổng weights1 nghĩa toàn optimizer strictly convex.” Không suy ra từ ràng buộc simplex.
- **[Kiến thức nền]** “Mỗi cột OOF ngoài mẫu nên mọi split meta độc lập.” Nhãn validation có thể đã tham gia tạo các cột meta-train khác.
- **[Từ repo]** “Mean weights đủ tái tạo final test.” Thiếu các bộ chuẩn hóa và weights từng fold.''',
    r'''**[Kiến thức nền]** Hỏi: Tại sao không fit w trên train predictions của full models? Đáp: đó là prediction đã học nhãn từng dòng; meta dễ học mức tự tin in-sample không có ở test.

**[Từ repo]** Hỏi: Vì sao chuẩn hóa chỉ dùng meta-train? Đáp: source fit μ,σ trên Z[tr] và apply lên va/test, giúp giữ đúng scope của bước meta. Điều đó không thay thế outer validation của base pipeline. Nguồn: V3 cell18 dòng69–72.

**[Kiến thức nền]** Hỏi: Chuyển meta CV sang full refit có gì chưa được kiểm? Đáp: distribution của base margin có thể đổi khi fit nhiều dữ liệu hơn; cùng normalization/weight không bảo đảm tiếp tục phù hợp.'''
    ]
    extra=[r'''**[Từ repo]** Ma trận thật: hàng=699.960 train theo thứ tự CSV, cột=10 OOF margins (B2/B3 đổi từ probability); matrix test=299.984×10. Nhãn chỉ có bên train. V3 OOF dòng ở fold f do base fit không chứa dòng đó tạo ra; tuy nhiên “không chứa dòng” và “không phụ thuộc nhãn toàn meta-validation fold qua các hàng train khác” là hai điều khác nhau. Đọc [pipeline §OOF](10_pipeline_end_to_end.md#oof).

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Bảng tám dòng mục6 có6 fit và2 apply; labels apply không dùng fit μ,σ,w. Các base columns ở toy được đặt tay; không giả gọi chúng là OOF của model đã train.''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Một lần chạy đầy đủ: P8×3 → clip/logit → fit μ,σ trên6 dòng → projected-gradient w,a,b trên6 dòng → giữ riêng w → S8×3@w thành u8 → fit Platt một cột trên6 dòng → sigmoid(a_cal×u+b_cal) cho8 dòng. Mọi u và probability được lưu tại [lesson_numbers.json](evidence/full_course/lesson_numbers.json), trường meta.rows; bài09 in bảng cuối. Không dùng hai nhãn apply để học các tham số.']
    lesson('08_simplex_meta.md','08. Simplex meta: học trọng số trên OOF chuẩn hóa',sections,extra)

def chapter_platt():
    m=NUM['meta']; c=m['platt']; rows=m['rows']; real=REAL['recorded_V3_platt']
    sections=[
    '**[Kiến thức nền]** Platt calibration học một phép đổi affine trên score rồi sigmoid để score có thang xác suất phù hợp hơn, còn slope dương giữ nguyên thứ hạng toán học.',
    r'''**[Kiến thức nền]** Một ensemble có thể xếp hạng tốt nhưng quá tự tin hoặc quá dè dặt. Score chuẩn hóa còn có đơn vị tùy ý; 0.8 của nó không nghĩa fraud80%. Calibration dùng nhãn của một tập được phép để học quan hệ giữa score và tỷ lệ fraud. Nó không tìm thêm interaction từ raw features và không chữa một thứ tự đã sai nếu chỉ dùng mapping đơn điệu.''',
    r'''**[Kiến thức nền]** Một nhiệt kế có thể đọc đúng thứ tự nóng/lạnh nhưng lệch mốc và độ nhạy. Ta chỉnh offset và scale. Giới hạn: Platt dùng dạng sigmoid của một đường thẳng; nếu quan hệ score→risk có hình phức tạp hoặc đổi trên test, chỉnh hai tham số có thể không đủ.''',
    r'''**[Kiến thức nền]** Bắt đầu từ một score u. Thêm hệ số a để co/giãn thang, intercept b để đổi mức nền, sau đó sigmoid. Học a,b bằng logistic loss. Kiểm dấu a: nếu a>0, u lớn hơn luôn cho probability lớn hơn trong toán học. Nếu a<0 thứ tự đảo. Trong số học máy, clipping/làm tròn/sigmoid bão hòa vẫn có thể tạo ties, nên phải kiểm output thực tế.

**[Từ repo]** Calibration source fit logistic không đặt constraint a>0 trong optimizer; sau fit mới assert slope dương. Đây khác bounds của a trong optimizer simplex. Nguồn: V3 cell20 dòng5–10; V51 cell6 dòng194–197.''',
    r'''**[Kiến thức nền]** Với score u_i và nhãn y_i:

```text
q_i=a_cal u_i+b_cal; p_i=sigmoid(q_i)
L_cal=mean[log(1+exp(q_i))-y_i q_i]+penalty(a_cal)
gradient_a=mean[(p_i-y_i)u_i]+gradient_penalty
gradient_b=mean[p_i-y_i]
```

**[Kiến thức nền]** Công thức này nghĩa là fit logistic với đúng một cột input là score ensemble. a_cal,b_cal khác a,b tạm trong việc chọn simplex weights. Nếu slope dương và không sinh ties mới, AUC của u và q giống nhau.

```text
Nhận score OOF có nguồn gốc rõ → fit logistic một cột với y
Kiểm slope dương → predict_proba cho score test cùng quy tắc
Đánh giá calibration trên heldout khác nếu muốn kết luận chất lượng xác suất
```''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Lấy u từ bài08, fit6 dòng bằng gradient descent200 bước, λtoy=.02 và bước học .2. λ này không được coi tương đương C=10 của sklearn.\n\n'+table(c['history'],[('iteration','Bước trước update'),('a','a'),('b','b'),('gradient_a','Gradient a'),('gradient_b','Gradient b'),('loss','BCE chưa penalty')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Sau update cuối a={fmt(c['a'])},b={fmt(c['b'])}; output tám dòng:\n\n"+table(rows,[('i','Dòng'),('role','Vai trò'),('y','y'),('score','u'),('calibrated_p','p sau Platt')])+r'''

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Lab kiểm rank(u)=rank(p) trên tám dòng. Nhãn hai dòng apply không dùng fit; loss training ở trên vẫn không phải đánh giá heldout calibration.''',
    code('V3',20,5,20)+r'''

| Dòng | Khái niệm |
| --- | --- |
| [Từ repo] 6–7 | Logistic một input: reshape score thành n×1 và fit bằng toàn nhãn OOF. |
| [Từ repo] 8–10 | Lấy slope/intercept và kiểm slope dương. |
| [Từ repo] 12–15 | Chuyển cả OOF/test qua cùng mapping. |
| [Từ repo] 17 | Kiểm AUC trên calibrated logit không đổi so raw score. |
| [Từ repo] 18–20 | Tính metric xác suất trên chính các OOF dùng fit Platt, nên chưa là kiểm heldout của calibration. |''',
    f'''| Tham số/đại lượng | [Từ repo] Giá trị | Tăng / giảm và diễn giải |
| --- | --- | --- |
| C | 10 | Tăng thường giảm phạt slope; giảm hãm slope mạnh hơn. [Suy luận] Cho mapping một cột khá linh hoạt. |
| max_iter | 1000 | Thêm bước để hội tụ; không có thêm feature. |
| slope V3 đã ghi | {real['a']} | Là hệ số học được, không phải hyperparameter đặt tay. Lớn hơn làm mapping dốc hơn quanh vùng giữa. |
| intercept V3 đã ghi | {real['b']} | Là hệ số học được; tăng nâng probability ở score cố định, giảm hạ. |
| input dimension | 1 | Đúng một score; thêm các raw feature sẽ đổi bài toán calibration thành một mô hình khác. |

**[Từ repo]** Nguồn: V3 cell20; final_ensemble_summary `platt_coef/platt_intercept`. ⚠️ KHÔNG TÌM THẤY file lưu hệ số Platt riêng của run V5.1; không gán hai số V3 như một kết quả đã xác minh riêng cho V5.1.''',
    r'''**[Kiến thức nền]** Calibration nhắm log loss/xác suất, trong khi ROC-AUC chỉ cần ranking. Với mapping tăng đơn điệu, không có lý do toán học để AUC tự tăng. Log loss hoặc Brier tốt hơn trên tập fit mapping cũng có thể phản ánh fitting; muốn kết luận chất lượng phải chấm trên tập chưa fit mapping đó.

**[Từ repo]** V3 assert AUC calibrated logit không đổi; V51 dùng calibrated(base_oof,refit_test_score). Nguồn: V3 cell20 dòng17; V51 cell13 dòng34.''',
    r'''**[Kiến thức nền]** Sai score scale, prior test khác train hoặc quan hệ không dạng sigmoid có thể làm calibration kém. Refit base trên nhiều dữ liệu hơn có thể làm độ tự tin thay đổi; Platt học trên score CV không chắc phù hợp score full-refit. Đây là rủi ro cần đo, không phải kết luận refit đã hỏng.

**[Từ repo]** Không có OOF riêng của full-refit policy trong V5.1.zip; do đó chưa có heldout xác nhận phép chuyển này. Không suy từ probability V3/V5.1 trên test sang tăng/giảm AUC test.''',
    r'''| Mốc | Calibration |
| --- | --- |
| [Từ repo] V1 | CSV rank blend; không có Platt cuối của predictor này. |
| [Từ repo] V3 | Platt fit trên toàn V3_RAW_OOF và y, xuất probability test. |
| [Từ repo] V5.1 | Học mapping từ OOF V3, apply score test full refit. |

**[Từ repo]** Nguồn: V1 cell25; V3 cell20; V51 cell6/13.''',
    r'''- **[Kiến thức nền]** “Calibration tự tăng AUC.” Mapping đơn điệu giữ thứ tự.
- **[Từ repo]** “Slope được constrain dương trong cal.fit.” Source fit rồi assert.
- **[Kiến thức nền]** “Log loss trên dữ liệu fit cal là heldout.” Chỉ score base OOF chưa làm mapping độc lập.
- **[Từ repo]** “Platt nhận10 cột.” Nó nhận một score sau simplex.
- **[Kiến thức nền]** “a,b ở simplex chính là a_cal,b_cal.” Hai fit và hai vai trò khác nhau.''',
    r'''**[Kiến thức nền]** Hỏi: Calibration hữu ích gì nếu AUC không đổi? Đáp: giúp diễn giải thang rủi ro, threshold theo chi phí, hoặc cách phối xác suất với predictor khác; chất lượng đó phải được kiểm.

**[Từ repo]** Hỏi: Có dùng test labels để fit không? Đáp: không; mapping fit bằng score OOF train và y train. Nguồn: V3 cell20 dòng7; V51 calibrated.

**[Kiến thức nền]** Hỏi: Muốn đánh giá calibration riêng phải làm gì? Đáp: tách một scope validation không dùng fit mapping, hoặc cross-fit calibration trong một protocol phù hợp cả pipeline.'''
    ]
    extra=[r'''**[Từ repo]** Input thực: `699960×1` score OOF ensemble và nhãn; apply `299984×1` test score. Nó không nhận trực tiếp các cột target-encoding. Score nền không fit chính dòng không có nghĩa mapping fit toàn OOF rồi chấm lại là heldout của mapping.''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Chuỗi đầy đủ: bảng P8×3 bài07 → chuẩn hóa/weights bài08 → u8 → dùng sáu u đầu cùng y để cập nhật a_cal,b_cal → output bảng p8 mục6. Dòng0: u='+fmt(rows[0]['score'])+' → q='+fmt(c['a']*rows[0]['score']+c['b'])+' → p='+fmt(rows[0]['calibrated_p'])+'. Hai dòng apply được chuyển bằng cùng mapping, không fit lại.']
    lesson('09_platt_calibration.md','09. Platt calibration: đổi score thành xác suất',sections,extra)

def chapter_logistic_stack():
    m=NUM['meta']; l=m['logistic']
    sections=[
    '**[Kiến thức nền]** Logistic stacking học một phép cộng có intercept từ nhiều score nền, cho phép hệ số không bị giới hạn không âm hay tổng bằng một.',
    r'''**[Kiến thức nền]** Simplex hạn chế cách phối. Một meta logistic thông thường có thể dùng hệ số âm để điều chỉnh phần lặp giữa các cột, hoặc đổi tổng scale bằng chính hệ số của nó. Sự tự do ấy có thể hữu ích hoặc tăng phương sai khi score tương quan. Đây là một lựa chọn cần validation, không một tầng bắt buộc thêm sau simplex.

**[Từ repo]** Script V3 thử lr_stdlogit và không chọn nó làm final; Platt final là logistic một cột khác. Nguồn: exp_e_ensemble.py dòng175–184,267–278,313–331.''',
    r'''**[Kiến thức nền]** Người điều phối được phép tăng/giảm điểm của từng ý kiến và cộng một mức nền chung, thay vì chia một ngân sách dương cố định. Giới hạn: một hệ số âm không có nghĩa model đó “dự đoán ngược”; trong các cột tương quan, nó có thể bù phần trùng nhau và dễ thay đổi theo sample.''',
    r'''**[Kiến thức nền]** Từ bài01 giữ nguyên logistic loss, nhưng thay x là feature giao dịch bằng các cột logit OOF. Cần chuẩn hóa để penalty không ưu tiên cột vì đơn vị đo. Khác bài08, không dùng constraints Σβ=1,β≥0. Khác bài09, có K cột input thay vì một score. L2 hãm hệ số; các cột quá tương quan vẫn làm diễn giải coefficient khó.

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: GLM nền, logistic meta và Platt có thể dùng cùng class nhưng nhận ba loại input và có ba vai trò khác nhau.''',
    r'''**[Kiến thức nền]** Với S là OOF standardized logits:

```text
q_i=b+Σ_j β_j S_ij
L=mean[softplus(q_i)-y_i q_i]+λ/2 Σ_j β_j²
β_new=β-η[mean((p-y)S)+λβ]
```

**[Kiến thức nền]** Công thức này nghĩa là học logistic trên các ý kiến dự đoán. β có thể âm và tổng không buộc bằng một. λ trong lab là một quy ước tự đặt; source sklearn dùng C nên không tự suy λ của lab là đúng C trong run lịch sử.

```text
Fit scaler trên meta-train → transform tr/va/test
Fit logistic trên S_train,y_train
Lưu decision_function cho va; average test margins qua meta folds
```''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Dùng cùng sáu dòng fit/hai apply của bài08, λtoy=.1,step=.2,160 cập nhật.\n\n'+table(l['history'],[('iteration','Bước trước update'),('beta','β'),('intercept','b'),('gradient','Gradient β'),('loss','BCE')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Hệ số cuối β={fmt(l['beta'])},b={fmt(l['intercept'])}. Ở ví dụ này cả ba dương; điều đó không tạo ràng buộc dấu cho mọi dữ liệu.\n\n"+table(m['rows'],[('i','Dòng'),('role','Vai trò'),('standardized','Ba input S'),('lr_logit','q'),('lr_p','sigmoid(q)')])+r'''

**[Kiến thức nền]** Đây là gradient descent toy; chưa chạy sklearn optimizer hoặc tái tạo AUC meta thật.''',
    script_code('exp_e_ensemble.py',175,184)+r'''

**[Từ repo]** Dòng176–179 fit scaler trên tr và transform va/test;180–181 fit logistic;182–183 dùng decision_function để gán OOF và average test. Dòng184 normalize coefficients để báo cáo mean weight; normalization đó không được dùng thay prediction của classifier ở182–183. Không nhầm “weight được in” với hệ số predictor đã fit.''',
    r'''| Tham số | [Từ repo] Giá trị | Tăng / giảm; lý do |
| --- | --- | --- |
| C_lr full-pool | .01,.05,.20 | C tăng giảm regularization, cho coefficient tự do hơn; giảm hãm mạnh. [Từ repo] Đây là grid đã thử, không phải ba model đều vào final. |
| C_lr post-pruning | .05,.20 | Không còn C=.01 ở vòng so sau pruning. |
| max_iter | 1000 | Tăng cho hội tụ, không tự thêm feature. |
| StandardScaler | fit tr; transform va/test | Không là scalar tăng/giảm; quyết định phạm vi fit và penalty geometry. |
| K input | Số members trong pool/subset | Thêm cột tăng tự do và compute; có thể tăng phương sai. |
| meta folds | 5, dùng fold_vec đã có | Không dựng lại base models cho từng meta split. |

**[Từ repo]** Nguồn: exp_e_ensemble.py dòng120–192,267–278,313–323. Solver/penalty mặc định khác không được set tường minh trong constructor ở180; không hứa pin chúng cho mọi package version.''',
    r'''**[Kiến thức nền]** Logistic meta tối ưu BCE với regularization; selector so AUC của các method. Nếu coefficients được normalize lại mà bỏ intercept hoặc scale, score có thể đổi quan hệ giữa folds dù AUC trong từng fold riêng được giữ bởi scale dương. Source dùng classifier prediction, nên phải tái tạo đúng predictor chứ không chỉ lấy normalized weights.''',
    r'''**[Kiến thức nền]** Multicollinearity, tức các cột gần phụ thuộc tuyến tính, làm coefficient nhạy với sample; β âm lớn và β dương lớn có thể bù nhau. C quá lớn hoặc chọn C nhiều lần trên cùng OOF dễ overfit selection. C quá nhỏ có thể làm score giữa folds chênh thang hoặc bỏ tín hiệu yếu.

**[Từ repo]** FINAL_RESEARCH_REPORT §5.1 ghi lr_stdlogit(C=.05)0.9510207, thấp hơn simplex0.9510771 trong so sánh đã lưu. Không dùng chênh ấy để khẳng định logistic meta luôn kém simplex.''',
    r'''| Mốc | Vai trò |
| --- | --- |
| [Từ repo] V1 | Logistic là base model, không phải meta K-cột. |
| [Từ repo] V3 research | lr_stdlogit là phương pháp ứng viên. |
| [Từ repo] V3 final/V5.1 | Chọn simplex; logistic một cột vẫn dùng cho calibration, không đồng nghĩa giữ lr_stdlogit. |

**[Từ repo]** Nguồn: V1 cell13; exp_e_ensemble.py; V3 cell18/20; V51 blend/calibrated.''',
    r'''- **[Kiến thức nền]** “Cùng LogisticRegression là cùng mô hình.” Input và vai trò quyết định bài toán.
- **[Kiến thức nền]** “β phải không âm.” Đó là ràng buộc simplex, không phải logistic thường.
- **[Từ repo]** “Dòng184 normalized weights là predictor ở182.” Prediction dùng classifier đã fit.
- **[Kiến thức nền]** “Negative β chứng minh model vô ích.” Nó có thể bù cột tương quan.
- **[Từ repo]** “V5.1 học cả logistic K-cột rồi simplex.” Không có đường gọi đó trong refit.''',
    r'''**[Kiến thức nền]** Hỏi: Vì sao cần OOF thay prediction train thường? Đáp: meta phải học quan hệ của những score phản ánh khả năng ngoài mẫu, không độ tự tin khi model vừa thấy nhãn dòng.

**[Kiến thức nền]** Hỏi: Tại sao chuẩn hóa trước L2? Đáp: cùng penalty trên coefficient sẽ có ý nghĩa khác nếu một cột có độ lớn gấp nhiều lần cột khác.

**[Từ repo]** Hỏi: Nếu bỏ lr_stdlogit khỏi V5.1 thì sao? Đáp: nó vốn không là method được chọn trong predictor ấy; việc bỏ một ứng viên nghiên cứu không đồng nghĩa bỏ một base member. Nguồn: V51 blend.'''
    ]
    extra=[r'''**[Từ repo]** Input giống ma trận score meta của bài08: một cột OOF mỗi base candidate, labels train tách riêng; test có cùng cột theo cùng thứ tự. Nguy cơ meta leakage của bank OOF tái sử dụng vẫn áp dụng. Không có raw merchant_category hoặc amount ở tầng này trừ khi chúng đã ảnh hưởng base prediction.''',
    f'''**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** P8×3 → logit → μ,σ fit trên6 dòng → S → gradient descent học β,b trên6 dòng → q8 → sigmoid. Dòng0 có S={fmt(m['rows'][0]['standardized'])}; q={fmt(m['rows'][0]['lr_logit'])}; p={fmt(m['rows'][0]['lr_p'])}. Tám kết quả đầy đủ ở mục6; hai dòng apply dùng cùng scaler/coefficient.''']
    lesson('11_logistic_meta_research.md','11. Logistic stacking: phương án meta đã thử trong V3',sections,extra)

def chapter_selectors():
    s=NUM['selection']; b=s['bootstrap']
    sections=[
    '**[Kiến thức nền]** Bộ chọn dùng một quy tắc trên metric để quyết định giữ model, cách trộn hoặc số vòng; nó là một phần của quá trình học cần đánh giá ngoài mẫu.',
    r'''**[Kiến thức nền]** Có nhiều model không tự trả lời nên dùng model nào. Chọn AUC cao nhất, bỏ thành viên không bổ sung, hay chốt rounds đều dùng thông tin nhãn. Càng thử nhiều cấu hình, kết quả đứng đầu càng có cơ hội hưởng noise của validation. Một bộ chọn không tạo tín hiệu mới từ raw feature nhưng thay predictor được mang ra test.''',
    r'''**[Kiến thức nền]** Một đội chạy thử nhiều đôi giày trên cùng đường rồi chọn thời gian nhanh nhất. Người chọn không trực tiếp làm đôi giày nhanh hơn, nhưng quyết định đôi mang đi thi; đường thử đã trở thành một phần huấn luyện. Giới hạn: bootstrap trên các thời gian đã có không mô phỏng lại toàn bộ việc thiết kế mọi đôi giày.''',
    r'''**[Kiến thức nền]** Bước1: định metric và đối chứng. Bước2: lọc artifact sai shape/thang hoặc lệch phân phối score. Bước3: so các phương pháp hoặc thêm dần thành viên. Greedy hill climbing là thử thêm từng cột vào blend hiện tại rồi chọn bước tăng metric nhiều nhất. Bước4: leave-one-model-out thử bỏ từng cột và fit lại meta của subset. Bước5: kiểm độ nhạy, hoặc dùng một tập outer validation không tham gia chọn để đánh giá cả quy trình.

**[Từ repo]** V1 có gate bootstrap; V3 research có hygiene, argmax method và pruning; V5.1 có pilot chọn rounds median×1.10, không phải một vòng chọn kiến trúc mới. Nguồn: V1 cell21/23; exp_e_ensemble.py; V51 cell12/13.''',
    r'''**[Kiến thức nền]** Hill climbing bắt đầu từ cột tốt nhất, rồi xét:

```text
new_score_j = (N_current*score + column_j)/(N_current+1)
chọn j có AUC lớn nhất; dừng nếu gain < tolerance
w_j = số lần cột j được chọn / tổng lần chọn
```

**[Kiến thức nền]** Công thức này nghĩa là mỗi bước thêm một phiếu cho một thành viên; nó không bảo đảm tìm weight tối ưu toàn cục. Với pruning, phải so AUC sau khi refit meta subset, không chỉ đặt weight cột bị bỏ về0 rồi để nguyên mọi thứ.

```text
Pilot rounds: r_final=max(1,round(1.10*median(r_0,...,r_4)))
```

**[Kiến thức nền]** Công thức này nghĩa là lấy vòng điển hình của năm pilot rồi tăng theo heuristic10%; median bớt nhạy một pilot cực đoan, nhưng không chứng minh10% là mức tối ưu.''',
    '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Ba cột probability đặt tay từ bài07; AUC từng cột trên tám nhãn toy='+fmt(s['single_auc'])+'. Hill climbing chọn weight='+fmt(s['weights'])+'.\n\n'+table(s['rows'],[('i','Dòng'),('y','y'),('base','Ba score nền'),('hill_score','Hill output'),('tri','Rank45/35/20'),('fallback','Rank50/50'),('selected','Sau gate toy')])+f"\n\n**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Gate toy resample64 lần, seed42, cùng chỉ số cho cả hai predictor; tail fraction delta≤0={fmt(b['p_le_zero'])}, lower order statistic={fmt(b['low_order_statistic'])}, gate={b['gate']}. Lab dùng order statistics đơn giản để nhìn cơ chế, không gọi đó là percentile CI chính thức hoặc kiểm định đủ cho model selection. Kết quả selected là fallback khi gate không qua. Đây là điểm discovery, không đánh giá heldout trên dữ liệu mới.",
    script_code('exp_e_ensemble.py',73,89)+'\n\n'+script_code('exp_e_ensemble.py',291,305)+r'''

**[Từ repo]** Hill dòng74–78 chọn cột tốt nhất;80–88 thử thêm và kiểm gain;89 đổi counts thành weights. Pruning dòng293–296 fit lại mỗi subset;298–303 chọn cột bỏ và chấp nhận nếu delta≥−3e-6. Dòng291 giữ tối thiểu hơn ba cột khi còn tiếp tục. V1 gate khác ở cell23; V5.1 rounds ở cell13 dòng4–6.''',
    r'''| Quy tắc | [Từ repo] Tham số thật | Tăng / giảm; lý do |
| --- | --- | --- |
| Hygiene | drift<.005;spread∈[.90,1.10] | Nới ngưỡng cho nhiều candidate qua nhưng ít lọc lệch thang hơn; siết ngược lại. Không dùng test fraud labels. |
| Hill climbing | max_steps100;tol1e-7 ở nested calls | Tăng bước thử nhiều hơn; tol nhỏ chấp nhận gain nhỏ hơn, nhạy noise. |
| Prune | delta≥−3e-6;loop khi members>3 | Nới ngưỡng âm cho bỏ nhiều hơn dù có thể mất AUC; siết giữ nhiều hơn. |
| V1 bootstrap | FULL500,seed42,2.5/97.5percentiles | Thêm resamples giảm Monte Carlo noise, không tạo nhãn mới/validation mới. |
| V1 gate | lower>0 và p<.05 | Gate chặt hơn ít chọn ensemble; p source là fraction bootstrap delta≤0. |
| V3 bootstrap | N_BOOT1000;seed42 | Chẩn đoán prediction cố định, chưa bao phủ refit/selection uncertainty. |
| Secondary split | seed7 | Kiểm độ nhạy split meta; không train lại base trong outer nesting mới. |
| Pilot V5.1 | 5fold,seed42,median×1.10 | Nhiều pilot tăng compute; hệ số cao hơn thêm rounds, chưa chắc cải thiện. |

**[Từ repo]** Nguồn: exp_e_ensemble.py dòng25–89,195–211,287–308; V1 cell21/23; V3 cell3/18; V51 cell12/13. Không có selector Holm/private-simulation của các notebook khác trong predictor này.''',
    r'''**[Kiến thức nền]** Selector có thể trực tiếp dùng AUC dù base model tối ưu BCE. Tuy vậy AUC sau khi chọn trên một bank đã dùng nhiều lần vẫn là metric có điều kiện trên quá trình chọn đó. Paired bootstrap giữ cặp prediction cùng dòng và nhãn; resampling không độc lập hóa những lựa chọn đã diễn ra trước đó.

**[Từ repo]** Tên trường p_value trong source không đủ để gọi là bằng chứng tuyệt đối về mọi bất định toàn pipeline; nó được tính từ tỷ lệ bootstrap deltas≤0 cho các prediction đã có. Nguồn: V3 cell18 dòng120–134.''',
    r'''**[Kiến thức nền]** Winner's curse là hiện tượng ứng viên được chọn thắng có thể hưởng phần noise tích cực. Bỏ/thêm model dựa trên nhiều AUC gần nhau, rồi lại bootstrap chính winner, có thể bỏ sót uncertainty do chọn. Dừng sớm theo validation nhỏ có thể chọn rounds rất khác giữa folds.

**[Từ repo]** Pilot C2/D2 dao động mạnh đã được lưu; điều này giúp đặt câu hỏi về tính ổn định rounds, không cho phép khẳng định public/private gap do một thành viên. Nguồn: rounds_5fold.csv. Không mở thí nghiệm mới để “sửa” vấn đề trong lượt dạy học này.''',
    r'''| Phiên bản | Bộ chọn |
| --- | --- |
| [Từ repo] V1 | Gate tri-model so với best single, fallback50/50. |
| [Từ repo] V3 research | Hygiene → pool → method grid → LOO pruning → method argmax → diagnostic bootstrap. |
| [Từ repo] V3 notebook | 10members cố định, so3rules và LOO kiểm lại; không tự tái hiện toàn discovery history. |
| [Từ repo] V5.1 | Chọn rounds refit qua pilot; giữ simplex/recipe nền V3. |

**[Từ repo]** Nguồn: V1 cells21–23; exp_e_ensemble.py; V3 cell18; V51 cells12–13.''',
    r'''- **[Kiến thức nền]** “Bộ chọn không phải model nên không cần validation.” Nó dùng nhãn để quyết định predictor.
- **[Kiến thức nền]** “Bootstrap thêm số mẫu độc lập.” Nó tái lấy mẫu các dòng đã có.
- **[Từ repo]** “LOO là bỏ một dòng train.” Ở đây bỏ một model/cột.
- **[Kiến thức nền]** “Greedy tìm global optimum weights.” Nó chỉ cải thiện theo đường đi đã chọn.
- **[Kiến thức nền]** “Median×1.10 là định luật full-refit.” Đó là heuristic source đã chốt.''',
    r'''**[Kiến thức nền]** Hỏi: Vì sao dùng paired bootstrap? Đáp: hai predictor phải được chấm trên cùng dòng resample để giữ cấu trúc so sánh cặp.

**[Kiến thức nền]** Hỏi: Nếu thử100rules rồi winner gain rất nhỏ? Đáp: cần đánh giá quy trình chọn ngoài tập đã dùng chọn; một p nhỏ cho winner cố định chưa xử lý toàn bộ100lần thử.

**[Từ repo]** Hỏi: V5.1 chọn thêm EBM bằng gate này không? Đáp: TASK refit không chạy các variants; nó giữ10thành viên và đổi scope/rounds. Nguồn: V51 cell16 dòng20–34.'''
    ]
    extra=[r'''**[Từ repo]** Selector research nhận prediction OOF cho từng candidate và y; hygiene còn đọc score test để đo drift/spread không nhãn. Pilot nhận raw train theo split nội bộ và nhãn phần fit/validation. Không được coi test distribution hygiene là một phép chấm AUC test. Toy mục6 có tám hàng×ba cột base scores và y riêng; số dòng nhỏ chỉ nhằm nhìn từng thao tác.''',
    f'''**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Tám base rows → AUC ba cột → chọn cột khởi đầu → thử thêm từng cột, dừng khi gain dưới1e-7 → lấy weight counts. Một nhánh khác: đổi rank → tạo tri/fallback → resample cùng pos/neg indices64lần → tính delta đối chứng → lower/tail fraction → gate={b['gate']} → cột selected ở mục6. Lần chạy minh họa này không dùng score ấy để tuyên bố cải tiến trên cuộc thi.

**[Từ repo]** Ví dụ pilot thật C0: `[2750,2173,2312,2159,2515]` → median2312 → ×1.10=2543.2 → round2543; đã kiểm bằng code. Nguồn: V5.1 rounds_5fold.csv và rounds_full.json.''']
    lesson('12_selectors_and_rounds.md','12. Bộ chọn: hill climbing, pruning, bootstrap và rounds',sections,extra)

def pipeline():
    r=REAL; train=699960; test=299984; held=train//5; outer=train-held; es=(outer+9)//10; fit=outer-es
    members=[dict(member=k,scale=v['stored_scale'],v3=v['V3_raw'],z3=v['V3_margin'],v51=v['V51_margin']) for k,v in r['test_members'].items()]
    raw=r['raw_test']; relevant=['amount_usd','merchant_risk_score','velocity_score','cvv_retry_count','auth_method','merchant_category','used_vpn','is_foreign_transaction']
    text=r'''# 10. Pipeline từ giao dịch đến dự đoán cuối

**[Từ repo]** Luồng chuẩn là V1 → V3 research (=release V2) → V5.1 full refit. V1 là nền phương pháp/đối chứng, không là pretrained input bắt buộc của V3; V4 là các nhánh thử, không là một tầng bắt buộc tới V5.1. Nguồn: Canonical_Flow §2–7; V3 cell18 dòng144–159; V51 cell6 `base_frozen`, cell13.

Mục lục: [Quy ước shape](#shape) · [V1](#v1) · [V3](#v3) · [V5.1](#v51) · [Một ID thật](#trace) · [OOF và leakage](#oof) · [So sánh](#compare) · [Khi thuyết trình](#presentation). [Lộ trình đọc](00_START_READING.md), [kiểm kê](00_model_inventory.md), [tự kiểm tra](20_self_test.md).

<a id="shape"></a>
## Quy ước shape và nguồn dữ liệu

**[Từ repo]** Shape là số hàng×số cột. Raw train có699.960 dòng và24feature, kèm nhãn tách riêng; raw test299.984×24. ID không đưa làm raw feature. Nguồn: V1 cell5/7; V3 cell5; V51 cell6 `set_data`. Năm outer folds cùng StratifiedKFold(shuffle=True,seed42).

**[Kiến thức nền]** Một design matrix có d_f cột khi encoder fit ở fold f; d_f có thể phụ thuộc category hiện diện. Metadata lịch sử GLM A3/A4 ghi209/248 cột, nhưng không biến hai số này thành lời hứa shape cho mọi fold hoặc môi trường. Trong sơ đồ dùng d3_f,d4_f; cây V1 có60 cột theo code raw24+TE36, cây V3/V5.1 có69 cột raw24+TE/frequency/relative45.

**[Từ repo]** Các kích thước outer/early-stop ở các fit có90/10 được tính từ source split, không chạy train: outer train={{OUTER}},validation={{HELD}}; inner held đầu của10-fold có{{ES}} dòng,fit={{FIT}}. Nguồn: V3 cell12 dòng111–115,cell16 dòng27–35; V1 cell17 dòng58–61. Những fit dùng inner stopping chỉ fit khoảng72% toàn train; B2/B3 và C0 được refit outer train. Các full fits V5.1 dùng699.960 dòng.

<a id="v1"></a>
## V1: ba họ và rank blend

**[Từ repo]** Các hộp “apply” trong sơ đồ nhận validation/test qua đúng transform đã fit, không fit nhãn apply. Ngoại lệ scope không nhãn: spline V1 fit merchant risk của train+test trước CV. Nguồn: V1 cell7 dòng74–79; cell13/15/17/21/25.

```mermaid
flowchart TD
    R["Raw train 699960×24 + y699960; test299984×24"] --> S["5fold seed42; tr559968,va139992"]
    S --> G["GLM fit559968×d_f; spline V1 từ train+test"]
    S --> L["LGB fit559968×60; depth2,4leaves"]
    S --> X["XGB fit503971×60;3seeds;3000rounds"]
    G --> V["OOF699960×3; test299984×3; p,p,margin"]
    L --> V
    X --> V
    V --> K["Rank699960×3;test rank299984×3"]
    K --> C["Selector:1rule từ OOF699960×3 và y"]
    C --> T["Test score299984×1;rank45/35/20 hoặc50/50"]
    T --> CSV["CSV299984×2:id,is_fraud"]
```

**[Từ repo]** XGB V1 không dùng10% bị bỏ làm eval_set; không gọi đây là early stopping V1. Averaging seed/fold xảy ra trên margin XGB, probability GLM/LGB, rồi rank từng vector. CSV rank score không phải probability fraud. Nguồn: V1 cell17 dòng58–86;cell25.

**[Từ repo]** Hàm `is_cache_valid` của V1 chỉ kiểm tồn tại/đọc được và độ dài OOF/test; không kiểm ID,fold hoặc hash của array. Vì vậy chữ “verified” trong thông báo cache không tự chứng minh model đã train lại từ source notebook trong một run được lưu. Source V1 cell13 dòng13–27; không hứa scratch tái tạo prediction nguyên byte, nhất là TargetEncoder chưa khóa random_state.

<a id="v3"></a>
## V3: OOF mười cột, simplex và Platt

**[Từ repo]** A3/A4 và B2/B3 fit cả outer train. Các nhánh offset dùng clean margin ngoài mẫu cho train; C0 chọn vòng trong inner split rồi refit outer train. Các residual/D1 fit có inner early stopping. Nguồn: V3 cells10/12/14/16.

```mermaid
flowchart TD
    R["Raw train699960×24+y;test299984×24"] --> F["5fold42;tr559968;va139992"]
    F --> G["A3/A4 design559968×d3_f,d4_f;5seeds"]
    G --> M["Clean margin:tr559968×1;va139992×1;test299984×1;inner5fold"]
    F --> D["Tree design999944×69;fit statistics chỉ từtr"]
    D --> B["B2/B3:fit559968×69;out va139992×2"]
    D --> C["C0/C2:out va139992×2;5seeds"]
    D --> H["B5/B6,D1/D2:out va139992×4;3/5seeds"]
    M --> C
    M --> H
    G --> O["OOF699960×10;CV test299984×10"]
    B --> O
    C --> O
    H --> O
    O --> E["Mỗi meta fold:train559968×10;va139992×10;μ,σ,w mỗi10"]
    E --> Q["Score OOF699960×1;test mean299984×1"]
    Q --> P["Platt fit699960×1+y;2coefficients"]
    P --> CSV["Probability test299984×1;CSV299984×2"]
```

**[Từ repo]** Tree builder dựng dataframe cho cả train+test để truy cập apply rows, nhưng các bảng nhãn/statistics được fit từ fit_rows. Việc dataframe có999.944 hàng không nghĩa tất cả rows/labels đều được dùng model.fit. B2/B3 xuất probability; tám cột còn lại là margin trước meta. Nguồn: V3 cell12 dòng9–59;cell8;cell18.

**[Từ repo]** Bank cần cho V5.1 gồm20NPY OOF/test và1NPZ clean margins, kèm manifest. Notebook V3 phát hành có thể train scratch nhưng không tự xuất đầy đủ bank/manifest này; cần bước export riêng nếu tạo bank mới. Không hứa chạy nguyên hai notebook liên tiếp là đủ tái tạo input contract. Nguồn: Canonical_Flow §7; V3 cell8/22; V51 cell6.

<a id="v51"></a>
## V5.1: full refit không tạo OOF mới

**[Từ repo]** Nguồn: V51 cell11 `margin/tree`,cell12 `round_pilots`,cell13 `full_refit`. Số seed/cột giữ recipe V3; B5 lấy ba trong năm B6. A3 train offset dùng inner5fold×2seeds, còn test margin là mean các GLM full fit.

```mermaid
flowchart TD
    R["Raw train699960×24+y;test299984×24"] --> P["5pilots:fit559968×69;valid139992×69;5model roundcounts"]
    BANK["Frozen V3 OOF699960×10;testref299984×10;15margin arrays"] --> P
    P --> ROUND["Rounds5scalars:C0 2543,B6 376,C2 844,D1 3611,D2 1178"]
    R --> G["Full GLM699960×d3,d4;test299984×2"]
    R --> M["Train GLM offset699960×1:innerOOF;test299984×1:full fits"]
    R --> T["Full tree design999944×69;model.fit699960×69"]
    M --> T
    ROUND --> T
    G --> TEST["Seed average full-test299984×10"]
    T --> TEST
    BANK --> META["Meta fit từ OOF699960×10;5bộμ,σ,w;Platt2coefficients"]
    TEST --> APPLY["Apply meta;score299984×1"]
    META --> APPLY
    APPLY --> FINAL["Sigmoid probability299984×1;CSV299984×2"]
```

**[Từ repo]** Code `changed={m:(bank[m][0],mean(pred[m]))...}` giữ OOF cũ và thay test. Vì thế con số0.9510770826396684 vẫn là baseline OOF V3, không là OOF policy full refit hoặc OOF blend B. Nguồn: V51 cell13 dòng23–24; Canonical_Flow §9.

<a id="trace"></a>
## Theo một ID test thật xuyên suốt

**[Từ repo]** Chọn id={{ID}},vị trí0 trong sample_submission/test order. Các trường raw cần để minh họa model:

{{RAW}}

**[Từ repo]** Amount28.21 có cents2821,integer28,decimal_cents21; code keybank làm các khóa nhiều độ phân giải rồi factorize. Số category code toàn cục, TE table, scaler, knots và β của từng full/fold model không có đủ dạng serialized trong gói này để suy ra mọi feature số của riêng dòng từ raw. Không đặt số TE hoặc coefficient giả cho ID thật. Nguồn: V3 cell7; V51 cell8/9; `real_examples.json`.

**[Từ repo]** Những điểm thành viên **đã lưu thực sự** cho cùng ID:

{{MEMBERS}}

**[Từ repo]** B2/B3 cột raw ở thang probability; margin được tính bằng logit với clip1e-6 đúng source. V3 lấy từ test vectors frozen bank; V5.1 dựng lại average từng seed từ NPZ, B5 lấy đúng seed7/42/2026 của B6; A3 lấy cache margin full699960/299984. Chỉ đọc và tính average, không fit model. Nguồn: [read_real_examples.py](labs/read_real_examples.py), [CSV thành viên](evidence/full_course/smoke_test_member_trace.csv), V51 cell13.

| Phiên bản | [Từ repo] Đầu ra final thật của cùng ID | Truy vết được đến đâu? |
| --- | --- | --- |
| V1 | {{PV1}} rank score | Raw→khóa/recipe thấy trong code; thiếu vector test GLM/LGB/XGB và serialized transforms nên không tái dựng số từng thành phần. Final lấy từ CSV gốc. |
| V3 | {{PV3}} probability | Có10raw scores; thiếu đủ bộμ,σ,w từng meta fold nên không tính độc lập mọi trung gian. Final lấy từ CSV gốc. |
| V5.1 | {{PV51}} probability | Có10full-refit scores; thiếu metadata meta/calibration riêng được lưu trong ZIP nên không giả khẳng định tái dựng final từng phép nhân. Final lấy CSV pin. |

**[Từ repo]** Với hệ số Platt V3 đã ghi, có thể suy ngược bằng đại số `u=(logit(p)-b)/a` ra{{RECOVER}}. Đây là số **suy ngược từ final probability**, không là một intermediate được quan sát độc lập hoặc kiểm lại từ per-fold weights. Không dùng phép suy ngược này làm bằng chứng tái tạo end-to-end. V1 rank score và V3/V5.1 probability khác đơn vị nên không so độ lớn như cùng thang.

**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Muốn thấy từng phép nhân đến final trên số đầy đủ, theo dòng0 của bảng P8×3 ở bài07 → logit/standardize/w ở bài08 → Platt ở bài09. Các bảng ấy có đủ input/gradient/output và chạy bằng code; chúng minh họa cơ chế thu nhỏ, không thay vào những ô thiếu artifact của ID thật.

<a id="oof"></a>
## Tạo OOF từng bước và scope leakage

**[Kiến thức nền]** Với năm folds, một lần lặp chọn fold f làm validation; fit mọi thành phần học từ y/x đúng protocol trên bốn folds còn lại. Trong phần train ấy, tạo inner-cross-fit TE; để tạo offset train, còn phải fit GLM và toàn bộ representation trong từng inner train. Dự đoán outer validation rồi gán về đúng vị trí ID. Sau năm lần, mỗi train row có một prediction ngoài phần fit chứa nó; test lấy mean các fit outer.

**[Từ repo]** V3 lưu OOF thành NPY theo row order, không có ID kèm từng phần tử. Lab đọc ID/label chính thức để ánh xạ tám dòng fixture và kiểm nhãn, rồi lấy đúng vị trí; không suy vị trí từ assumption ID luôn bằng index. Tám dòng ví dụ thật (chọn4fraud/4non-fraud để đọc, **không dùng để chọn winner hoặc tính AUC**):

{{OOF}}

**[Từ repo]** Full10cột ở [smoke_oof_8rows.csv](evidence/full_course/smoke_oof_8rows.csv); A3/A4/C2 là margin, B2 là probability. Nguồn: checkpoint SHA manifest; smoke_inputs/train.csv; data/train.csv ID/nhãn phục vụ đối chiếu. Không tự diễn giải từng prediction thành đóng góp nhân quả của feature.

**[Kiến thức nền]** Vì sao không dùng prediction train thường? Một model fit trên dòng i có thể mang thông tin y_i vào score của i; meta học từ score ấy gặp mức tự tin không có khi apply. OOF giảm vấn đề trực tiếp này ở base. Tuy nhiên muốn đánh giá toàn pipeline, còn phải xét các phụ thuộc chéo giữa bank rows và scope của selector/calibration.

| Scope | Dữ liệu được phép | Điểm dễ nhầm |
| --- | --- | --- |
| [Từ repo] Base OOF row ởfold0 | Base fit không chứafold0; encoder học nhãn cũng không dùngfold0. | Đúng với việc chấm base trênfold0, không tự xác nhận toàn stack. |
| [Từ repo] Meta train trên rowsfold1–4 | OOF của các rows này đã được tạo bởi base fit trừ fold riêng của row. | Những base fits ấy có thể đã thấy nhãnfold0, tức meta-validation. |
| [Từ repo] Platt trên toàn OOF | Nhận y của tất cả rows khi fit mapping. | Logloss chấm lại các rows ấy chưa là heldout calibration. |
| [Từ repo] Method/hyperparameter/member choice | Cùng bank/folds đã dùng nhiều lượt thử. | Validation score của winner có selection uncertainty chưa được bao phủ đầy đủ bởi bootstrap fixed predictions. |

**[Kiến thức nền]** Ví dụ logic: row r thuộcfold1 có OOF do base fit cácfold0,2,3,4. Khi row r làm meta-train để chấmfold0, cột của r đã phụ thuộc nhãnfold0 qua base fit. Không phải y_r tự lọt vào OOF_r, nhưng pipeline đánh giá meta chưa tách toàn bộ nhãn validation. Nguồn code của cấu trúc này: V3 cell10/12/14/16 tạo bank theo CV_SPLITS,cell18 chia lại bank.

**[Kiến thức nền]** Protocol nghiêm ngặt hơn: giữ outer validation ngoài cùng; trong outer train dựng lại TE,base OOF,margin,selection,meta và calibration theo các split nội bộ; fit base cuối trên outer train; chỉ apply outer validation một lần để đo. Không lấy score test/full refit để tự bịa OOF. Giáo trình không mở thí nghiệm này.

**[Từ repo]** Seeds V3 thay TE permutation/sampling và được average; outer seed42 giữ split đối chứng. Meta diagnostic seed7 chỉ chia lại meta bank, chưa tạo base bank mới. Nguồn: V3 cell3,10,12,18 dòng107–112. Không lặp thử inner3-vs5 của V7.3 để giải thích các điểm số này.

<a id="compare"></a>
## So sánh ba phiên bản và ý nghĩa kết quả

| Mục | V1 | V3 research | V5.1 full refit |
| --- | --- | --- | --- |
| [Từ repo] Base | GLM,LGB,XGB | A3,A4,B2,B3,B5,B6,C0,C2,D1,D2 | Giữ đúng10cột V3 |
| [Từ repo] Ai đưa input cho ai | Transform→base→rank blend | GLM→offset trees;10score→simplex→Platt | Full base test→meta từ OOF V3→Platt |
| [Từ repo] Khác biệt chính | Ba họ,weights cố định | Representation/seed/offset/members/meta đều đổi | Scope fit100% và rounds policy đổi |
| [Từ repo] OOF lịch sử | .9508988577291527 | .9510770826396684 | ⚠️ KHÔNG TÌM THẤY OOF riêng của policy |
| [Từ repo] Public được nguồn ghi | .95069 | .95092 | .95123 |

**[Từ repo]** Nguồn điểm: Canonical_Flow §9; final_ensemble_summary. Không tính mới AUC từ tám dòng minh họa. V1→V3 OOF tăng0.00017822491051566747 trong lịch sử, nhưng đổi nhiều yếu tố nên chưa quy toàn bộ gain cho một cơ chế riêng. V3→V5.1 public được ghi tăng0.00031; không có OOF policy và nhãn test để xác nhận nguyên nhân hoặc kết quả private.

**[Suy luận]** Giải thích hợp lý là representation giúp base học các pattern khác, offset giúp cây tập trung phần cần sửa, averaging/constraints hãm một phần biến thiên, full refit tận dụng thêm dòng. Đây là các lý do có thể có; chỉ controlled ablation phù hợp mới định lượng từng lý do. B5 trùng seed B6 và các nhánh dùng chung GLM khiến “10model độc lập” là mô tả sai.

<a id="presentation"></a>
## Bốn câu nói có thể dùng khi thuyết trình

- **[Từ repo]** “V1 là tiền thân phương pháp; V3 final không cần nạp predictor V1.”
- **[Từ repo]** “V3 có10cột, nhưng B5 là subset seed B6 và GLM còn cấp offset.”
- **[Từ repo]** “V5.1 giữ OOF V3 cho meta và thay test vectors bằng full refit; tôi không gọi điểm OOF V3 là điểm policy V5.1.”
- **[Kiến thức nền]** “OOF base, meta validation và kiểm định toàn pipeline là ba scope phải giải thích riêng.”

**[Kiến thức nền]** Nếu chỉ nhớ một điều, hãy nhớ: mỗi mũi tên có một tập rows được phép học, một thang score và một shape; hiểu ba điều đó giúp trả lời đa số câu hỏi vặn.
'''
    substitutions={'{{OUTER}}':str(outer),'{{HELD}}':str(held),'{{ES}}':str(es),'{{FIT}}':str(fit),'{{ID}}':str(r['test_id']),
      '{{RAW}}':table([dict(feature=k,value=raw[k]) for k in relevant],[('feature','Feature raw'),('value','Giá trị thật')]),
      '{{MEMBERS}}':table(members,[('member','Member'),('scale','Thang raw'),('v3','V3 raw'),('z3','V3 margin'),('v51','V5.1 margin')]),
      '{{PV1}}':repr(r['final_V1_rank_score']),'{{PV3}}':repr(r['final_V3']),'{{PV51}}':repr(r['final_V51']),
      '{{RECOVER}}':fmt(r['V3_score_recovered_from_final_probability']),
      '{{OOF}}':table(r['oof_records'],[('id','ID'),('is_fraud','y'),('A3','A3 margin'),('A4','A4 margin'),('B2','B2 probability'),('C2','C2 margin')])}
    for key,value in substitutions.items(): text=text.replace(key,value)
    assert '{{' not in text
    write('10_pipeline_end_to_end.md',text)

def self_test():
    # Mỗi câu gồm: loại kiến thức, câu hỏi, đáp án, locator nguồn.
    Q=[
    ('Từ repo','V1 có những họ mô hình nền nào?','GLM/logistic, LightGBM và XGBoost ba seed.','V1 cells13,15,17; [bài01–03](01_logistic_glm.md)'),
    ('Từ repo','V3 research và release V2 có phải hai kiến trúc riêng nối tiếp nhau không?','Không; đó là hai tên cho cùng bản phát hành được xác minh bằng byte notebook/CSV.','Canonical_Flow §1/5; [kiểm kê](00_model_inventory.md)'),
    ('Kiến thức nền','OOF là gì?','Prediction cho một dòng train từ phần fit không chứa dòng đó; còn phải xét scope encoder và toàn pipeline.','[pipeline](10_pipeline_end_to_end.md#oof)'),
    ('Từ repo','Kể đủ10short IDs thành viên final V3.','A3,A4,B2,B3,B5,B6,C0,C2,D1,D2.','V3 cell18 dòng5–16; V51 cell4 SHORT'),
    ('Từ repo','Hai cột nào lưu probability trong bank V3?','B2 và B3; meta đổi logit sau khi average probability.','V51 cell6 matrix; [bài07](07_rank_seed_fold_blends.md)'),
    ('Kiến thức nền','Simplex ràng buộc weights như thế nào?','Không âm và tổng bằng1.','V3 cell18 dòng39–43; [bài08](08_simplex_meta.md)'),
    ('Từ repo','Platt final nhận bao nhiêu cột?','Một score ensemble, không trực tiếp10cột base hoặc24raw features.','V3 cell20 dòng6–7; [bài09](09_platt_calibration.md)'),
    ('Từ repo','D3 trong exp_d_cat_ebm.py thực sự gọi class nào?','HistGradientBoostingClassifier của sklearn.','Script dòng262–277; [bài05](05_histgbdt_research.md)'),
    ('Từ repo','V5.1 dùng output V4 hoặc Grandmaster làm base input bắt buộc không?','Không; predictor refit đọc raw competition data và bank V3.','Canonical_Flow §2/7; V51 load_base/full_refit'),
    ('Từ repo','CSV V1 có tự mang nghĩa probability fraud không?','Không; code final là rank blend, dù các giá trị trong0–1.','V1 cell25; [bài07](07_rank_seed_fold_blends.md)'),
    ('Kiến thức nền','Vì sao cần sigmoid sau margin?','Margin có thể nằm ngoài0–1; sigmoid đổi sang khoảng xác suất, nhưng calibration thực tế còn phải được kiểm.','[bài01 mục4–5](01_logistic_glm.md#s4)'),
    ('Kiến thức nền','Spline giúp logistic phi tuyến theo raw x như thế nào?','Tạo nhiều basis theo x rồi học tổng có hệ số; tuyến tính theo β nhưng cong theo raw x.','[bài06](06_target_encoding_splines.md)'),
    ('Kiến thức nền','Vì sao nhóm TE chưa thấy trả prior?','Với n=s=0, công thức còn απ/α=π.','[bài06 mục5](06_target_encoding_splines.md#s5)'),
    ('Kiến thức nền','Vì sao metric AUC không đồng nghĩa objective AUC?','Metric chấm/xác định stopping; gradient để fit phụ thuộc objective như binary loss.','V3 cell12 dòng117; [bài02](02_lightgbm.md)'),
    ('Từ repo','Vì sao B5 và B6 phụ thuộc nhau?','B5 average ba prediction seed thuộc cùng năm fit của B6 trong notebook final.','V3 cell12 dòng131–137; V51 cell13 dòng21'),
    ('Từ repo','Vì sao không chỉ nhìn weight A3 rồi quyết định bỏ GLM?','A3 còn cung cấp offset; bỏ riêng cột A3 chưa bỏ ảnh hưởng GLM trong B5/B6/C2/D2.','V3 cells10,12,14,16; [bài01](01_logistic_glm.md)'),
    ('Kiến thức nền','Vì sao average probability khác sigmoid average margin?','Sigmoid là phi tuyến, nên không đổi chỗ với mean nói chung.','[bài07 mục5–6](07_rank_seed_fold_blends.md#s5)'),
    ('Kiến thức nền','Vì sao calibration slope dương giữ ranking?','Affine với slope dương và sigmoid tăng đều giữ thứ tự toán học; cần xét ties do máy/clipping.','[bài09](09_platt_calibration.md)'),
    ('Kiến thức nền','Tại sao mean weights chưa đủ tái tạo test V3?','Cần μ,σ,w của từng meta fold và mapping calibration, không chỉ mean w.','[bài08 mục5/8](08_simplex_meta.md#s5)'),
    ('Từ repo','Sự khác nhau giữa a,b của simplex optimizer và Platt là gì?','a,b simplex giúp tìm w rồi bị bỏ; Platt fit một mapping khác từ score OOF.','V3 cell18 dòng28–43,cell20; [bài08–09](08_simplex_meta.md)'),
    ('Kiến thức nền','Muốn blend hai CSV cùng số dòng nhưng xáo thứ tự, phải làm gì trước?','Kiểm schema,ID không thiếu/trùng,tập ID khớp; reindex theo sample rồi kiểm thang/finite.','baseline00 cell3; [bài07](07_rank_seed_fold_blends.md)'),
    ('Từ repo','C2 predict output_margin với DMatrix đã có base_margin: có cộng GLM thêm không?','Không; prediction đã gồm baseline.','V3 cell14 dòng75–90; [bài03](03_xgboost.md)'),
    ('Từ repo','B6 raw_score residual: phải làm gì với m_apply?','Cộng đúng một lần vào raw residual của LightGBM.','V3 cell12 dòng124–125; [bài02](02_lightgbm.md)'),
    ('Kiến thức nền','Nếu tăng α TE, nhóm ít quan sát thay đổi thế nào?','Bị kéo mạnh hơn về prior; không có bảo đảm AUC tăng.','[bài06 mục5/8](06_target_encoding_splines.md#s5)'),
    ('Từ repo','Nếu tăng min_child_weight XGBoost từ10 lên20, có phải đổi minimum leaf rows từ10 lên20 không?','Không; tham số ràng buộc tổng Hessian. Mức ảnh hưởng phụ thuộc p của các dòng.','[bài03 mục8](03_xgboost.md#s8)'),
    ('Kiến thức nền','699960dòng,5fold đều: outer train/validation có bao nhiêu dòng?','559968train và139992validation; phép tính đã chạy trong builder.','[pipeline shape](10_pipeline_end_to_end.md#shape)'),
    ('Kiến thức nền','Với max_depth2 và num_leaves3, cây có bắt buộc4lá không?','Không; tối đa theo cả hai ràng buộc và split hợp lệ, có thể ít hơn3.','[bài02 mục4/12](02_lightgbm.md#s4)'),
    ('Từ repo','Một nhóm raw categorical có ít category: có chắc CatBoost luôn dùng ordered target statistics không?','Không; one_hot_max_size16 có thể khiến category xử lý one-hot; source không ép boosting_type.','[bài04 mục4/8](04_catboost.md#s4)'),
    ('Từ repo','Nếu dùng β normalized để báo cáo trong lr_stdlogit thay classifier.decision_function, có bảo đảm tái lập predictor không?','Không; prediction dùng coefficients/intercept thật, normalization báo cáo là bước khác.','exp_e_ensemble.py dòng175–184; [bài11](11_logistic_meta_research.md)'),
    ('Kiến thức nền','OOF rowfold1 được tạo bởi base fit gồmfold0; dùng nó làm meta-train để chấmfold0 có phụ thuộc nhãn chéo nào?','Meta-train feature có thể phụ thuộc yfold0 qua base fit; đây là lý do chưa outer-nested toàn pipeline.','[pipeline OOF](10_pipeline_end_to_end.md#oof)'),
    ('Kiến thức nền','Tất cả5folds thắng có đủ chứng minh cải thiện private không?','Không; folds có tương quan, selection có thể đã xem chúng, private labels/phân phối chưa biết.','[bài12 mục9–10](12_selectors_and_rounds.md#s9)'),
    ('Từ repo','Có thể lấy OOF0.95107708 ghi làm OOF V5.1 full refit không?','Không; đó là baseline V3, V5.1 giữ OOF cũ và thay test vectors.','V51 cell13 dòng23; [pipeline](10_pipeline_end_to_end.md#v51)'),
    ('Kiến thức nền','Bootstrap một winner đã chọn sau nhiều trial bỏ sót uncertainty nào?','Việc refit, thử hyperparameter/member/rule và chọn winner trên cùng validation.','[bài12](12_selectors_and_rounds.md)'),
    ('Từ repo','B4 thua B2 có chứng minh chỉ depth3 gây giảm không?','Không; B4 còn đổi lr,leaves,min_child,L1/L2,colsample,rounds và seed count.','exp_b_lgb.py dòng212–228; [bài02](02_lightgbm.md)'),
    ('Kiến thức nền','Đề xuất protocol kiểm toàn kiến trúc nghiêm ngặt hơn.','Giữ outer validation ngoài cùng; dựng lại encoder/base OOF/margin/selector/meta/calibration chỉ bên trong outer train rồi apply validation một lần.','[pipeline OOF](10_pipeline_end_to_end.md#oof)'),
    ('Từ repo','Vì sao không khẳng định đã tái tạo mọi trung gian của ID699960 từ raw?','Thiếu serialized transforms/β hoặc per-fold meta normalization/weights/calibration riêng; chỉ có một số prediction đã lưu và final CSV.','[trace thật](10_pipeline_end_to_end.md#trace)'),
    ('Kiến thức nền','Một model có AUC riêng thấp hơn có thể giúp blend không?','Có thể nếu sửa bất đồng hữu ích; cần OOF/ablation phù hợp, correlation thấp chưa đủ.','[bài04](04_catboost.md)'),
    ('Từ repo','Tên “Natural cubic spline” có đủ xác định thuật toán và scope V1 không?','Không; code gọi SplineTransformer degree3 và fit train+test trước CV; không tự kết luận natural boundaries từ comment.','V1 cell7 dòng74–80; [bài06](06_target_encoding_splines.md)'),
    ('Kiến thức nền','Vì sao không fit meta từ predictions in-sample của full models rồi gọi đó là OOF?','Các score đã học nhãn chính dòng; đó là distribution khác prediction ngoài mẫu và không đáp ứng định nghĩa OOF.','[bài08](08_simplex_meta.md)'),
    ('Từ repo','Hãy phân biệt A, B, V1, V3 và V5.1 bằng một câu mỗi tên.','A=GM pin gốc; B=logit80/20A/V5.1; V1=tri-model rank tiền thân; V3=10cột simplex/Platt,releaseV2; V5.1=full refit V3 dùng OOF V3 cho meta.','AGENTS.md; Canonical_Flow; [pipeline](10_pipeline_end_to_end.md)')
    ]
    assert len(Q)==40
    E=[
      'Dòng4 bài01 có z=.2. Tính sigmoid(z).',
      'Dùng bảng8dòng bài01, tính mean BCE trước/sau một update; đối chiếu softplus(z)−yz.',
      'Với x,y bảng bài01 và w=b=0, tính gradient_w,gradient_b rồi update với step.4.',
      'TE dòng0 có s0,n1,π.5,α2. Tính p,logit(p),và probability của nhóm chưa thấy.',
      'Newton leaf có G=1,H=.5,λ=1. Tính v=−G/(H+λ).',
      'Lấy hàng0 bảng offset bài03: cộng margin−1.8 và correction đã in trong bảng, rồi sigmoid; không cộng margin hai lần.',
      'Dòng0 bài07 có ranks.125,.25,.375. Tính45/35/20rank,mean(.1,.15,.25),sigmoid(mean logit của ba p).',
      'Lấy logit(p1=.1),μ vàσ trong bài08. Tính standardized value dòng0/cột1.',
      'Dùng S dòng0 bài08 và weights tự đặt[.2,.3,.5], tính tổng score. Không dùng weights learned để trả lời bài này.',
      'Dùng5pilot thật C0[2750,2173,2312,2159,2515], tính median rồi round(1.10×median).'
    ]
    W=[
      ('Thay logit blend bằng probability blend thì sao?','Các khoảng cách score được phối khác; ngay ví dụ bài07 hai output khác nhau. Phải kiểm định một thay đổi, không suy từ invariance AUC từng cột.','07_rank_seed_fold_blends.md'),
      ('Thay cross-fit TE bằng bảng học toàn train rồi apply chính train thì sao?','Nhãn chính dòng có thể lọt vào feature, nhất là nhóm hiếm; smoothing không xóa leakage.','06_target_encoding_splines.md'),
      ('Thay GLM OOF margin bằng margin in-sample cho train residual trees thì sao?','Cây học trên nền tự tin do đã thấy nhãn của dòng; không tương ứng apply ngoài mẫu.','03_xgboost.md'),
      ('Bỏ normalization trước simplex thì sao?','Weight có thể bù khác biệt đơn vị/variance thay vì chỉ khai thác tín hiệu; đây là recipe mới.','08_simplex_meta.md'),
      ('Cho phép weight âm thay simplex không âm thì sao?','Mở rộng họ meta và có thể bù các cột tương quan; đồng thời tăng tự do/phương sai, cần regularization/validation.','11_logistic_meta_research.md'),
      ('Thay cây3lá bằng16lá thì sao?','Cho nhiều phân vùng hơn; có thể bắt thêm tương tác hoặc noise. Chỉ outcome validation phù hợp mới quyết định.','02_lightgbm.md'),
      ('Thêm Platt có slope dương để nâng AUC thì sao?','Nó không đổi thứ tự toán học của một score, trừ hiệu ứng ties/số học; mục tiêu là calibration.','09_platt_calibration.md'),
      ('Thay meta bank OOF V3 bằng output test full-refit để học weights thì sao?','Test không có nhãn và không thay thế OOF train; dùng nó để tự tạo metric/OOF là sai scope.','10_pipeline_end_to_end.md'),
      ('Thay median5pilot bằng maxpilot thì sao?','Thường chọn số vòng ít nhất không thấp hơn median, nhạy pilot cực đại; chưa có bằng chứng sẽ cải thiện.','12_selectors_and_rounds.md'),
      ('Giữ cùng pipeline nhưng đổi CV seed thì sao?','Partition và distribution score thay đổi; so sánh cần cùng ID/fold/seed hoặc một protocol mới rõ ràng, không ghép metric lệch split.','10_pipeline_end_to_end.md')
    ]
    sheets=[
      ('GLM','01_logistic_glm.md','Input là design matrix các biến raw đã biến đổi, không chỉ24cột. Tính z=b+Xβ rồi sigmoid. Logistic tối ưu BCE với phạt hệ số; AUC là đánh giá khác. V1 C1/max_iter500; A3 C1/A4 C.5,solverlbfgs,max_iter600,tol1e-4. Spline/TE phải fit đúng scope; A3 gọi recipeA1 và tạo offset. A4 mở rộng TE gọn, bỏ OHE2D của A2. Năm seed chủ yếu làm khác TE/sampling, không thêm nhãn. Khi bị hỏi vì sao tuyến tính học được cong, chỉ vào basis chứ không nói solver tự uốn x. Weight A3 trực tiếp không đo toàn tác động vì nhiều cây dùng GLM nền.'),
      ('LightGBM','02_lightgbm.md','Input cây V3 là69cột. Cây học nối tiếp; g=p−y,h=p(1−p); Newton leaf−G/(H+λ),cộng từng correction nhỏ. Leaf-wise chọn lá có lợi ích split cao; max_depth và num_leaves cùng giới hạn. B2 có3lá/2800vòng; B3 có4lá/2200vòng; B5/B6 là GLM-offset4lá,lr.025. B5 là subset3seed B6; V5.1 offset376vòng. B2/B3 trả probability,còn B6rawresidual cần cộng m_apply. MetricAUC không thay objectivebinary. B4 đổi nhiều tham số nên không quy giảm riêng cho depth. Khi được hỏi prediction sai thang, kiểm margin addition và ID trước khi kết luận model yếu.'),
      ('XGBoost','03_xgboost.md','Input là69features và base_margin riêng nếu C2. C0 lossguide3lá,C2 5lá,max_depth0 trong code; C1 4lá đã thử rồi bỏ. Histogram tìm split; Hessian đo độ cong loss, min_child_weight ràng buộc tổng Hessian chứ không số dòng. C2 truyền GLM margin train ngoài mẫu và apply phù hợp vào DMatrix. output_margin đã gồm base_margin, không cộng lại. Native predict dùng iteration_range đếnbest+1 theo source. V5.1 chốt C0=2543,C2=844vòng. Đổi thang GLM dù giữ AUC có thể đổi gradients và cây. Không gọi rank:pairwise là objective của TASKrefit.'),
      ('CatBoost','04_catboost.md','D1/D2 nhận69features,rawcategorical chuyểnstring; D2 còn có Pool baseline. Cây đối xứng dùng cùng điều kiện ở mỗi tầng; lá vẫn có giá trị riêng. D1 depth3/lr.03/L210/random_strength1.5,ba seed;D2 depth3/lr.025/L215,năm seed. V5.1 rounds3611/1178. RawFormulaVal của Pool có baseline đã là margin tổng. one_hot_max_size16 không nghĩa mọi category đều dùng target statistics; source không ép Orderedboosting. AUC riêng D1 thấp chưa đủ bỏ vì có thể bổ sung ở ensemble; cần ablation đúng. Không diễn giải variation pilot như nguyên nhân chắc chắn của gap private.'),
      ('HistGBDT D3','05_histgbdt_research.md','D3 là sklearn HistGradientBoostingClassifier,trong script có tênEBM. Histogram cộng gradient/Hessian theo bin,quét các ranh giới với tổng tích lũy. D3 max_iter1500,lr.03,4lá,depth2,minleaf80,L25,earlystopping,validation.1,patience50,ba seed. Input69features; outputmargin. Nó là implementation riêng,không phải LightGBM đổi tên hoặc EBM. Source/checkpoint có trong research nhưng không nằm final10,V5.1 không refit. Toy4bins chỉ giúp hiểu phép tính,không chứng minh đã chạy sklearn. Bỏ D3 giúp pool một chút trong log không chứng minh model vô dụng nói chung.'),
      ('TE và spline','06_target_encoding_splines.md','TE nhóm dùng(s+απ)/(n+α),sau đó logit. αlớn co vềprior;unseen trảprior. Cảprior lẫncounts phải tính ngoài inner held. TargetEncoder fit_transform có cross-fitting;fit().transform() trên cùngtrain khác. GLM V3 exactcontinuousα50,cộtkhác30;digit50;treeint/dec100,exact20,lead250. Spline tạo basis mềm;degree3,uniform10risk/velocity,quantile7nhómkhác. Không gọi comment Natural là bằng chứng BC. V1 spline fittrain+test khôngnhãn trướcCV;V3 fit trongGLM scope. Factorization chỉ là định danh,không làrisk. Smoothing không chữa việc đã đọc nhãn trái scope.'),
      ('Blend và averaging','07_rank_seed_fold_blends.md','Xác định ID và đơn vị trước mọi phép cộng. Probability blend,logit blend và rank blend khác nhau. Sigmoid phi tuyến nên averagep khác sigmoidaveragez. V1 averagefold/seed rồi rank,weightsGLM.45/XGB.35/LGB.20 hoặc fallbackGLM/LGB.5/.5. V3/V5.1 B2/B3averagep rồi metachuyểnlogit;cácnhánhkhác average margin. Rank percentile trong0–1 không làfraud probability. Seed averaging không tạo mẫu độc lập;fold averaging không giốngfullrefit. BbenchmarklàGM80/V5.1_20trênlogit,không làV1. Khi bị hỏi tác dụng monotonetransform,phân biệt AUC mộtvector vớiweighted sum nhiềuvector.'),
      ('Simplex meta','08_simplex_meta.md','Input699960×10OOF margins,test299984×10,cùngthứtựmembers. Fitμ/σ trênmetatrain,w≥0,tổng1. OptimizerSLSQP200bước,ftol1e-8,BCE+L21e-4,cònfita∈[.1,10],b∈[−10,0]. Hàm chỉtrảw;blend tínhu=S@w,average test qua5folds. Plattcuối làfitkhác. Meanweights không phải importance và không đủ tái lập predictor thiếuμ/σ/wtừngfold. BaseOOF khôngtựbiếnmeta-bank reuse thànhouter-nestedtoànpipeline. V5.1 ápmeta từOOFV3 lênfull-refit test;distributiontransfer chưa cóOOFpolicyriêng đểxác nhận.'),
      ('Platt','09_platt_calibration.md','Input mộtcột score ensemble,không10cộtbase. FitlogisticC10,max_iter1000 trênOOFscore vày. Prediction p=sigmoid(a_cal u+b_cal). Source fit rồiasserta_cal>0,chứkhôngconstraintdươngtrongcal.fit. Positiveslope giữranking toán học;AUCkhôngtựtăng,nhưngthangprobability ảnh hưởngthreshold/blendkhác. Metriclogloss/Brier chấmlạiOOFđãfitcal chưaheldoutcalibration. HệsốV3lưu2.2387013215821976và−6.475622240279092;khônggán thànhhệsốđãxácminhriêngrunV5.1. Thiếuthangmeta foldkhôngthểtừmeanweight suyra mọiintermediate.'),
      ('Logistic stacking','11_logistic_meta_research.md','CùngclasslogisticnhưnginputlàKcộtOOFstandardized,khácGLMraw-featurevàPlatt1cột. Họcβ,b khôngràngbuộcβdươnghaytổng1;L2hạnchếhệsố. Cgrid.01/.05/.20ởfullpool,.05/.20saoprune;max_iter1000. Prediction dùngdecision_functionthật;normalizedβ đểbáocáokhôngđượcthaypredictor. Âmcoefficientcóthểbùcollinearcolumns,khôngtựchứngminhmodelđảonhãn. Nhiềucột/cáclầnthửC cầnvalidationphùhợp. V3researchthửnhưngfinalchọnsimplex,V5.1khôngcótầnglr_stdlogitbắtbuộc.'),
      ('Selectors và rounds','12_selectors_and_rounds.md','Selector thấyOOF/yvàquyếtdịnhrule/member;khôngđứngngoàiquátrìnhhọc. Hygiene dùngdrift/spreadtestkhôngnhãn;khônglàtestAUC. Hillclimbgreedy100steps,tol1e-7;LOObỏmodel/refitmeta,chấpnhậndelta≥−3e-6. V1bootstrap500,gateCI_low>0vàtailfraction<.05;V3bootstrap1000chẩnđoánpredictioncốđịnh. Bootstrapkhôngbaoquáthếtrefit/selectionuncertainty. V5.1rounds=max(1,round1.10×median5pilots);heuristickhônglàđịnhluật. MedianC02312→2543vòng. Muốnchốtcausalimprovementphảioutervalidationtáchkhỏichọnrule.'),
    ]
    # Bản biên tập phiếu ôn: viết đủ khoảng trắng và tách vai trò rõ ràng.
    sheet_texts=[
    'Đầu vào là design matrix sau các phép biến đổi, không chỉ 24 cột thô. Logistic tính z=b+Xβ rồi sigmoid; tối ưu BCE có regularization, còn AUC đo ranking. V1 dùng C=1 và max_iter=500. A3 dùng recipe A1, C=1; A4 dùng C=.5; cả hai có năm seed, solver lbfgs, tối đa 600 bước và tol=1e-4. Spline tạo khả năng uốn theo raw x; TE đưa rủi ro nhóm vào cột số. Mọi phép học phải đúng scope. A3 còn tạo offset cho cây nên trọng số ensemble trực tiếp thấp chưa đủ nói GLM ít quan trọng. Khi trả lời câu hỏi, tách feature engineering khỏi thuật toán logistic và tách max_iter khỏi số cây.',
    'Đầu vào cây V3 là 69 cột. Boosting cộng nhiều cây nhỏ; gradient g=p−y và Hessian h=p(1−p) xác định mức sửa. Công thức leaf minh họa là −G/(H+λ). Leaf-wise chọn lá có gain tốt nhất, nhưng max_depth và num_leaves vẫn cùng giới hạn. B2 có ba lá và 2.800 vòng; B3 có bốn lá và 2.200 vòng. B5/B6 dùng GLM offset, bốn lá, lr=.025; full refit có 376 vòng. B5 là ba seed nằm trong B6. B2/B3 trả probability; raw residual B6 phải cộng m_apply. Metric AUC không đổi objective binary thành AUC loss. B4 đổi nhiều tham số, vì vậy không quy chênh lệch B4–B2 riêng cho depth.',
    'Đầu vào C2 là 69 feature cùng base_margin riêng. C0 dùng lossguide, ba lá; C2 năm lá; max_depth=0 là giá trị code thật, không nghĩa không có cây. C1 bốn lá đã thử rồi loại. Hessian đo độ cong loss; min_child_weight giới hạn tổng Hessian chứ không trực tiếp số dòng. Train baseline phải ngoài mẫu, apply baseline phải đúng dòng. output_margin của DMatrix đã có baseline là margin tổng, không cộng lại GLM. Source giới hạn iteration_range tới best_iteration+1 khi cần. V5.1 chốt C0=2.543 và C2=844 vòng. Đổi thang margin dù giữ AUC nền vẫn đổi gradient/Hessian. TASK refit dùng binary:logistic, không rank:pairwise.',
    'D1/D2 nhận 69 feature; raw categorical chuyển thành string. D2 còn nhận Pool baseline. Cây đối xứng dùng cùng điều kiện ở mỗi tầng nhưng các lá có giá trị riêng. D1 depth=3, lr=.03, L2=10, random_strength=1.5, ba seed. D2 depth=3, lr=.025, L2=15, năm seed. V5.1 chốt 3.611 và 1.178 vòng. RawFormulaVal với Pool baseline đã là margin tổng. one_hot_max_size=16 không có nghĩa mọi category dùng target statistics; source không ép Ordered boosting. D1 AUC riêng thấp vẫn có thể bổ sung cho ensemble, cần ablation đúng để đo. Dao động pilot không đủ chứng minh một thành viên gây gap public/private.',
    'D3 là HistGradientBoostingClassifier của sklearn dù tên script có EBM. Histogram gom gradient/Hessian theo bin rồi quét ranh giới bằng tổng tích lũy. Source đặt max_iter=1500, lr=.03, bốn lá, depth=2, min_samples_leaf=80, L2=5, early stopping, validation_fraction=.1 và patience=50; ba seed. Input có 69 feature, output margin. Đây là implementation riêng, không phải LightGBM đổi tên và cũng không phải ExplainableBoostingClassifier. Có source/checkpoint nghiên cứu D3 nhưng final 10 cột và V5.1 không dùng nó. Toy bốn bins chỉ kiểm phép tính, không chứng minh sklearn đã được chạy. D3 bị loại trong pool ấy không đồng nghĩa thuật toán luôn vô ích.',
    'TE nhóm dùng (s+απ)/(n+α) rồi logit. α lớn kéo mạnh về prior; nhóm chưa thấy trả prior. Khi encode train, cả prior và counts phải tính ngoài inner held. TargetEncoder fit_transform có cross-fitting; fit rồi transform chính train là quy trình khác. GLM V3 exact continuous dùng α=50, cột khác 30; digit 50. Cây int/decimal 100, exact 20, lead2 50. Spline degree=3, uniform 10 knots cho risk/velocity, quantile 7 cho nhóm khác. V1 fit spline train+test không nhãn trước CV; V3 fit bên trong GLM scope. Factorization chỉ định danh nhóm, không ước lượng rủi ro. Smoothing không chữa việc đọc nhãn ngoài scope.',
    'Kiểm ID và đơn vị trước mọi phép cộng. Probability blend, logit blend và rank blend khác nhau; sigmoid phi tuyến nên không đổi chỗ với mean. V1 average fold/seed rồi rank, weights GLM=.45, XGB=.35, LGB=.20; fallback GLM/LGB=.5/.5. V3/V5.1 B2/B3 average probability rồi meta mới logit; các nhánh còn lại average margin. Rank percentile nằm trong 0–1 nhưng không là fraud probability. Seed averaging không tạo các sample độc lập; fold averaging khác full refit. B benchmark là GM80/V5.1_20 trên logit, không phải V1. Bất biến AUC qua phép tăng đơn điệu áp dụng một vector cố định, không bảo đảm hai công thức weighted sum tương đương.',
    'Input thật là 699.960×10 OOF margins và 299.984×10 test, cùng thứ tự members. Fit mean/std trên meta-train, weights không âm và tổng một. SLSQP có maxiter=200, ftol=1e-8, BCE+L2 weights 1e-4; còn fit a trong [.1,10], b trong [−10,0]. Hàm chỉ trả w; blend tính u=S@w rồi average test score qua năm folds. Platt cuối là fit riêng. Mean weights không là feature importance và không đủ tái lập predictor nếu thiếu mean/std/weights từng fold. Base OOF không tự làm meta-bank reuse thành outer-nested toàn pipeline. V5.1 áp meta từ OOF V3 sang test full refit; chưa có OOF policy riêng để xác nhận phép chuyển này.',
    'Platt nhận một score ensemble, không mười cột base. Source fit logistic C=10, max_iter=1000 trên score OOF và y; p=sigmoid(a_cal u+b_cal). Fit xong mới assert slope dương, không constrain nó dương trong cal.fit. Slope dương giữ ranking toán học; AUC không tự tăng, nhưng thang probability ảnh hưởng threshold và blend khác. Log loss/Brier chấm lại OOF đã dùng fit mapping chưa là đánh giá heldout calibration. Hệ số V3 ghi 2.2387013215821976 và −6.475622240279092; không gán chúng thành hệ số đã xác minh riêng run V5.1. Không suy mọi intermediate từ mean weights khi thiếu các bộ chuẩn hóa theo fold.',
    'Logistic stacking dùng cùng class logistic nhưng input là K cột OOF standardized; khác GLM raw-feature và Platt một cột. Học β,b không buộc β dương hoặc tổng một; L2 hạn chế độ lớn. Script so C=.01/.05/.20 ở full pool và .05/.20 sau pruning, max_iter=1000. Prediction dùng decision_function thật. Normalized β để báo cáo không được thay predictor vì còn scale/intercept. Hệ số âm có thể bù phần trùng giữa các cột, không tự chứng minh model đảo nhãn. Các cột tương quan và nhiều lần thử C cần validation phù hợp. V3 research đã thử, final chọn simplex; V5.1 không có tầng lr_stdlogit bắt buộc.',
    'Selector nhìn OOF/y để chọn rule hoặc member, nên vẫn nằm trong quá trình học. Hygiene dùng drift/spread test không nhãn, không phải test AUC. Hill climbing greedy có max_steps=100, tol=1e-7; LOO bỏ model rồi refit meta, chấp nhận delta≥−3e-6. V1 bootstrap 500 lần, gate lower>0 và tail fraction<.05. V3 bootstrap 1.000 lần trên predictions cố định. Resampling chưa bao phủ hết refit và selection uncertainty. V5.1 dùng max(1,round(1.10×median năm pilot)); đây là heuristic, không là định luật. Median C0=2312 dẫn tới 2543 vòng. Muốn kết luận cải thiện cần outer validation tách khỏi quá trình chọn rule.'
    ]
    sheets=[(name,link,text) for (name,link,old),text in zip(sheets,sheet_texts)]
    assert len(sheets)==11
    lines=['# 20. Tự kiểm tra, bài tính và phiếu ôn nhanh','',
      '**[Kiến thức nền]** Tự trả lời phần câu hỏi trước khi mở đáp án cuối file. Các bài tính dùng đúng dữ liệu đã chạy trong labs; ký hiệu “tự đặt” tách khỏi số lịch sử. Phiếu ôn được soạn ngắn để in từng phiếu khoảng một trang; Markdown không cố định số trang in.', '',
      'Mục lục: [40 câu](#questions) · [10 bài tính](#exercises) · [10 câu thay đổi](#whatif) · [Phiếu ôn](#sheets) · [Đáp án và nguồn](#answers). [Lộ trình](00_START_READING.md), [pipeline](10_pipeline_end_to_end.md).','',
      '<a id="questions"></a>','## 40 câu từ nhớ đến phân tích','']
    for level,start in [('Nhớ',0),('Hiểu',10),('Áp dụng',20),('Phân tích',30)]:
        lines += ['### '+level,'']
        for i in range(start,start+10): lines.append(f'- **Q{i+1:02d} [{Q[i][0]}]** {Q[i][1]}')
        lines.append('')
    lines += ['<a id="exercises"></a>','## 10 bài tính bằng tay','',
              '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** E01–E09 dùng tám dòng toy của các bài01–09; E10 dùng pilot thật có nguồn. Các đáp án đã được code kiểm, không tính nhẩm.','']
    for i,text in enumerate(E,1): lines.append(f'- **E{i:02d}** '+text)
    lines += ['','<a id="whatif"></a>','## 10 câu “thay X bằng Y”','']
    for i,(q,a,link) in enumerate(W,1): lines.append(f'- **W{i:02d} [Kiến thức nền]** '+q)
    lines += ['','<a id="sheets"></a>','## Phiếu ôn theo mô hình/cơ chế','']
    backgrounds=[
      'Logistic cộng các cột design matrix trên margin rồi sigmoid. BCE và AUC trả lời hai câu hỏi khác nhau. Spline giúp mô hình tuyến tính theo hệ số nhưng cong theo raw x; encoder có nhãn cũng phải được fit đúng scope. Tăng max_iter chủ yếu cho solver hội tụ, không trực tiếp thêm capacity như thêm cây.',
      'Boosting cộng cây nhỏ; gradient/Hessian giúp xác định correction theo nhóm. Leaf-wise ưu tiên lá có gain tốt, vẫn chịu giới hạn độ sâu/số lá. Metric AUC không đổi objective binary. Khi so recipe đổi nhiều tham số, không quy gain/loss riêng cho một tham số.',
      'Hessian đo độ cong; min_child_weight không trực tiếp là số dòng. Base margin phải cùng thang logit và đúng ID. Đổi thang baseline dù giữ AUC vẫn có thể đổi gradients và cây. Trong residual learning, trừ baseline khỏi output không tương đương train lại model không baseline.',
      'Cây đối xứng dùng chung điều kiện mỗi tầng nhưng leaf values khác nhau. Categorical processing và Ordered boosting là các lựa chọn cần phân biệt. Một thành viên AUC thấp có thể bổ sung, nhưng correlation thấp chưa đủ chứng minh gain. Variation pilot không chứng minh nguyên nhân private gap.',
      'Histogram gom giá trị vào bin để cộng thống kê và tìm ranh giới nhanh hơn. Nó không đồng nghĩa EBM hoặc một implementation LightGBM. Có thể mất chi tiết ở bên trong bin. Loại một model khỏi một pool không có nghĩa thuật toán đó vô dụng trên mọi dữ liệu.',
      'TE dùng tỷ lệ nhóm có smoothing, rồi có thể logit. Unseen trả prior; tăng alpha kéo về prior mạnh hơn. Prior và counts đều phải loại inner held khi encode train. Spline tạo các basis; số category/knots và scope fit ảnh hưởng design matrix. Smoothing không xóa leakage.',
      'Căn ID và thang trước khi cộng. Probability/logit/rank blend khác nhau; sigmoid không đổi chỗ với mean. Rank score không tự là probability. Averaging seed không tạo sample độc lập; averaging fold khác full refit. Bất biến AUC một vector không bảo đảm các weighted sums tương đương.',
      'Simplex là weights không âm, tổng một; chuẩn hóa căn đơn vị score. Không diễn giải mean weight như phần trăm đóng góp AUC. Cần các bộ mean/std/w từng fold để tái tạo predictor. Base OOF không tự chứng minh meta/selection đã outer-nested độc lập toàn pipeline.',
      'Platt là logistic một cột score. Positive slope giữ ranking toán học, trừ ties/số học; mục tiêu là thang xác suất. Chấm lại dữ liệu fit mapping không là heldout calibration. Thang score CV chuyển sang full refit là giả định cần đánh giá, không tự bảo đảm đúng.',
      'Logistic meta nhận nhiều OOF score, khác GLM nhận feature và Platt nhận một score. Hệ số không buộc dương/tổng một; coefficient âm có thể bù cột tương quan. Hệ số normalized để báo cáo không thay được predictor có intercept/scale thật. Nhiều lần thử C cần validation phù hợp.',
      'Selector dùng nhãn để chọn predictor nên cũng thuộc quá trình học. Greedy không bảo đảm global optimum. LOO model khác bỏ một row. Paired bootstrap giữ cặp prediction cùng dòng nhưng không bao phủ mọi uncertainty do refit/selection. Median×hệ số chốt trước là heuristic, không là định luật.'
    ]
    facts=[
      'V1 dùng C=1,max_iter=500. A3 gọi recipe A1,C=1; A4 C=.5; cả hai có năm seed,lbfgs,max_iter=600,tol=1e-4. A3 còn tạo offset cho B5/B6/C2/D2; A2 với OHE 2D không giữ trong final.',
      'Cây V3 nhận69cột. B2 ba lá/2800vòng; B3 bốn lá/2200vòng. B5/B6 offset bốn lá,lr=.025; V5.1 dùng376vòng. B5 ba seed là subset B6. B2/B3 trả probability; B6 raw residual phải cộng m_apply.',
      'C0 dùng lossguide,ba lá; C2 năm lá,max_depth=0; C1 bị loại. DMatrix apply có base_margin nên output_margin đã gồm nền. Source giới hạn tới best_iteration+1 khi cần. V5.1 C0=2543,C2=844vòng; TASK refit không dùng rank:pairwise.',
      'D1/D2 nhận69features,categorical chuyển string. D1 depth=3,lr=.03,L2=10,random_strength=1.5,ba seed; D2 depth=3,lr=.025,L2=15,năm seed. Full rounds3611/1178. Pool RawFormulaVal đã gồm baseline. one_hot_max_size=16; source không ép boosting_type.',
      'D3 dùng HistGradientBoostingClassifier,max_iter=1500,lr=.03,bốn lá,depth=2,min_samples_leaf=80,L2=5,validation_fraction=.1,patience=50,ba seed; output margin. Có research checkpoint nhưng không trong final10 hoặc V5.1. Toy không chạy sklearn thật.',
      'GLM exact continuous dùng α=50,cột khác30; digit50. Tree int/dec100,exact20,lead2 dùng α=50. V3 degree=3,uniform10knots cho risk/velocity,quantile7knots nhóm khác. V1 spline fit train+test trước CV; V3 fit trong GLM scope. Source không khai báo natural boundary riêng.',
      'V1 average base rồi rank,weights GLM=.45/XGB=.35/LGB=.20; fallback GLM/LGB=.5/.5. B2/B3 average probability rồi meta logit,các nhánh khác average margin. B benchmark là logit blend GM80/V5.1_20,còn A là GM pin gốc.',
      'Ma trận thật là699960×10 OOF và299984×10 test. SLSQP maxiter=200,ftol=1e-8,BCE+L2 weights1e-4;a∈[.1,10],b∈[−10,0]. Hàm trả w,blend lấy S@w,test mean qua5folds. V5.1 giữ OOF V3 và thay test full refit. Mean weights chỉ là metadata V3.',
      'Source calibration dùng C=10,max_iter=1000,fit rồi assert slope>0. V3 coefficient2.2387013215821976,intercept−6.475622240279092. Thiếu hệ số calibration riêng V5.1 đã lưu; không coi V3 coefficient là xác minh riêng run V5.1.',
      'Research grid C=.01/.05/.20 ở full pool,.05/.20 sau pruning;max_iter=1000. Prediction dùng classifier.decision_function; normalized β để báo cáo. Final V3/V5.1 chọn simplex,không thêm lr_stdlogit sau nó.',
      'Hill climbing100steps,tol=1e-7;prune delta≥−3e-6. V1 bootstrap500,gate lower>0,tail fraction<.05; V3 bootstrap1000. V5.1 dùng round(1.10×median năm pilot);C0 median2312→2543vòng. Hygiene test không nhãn không là test AUC.'
    ]
    for i,(name,link,text) in enumerate(sheets,1):
        lines += [f'<a id="sheet{i}"></a>',f'### Phiếu {i}: {name}','',
                  '**[Kiến thức nền]** '+backgrounds[i-1],'',
                  '**[Từ repo]** '+facts[i-1],'',
                  f'**[Từ repo]** Cấu hình và nguồn code chi tiết: [bài tương ứng]({link}); phần cơ chế tổng quát ở đoạn trên và cấu hình cụ thể trong bài được gắn nhãn riêng.','', '---','']
    lines += ['<a id="answers"></a>','## Đáp án và nguồn — chỉ mở sau khi tự làm','', '### Đáp án Q01–Q40','']
    for i,(tag,q,a,source) in enumerate(Q,1): lines += [f'**Q{i:02d} [{tag}]** {a} Nguồn: {source}.','']
    a=NUM['exercise_answers']
    explanations=[
      f"1/(1+exp(−.2))={a['E1']['sigmoid']:.12f}.",
      f"Ban đầu mỗi dòng có softplus(0)=log(2); mean={a['E2']['loss_before']:.12f}. Sau cập nhật lấy từng z,y ở bài01 rồi cộng softplus(z)−yz, chia8={a['E2']['loss_after']:.12f}.",
      f"Σ[(.5−y)x]/8={a['E3']['gradient_w']};Σ(.5−y)/8={a['E3']['gradient_b']};w=0−.4×(−.5)={a['E3']['w1']}.",
      f"p=(0+2×.5)/(1+2)={a['E4']['p']:.12f};logit={a['E4']['z']:.12f};unseen=(0+2×.5)/(0+2)={a['E4']['unseen']}.",
      f"v=−1/(.5+1)={a['E5']['leaf']:.12f};dấuâm làm giảm margin nhóm có g dương.",
      f"Correction={a['E6']['delta']:.12f};z=−1.8+correction={a['E6']['total']:.12f};sigmoid={a['E6']['p1']:.12f}.",
      f"Rankscore=.45×.125+.35×.25+.20×.375={a['E7']['v1_rank']};meanp={a['E7']['mean_p']:.12f};sigmoidmeanlogit={a['E7']['sigmoid_mean_z']:.12f}.",
      f"logit(.1)={a['E8']['raw_logit']:.12f};μ={a['E8']['mu']:.12f};σ={a['E8']['sd']:.12f};(z−μ)/σ={a['E8']['standardized']:.12f}.",
      f".2×S1+.3×S2+.5×S3={a['E9']['score']:.12f}. Các S={fmt(a['E9']['standardized'])}; phép tính dùng giá trị chưa làm tròn trong JSON.",
      'Sắp xếp2159,2173,2312,2515,2750;median2312;×1.10=2543.2;round2543. Nguồn thật:V5.1 rounds_5fold.csv/rounds_full.json.'
    ]
    lines += ['### Lời giải E01–E10','']
    for i,text in enumerate(explanations,1): lines += [f'**E{i:02d} '+('[Từ repo]' if i==10 else '[Kiến thức nền] [Ví dụ minh họa, số tự đặt]')+'** '+text+' Nguồn phép tính: `course_math.all_numbers`, [lesson_numbers.json](evidence/full_course/lesson_numbers.json).','']
    lines += ['### Gợi ý trả lời W01–W10','']
    for i,(q,a,link) in enumerate(W,1): lines += [f'**W{i:02d} [Kiến thức nền]** {a} Xem [bài liên quan]({link}).','']
    write('20_self_test.md','\n'.join(lines))

def glossary_and_sources():
    terms=[
      ('Feature / design matrix','Đặc trưng và ma trận các cột số thực sự đưa vào model; không đồng nghĩa chỉ raw CSV.'),
      ('Margin / logit / sigmoid','Margin là score chưa sigmoid; logit(p)=log(p/(1−p)); sigmoid đổi score về0–1.'),
      ('BCE / log loss','Loss xác suất nhị phân; không đồng nghĩa ROC-AUC.'),
      ('ROC-AUC','Tỷ lệ cặp khác nhãn được xếp đúng, tính nửa điểm khi hòa; không chọn threshold0.5.'),
      ('Gradient / Hessian','Đạo hàm bậc nhất / bậc hai của loss theo margin trong các lab nhị phân.'),
      ('Leaf / split / gain','Lá là nhóm cuối của cây; split chia nhóm; gain là lợi ích giảm objective theo quy tắc thuật toán.'),
      ('Histogram / bin','Gom giá trị thành khoảng rồi cộng thống kê; không phải mô hình EBM.'),
      ('Leaf-wise / symmetric tree','Ưu tiên lá có split tốt / dùng cùng điều kiện tại mọi nhánh của cùng tầng.'),
      ('Offset / base_margin / baseline','Điểm nền cấp vào quá trình học; quy tắc cộng lại khi predict tùy API.'),
      ('Regularization / L1 / L2','Hạn chế độ tự do bằng penalty; L1 theo trị tuyệt đối, L2 theo bình phương hệ số.'),
      ('Cross-fitting / OOF','Mỗi dòng nhận biến đổi hoặc prediction được fit từ một phần khác; phải ghi scope cụ thể.'),
      ('Outer / inner fold','Vòng kiểm định ngoài / các split nội bộ nằm trong phần được phép train của vòng ngoài.'),
      ('Meta-model / stacking','Học từ các score nền; khác base model học từ đặc trưng giao dịch.'),
      ('Simplex / SLSQP','Ràng buộc weights không âm,tổng1 / thuật toán tối ưu có ràng buộc source dùng.'),
      ('Platt calibration','Logistic một input score; không trực tiếp thêm raw feature hoặc tự nâng AUC đơn điệu.'),
      ('Seed averaging / bagging','Trong dự án thường average theo seed; không tự đồng nghĩa bootstrap sampling cổ điển.'),
      ('Fold average / full refit','Mean test qua các fit CV / fit model cuối trên toàn train; hai policies khác nhau.'),
      ('Leakage / selection optimism','Thông tin validation đi vào học / điểm winner có thể lạc quan vì đã chọn theo noise.'),
      ('Paired bootstrap','Resample cùng các chỉ số cho hai predictors; vẫn có điều kiện trên predictions đã có.'),
      ('Ablation / LOO model','Thử bỏ một thành phần để đo marginal effect; ở đây LOO model không bỏ một row.'),
      ('Transductive không nhãn','Dùng phân phối/vocabulary x của cả train+test; phải phân biệt với dùng nhãn test.'),
      ('Serialization / artifact','Lưu đối tượng/model hoặc kết quả trung gian để truy vết; có final CSV chưa đủ tái tạo mọi coefficient.')
    ]
    text=['# 13. Từ điển và nguồn lý thuyết','',
      '**[Kiến thức nền]** Các thuật ngữ được định nghĩa ở lần dùng trong bài; bảng này để tra nhanh. Công thức và lab là diễn giải dạy học, không giả là lần chạy model gốc.', '',
      'Mục lục: [Từ điển](#terms) · [Nguồn](#sources) · [Lưu ý về version](#versions). [Lộ trình](00_START_READING.md), [kiểm chứng](99_full_verification_log.md).','',
      '<a id="terms"></a>','## Từ điển','',table([dict(term=t,definition=d) for t,d in terms],[('term','[Kiến thức nền] Thuật ngữ'),('definition','Nghĩa trong giáo trình')]),'',
      '<a id="sources"></a>','## Nguồn đối chiếu thuật ngữ/API','',
      '**[Kiến thức nền]** Đã mở tài liệu chính thức ngày13/12/2026 để đối chiếu các điểm API dưới đây. Không lấy version website hiện tại làm pin package của một run lịch sử.', '',
      '- [Sklearn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression): logistic classifier và dạng mục tiêu.',
      '- [Sklearn TargetEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html): khác biệt fit_transform/cross-fitting và fit().transform().',
      '- [Sklearn SplineTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html): B-spline basis,knots,include_bias.',
      '- [Sklearn histogram boosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting): họ HGB độc lập và categorical support.',
      '- [LightGBM Features](https://lightgbm.readthedocs.io/en/stable/Features.html): histogram và leaf-wise growth.',
      '- [XGBoost Intercept](https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html): base_margin theo dòng và thang margin.',
      '- [XGBoost Prediction](https://xgboost.readthedocs.io/en/stable/prediction.html): native early-stopping prediction và iteration_range.',
      '- [CatBoost common parameters](https://catboost.ai/docs/en/references/training-parameters/common): SymmetricTree,one_hot_max_size,boosting_type.',
      '- [CatBoost baseline format](https://catboost.ai/docs/en/concepts/input-data_baseline): baseline dùng RawFormulaVal.', '',
      '<a id="versions"></a>','## Giới hạn version và chứng cứ','',
      '**[Từ repo]** Mọi giá trị hyperparameter hoặc điểm lịch sử trong giáo trình lấy từ code/log/manifest của workspace, không từ default website hiện tại. Source có tham số không truyền tường minh; default có thể phụ thuộc package/device. Những phần đó được ghi thiếu pin thay vì tự điền số.', '',
      '**[Từ repo]** Đặc biệt V1 comment nói Natural cubic spline nhưng lời gọi chỉ có SplineTransformer degree3 và linear extrapolation. Các report giải thích quantile-tail cần đọc đúng như lịch sử/giả thuyết; không biến chúng thành bằng chứng constructor V1 đã truyền knots=quantile. V3 truyền rõ uniform/quantile trong fit scope. Nguồn: V1 cell7 dòng74–80; V3 cell10 dòng145–151.', '',
      '**[Từ repo]** Các nguồn gốc có thể đọc offline trong evidence/source_views; source_manifest lưu quan hệ tới notebook/cell gốc. Các file nguồn không được import/train trong lượt dạy học này. [Full verification](99_full_verification_log.md) phân biệt source checks, toy calculations và artifact thật.','']
    write('13_glossary_and_sources.md','\n'.join(text))

def reading_guide():
    text=r'''# Bắt đầu đọc giáo trình mô hình V1 → V3 → V5.1

**[Từ repo]** Đây là phần tiếp tục sau khi người dùng đồng ý đi qua mốc kiểm kê bước1. Đã biên soạn các bước2–5:11bài theo họ mô hình/cơ chế, pipeline, tự kiểm tra, lab nhỏ và log kiểm chứng. Các biến thể cùng thuật toán (A1–A4,B0–B6,C0–C2,D1/D2) được dạy trong bài tương ứng thay vì sao chép lý thuyết thành nhiều file gần giống nhau.

Mục lục: [Lộ trình](#route) · [Quy ước](#labels) · [Chạy lab](#labs) · [Giới hạn](#limits) · [Danh sách file](#files).

<a id="route"></a>
## Lộ trình đọc

| File | Mục tiêu |
| --- | --- |
| [Từ repo] [00_model_inventory.md](00_model_inventory.md) | Kiểm kê đã bàn giao; phân biệt tên phiên bản và final/research. |
| [Từ repo] [01_logistic_glm.md](01_logistic_glm.md) | GLM, logistic loss, gradient, các recipe A1–A4. |
| [Từ repo] [02_lightgbm.md](02_lightgbm.md) | Cây nhỏ, Newton leaf, leaf-wise, B0–B6 và init_score. |
| [Từ repo] [03_xgboost.md](03_xgboost.md) | Hessian, lossguide, C0/C1/C2 và base_margin. |
| [Từ repo] [04_catboost.md](04_catboost.md) | Cây đối xứng, categorical, D1/D2 và Pool baseline. |
| [Từ repo] [05_histgbdt_research.md](05_histgbdt_research.md) | D3 histogram; chỗ tên script dễ làm nhầm EBM. |
| [Từ repo] [06_target_encoding_splines.md](06_target_encoding_splines.md) | Các phép học representation và kiểm scope nhãn. |
| [Từ repo] [07_rank_seed_fold_blends.md](07_rank_seed_fold_blends.md) | Rank/probability/logit và các lớp averaging. |
| [Từ repo] [08_simplex_meta.md](08_simplex_meta.md) | Meta constraints, chuẩn hóa, a/b tạm và weights. |
| [Từ repo] [09_platt_calibration.md](09_platt_calibration.md) | Calibration một cột và vì sao không tự nâng AUC. |
| [Từ repo] [10_pipeline_end_to_end.md](10_pipeline_end_to_end.md) | Ba sơ đồ có shape, một ID test thật và phân tích OOF. |
| [Từ repo] [11_logistic_meta_research.md](11_logistic_meta_research.md) | Phương án logistic stacking đã thử nhưng không chọn final. |
| [Từ repo] [12_selectors_and_rounds.md](12_selectors_and_rounds.md) | Hill climbing,pruning,bootstrap,early stopping/pilot. |
| [Từ repo] [13_glossary_and_sources.md](13_glossary_and_sources.md) | Từ điển và tài liệu chính thức đối chiếu API. |
| [Từ repo] [20_self_test.md](20_self_test.md) | 40câu,bốn mức khó;10bài tính;10what-if;11phiếu ôn;đáp án và nguồn cuối. |
| [Từ repo] [99_full_verification_log.md](99_full_verification_log.md) | Kiểm chứng phần tiếp tục,scope PASS/SKIP và danh sách dữ liệu thiếu. |

**[Kiến thức nền]** Nếu mới học, có thể đọc bài01 rồi06 trước khi đi sang cây. Khi ôn thuyết trình, đọc pipeline và các phiếu cuối bài20, sau đó tự nói lại ba điểm khó nhất: scope OOF/meta, quy tắc cộng offset của ba thư viện, và transfer meta CV→full refit.

<a id="labels"></a>
## Nhãn và cách đọc số

**[Từ repo]** [Từ repo] chỉ điều có trong source/log/artifact kèm locator. [Kiến thức nền] là lý thuyết/cơ chế chung. [Suy luận] là lý do thiết kế có thể có hoặc diễn giải chưa được ablation xác nhận. Cell đánh số từ1,tính cảMarkdown. Các bảng “số tự đặt” không là điểm cuộc thi.

**[Từ repo]** Có tám dòng OOF thật từ fixture đã kiểm ID/nhãn và một ID test699960 được theo tới các prediction đã lưu của V3/V5.1 và final CSV cả ba bản. Chỉ đọc artifact,không tính AUC trên tám dòng hoặc học weights mới từ chúng. Các khoảng thiếu serialized transforms/per-fold meta được đánh dấu, không bù bằng số giả. [Dữ liệu thật](evidence/full_course/real_examples.json).

**[Kiến thức nền]** Các lab toy dùng tám dòng để nhìn gradient,leaf,bins,encoding,standardization và prediction cuối. Optimizer toy là gradient/projected-gradient, không giả thành lbfgs/SLSQP của run gốc; cơ sở cubic hinge cũng không giả là B-spline matrix sklearn. Các phép tính đã chạy và được kiểm bằng code.

<a id="labs"></a>
## Chạy lab trên máy cá nhân

**[Từ repo]** Các lab cơ chế chỉ dùng thư viện chuẩn. Chạy một process mới từ workspace:

```powershell
python -B -X utf8 reports/deep_dive_models/labs/run_lesson_labs.py
python -B -X utf8 reports/deep_dive_models/labs/run_lesson_labs.py --lesson trees
python -B -X utf8 reports/deep_dive_models/labs/lab01_glm_te_splines.py
python -B -X utf8 reports/deep_dive_models/labs/lab02_boosting_histogram.py
python -B -X utf8 reports/deep_dive_models/labs/lab03_symmetric_tree.py
python -B -X utf8 reports/deep_dive_models/labs/lab04_meta_calibration.py
python -B -X utf8 reports/deep_dive_models/labs/lab05_selector.py
```

**[Từ repo]** Script đọc artifact thật cần NumPy/pandas đã có trong Python đi kèm Codex và ba ZIP nguồn gốc. `read_real_examples.py` chỉ đọc,dò ID và lấy lát cắt;không train. Không tự cài package. Lệnh thực đã chạy và thời gian ở full verification. Notebook00 của bước1 đã smoke-test; không chạy lại notebook tham chiếu hoặc Kaggle.

<a id="limits"></a>
## Giới hạn và cách xuất

**[Từ repo]** Không tìm thấy pandoc trên PATH khi kiểm;không tự cài và chưa xuất `GiaoTrinh_Mo_Hinh_V1_V3_V51.docx`. Bản bàn giao là Markdown chỉnh sửa được,các lab và ZIP theo yêu cầu. Không có DOCX chưa render được giả đánh dấu hoàn thành.

**[Từ repo]** Thiếu source legacy E0–E7;thiếu OOF policy full-refit V5.1;thiếu per-fold meta/transforms để tái tạo mọi số từ raw của ID thật. Các điểm số OOF/public là lịch sử có nguồn,không tự biến thành private gain. Không có tuyên bố chắc chắn về hiệu quả nhân quả từng thay đổi hoặc algorithm FULL đã chạy local.

**[Từ repo]** 28file bàn giao bước1,bao gồm README.md,00_model_inventory.md,99_verification_log.md,được giữ nguyên byte như lịch sử. Hãy dùng file bắt đầu đọc này và `99_full_verification_log.md` cho trạng thái mới. Các file mới đều nằm trong reports/deep_dive_models;ZIP mới nằm tại reports/deep_dive_models.zip theo đường dẫn được yêu cầu. Không sửa nguồn gốc,không Kaggle API/CLI/browser/submit.

<a id="files"></a>
## Danh sách đường dẫn tuyệt đối

**[Từ repo]** Danh sách cuối cùng được công cụ đóng gói bổ sung sau kiểm tra nội dung và liên kết. Danh mục bao gồm cả snapshot bước1 và mọi file mới của phần tiếp tục;không gồm cache Python tạm.

<!-- FULL_COURSE_FILE_LIST -->
'''
    write('00_START_READING.md',text)

def main():
    chapter_glm()
    chapter_lightgbm()
    chapter_xgboost()
    chapter_catboost()
    chapter_histgbdt()
    chapter_encoding()
    chapter_blends()
    chapter_simplex()
    chapter_platt()
    chapter_logistic_stack()
    chapter_selectors()
    pipeline()
    self_test()
    glossary_and_sources()
    reading_guide()
    # Các chương tiếp theo được đăng ký ở cuối file sau khi biên soạn.
    print(json.dumps({'written':CREATED},ensure_ascii=False))

if __name__=='__main__': main()

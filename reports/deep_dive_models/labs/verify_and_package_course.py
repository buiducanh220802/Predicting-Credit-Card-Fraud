"""Kiểm chứng giáo trình, chạy lab nhỏ trong process mới và đóng ZIP.

Không ghi đè 28 file bước1 hoặc nguồn gốc. Không train thuật toán FULL.
Phần tính toy chỉ có8dòng (6fit/2apply cho meta), CPU, seed42 cho resample.
"""
from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
import course_math as cm

OUT=Path(__file__).resolve().parents[1]
WORK=OUT.parents[1]
DEST=OUT/'evidence/full_course'
ZIP=OUT.parent/'deep_dive_models.zip'
CHECKS=[]

def check(name,ok,detail=None):
    CHECKS.append(dict(name=name,status='PASS' if bool(ok) else 'FAIL',detail=detail))
    if not ok: raise AssertionError(name+': '+str(detail))

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def links():
    count=0; errors=[]
    for path in OUT.glob('*.md'):
        source=path.read_text(encoding='utf8')
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)',source):
            if target.startswith(('https://','http://','mailto:')): continue
            count+=1; part,_,fragment=target.partition('#')
            destination=path if not part else (Path(part) if Path(part).is_absolute() else path.parent/part)
            destination=destination.resolve()
            if destination==ZIP and not ZIP.exists(): continue # ZIP sẽ tạo sau kiểm nội dung.
            if not destination.exists(): errors.append((path.name,target,'missing file'));continue
            if fragment:
                text=destination.read_text(encoding='utf-8-sig')
                if re.fullmatch('L[0-9]+',fragment):
                    if not 1<=int(fragment[1:])<=len(text.splitlines()): errors.append((path.name,target,'bad line'))
                elif 'id="'+fragment+'"' not in text:
                    # Một số link bài học dùng sN; tất cả đều có anchor tường minh.
                    errors.append((path.name,target,'missing anchor'))
    return count,errors

def numerical_checks():
    n=cm.all_numbers(); stored=json.loads((DEST/'lesson_numbers.json').read_text(encoding='utf8'))
    check('fresh toy numbers equal stored JSON',n==stored)
    eps=1e-6
    f=lambda w:cm.loss([w*x for x in cm.X])
    derivative=(f(eps)-f(-eps))/(2*eps)
    check('logistic gradient independently finite-differenced',abs(derivative-n['glm_encoding']['gradient_w'])<1e-7,derivative)
    check('one logistic step reduces BCE',n['glm_encoding']['loss_after']<n['glm_encoding']['loss_before'])
    check('TE unseen group equals prior',n['glm_encoding']['te_apply'][-1]['p']==.5)
    check('TE own-label mutation assertion executed',n['glm_encoding']['self_label_mutation_invariant'])
    l=n['trees']['first_split']['left']; v=l['value']; G=l['G']; H=l['H']; reg=1.
    Q=lambda u:G*u+.5*(H+reg)*u*u
    check('leaf optimum has zero finite-difference derivative',abs((Q(v+eps)-Q(v-eps))/(2*eps))<1e-7)
    check('best split has maximal saved gain',n['trees']['first_split']['gain']==max(r['gain'] for r in n['trees']['split_candidates']))
    check('three final leaves cover each toy row once',sorted(i for l in n['trees']['final_leaves'] for i in l['ids'])==list(range(8)))
    check('histogram aggregates gradient and Hessian',abs(sum(h['G'] for h in n['trees']['histogram']))<1e-12 and sum(h['H'] for h in n['trees']['histogram'])==2)
    check('symmetric tree has four distinct leaf ids',{r['leaf_id'] for r in n['catboost_symmetry']['rows']}==set(range(4)))
    check('simplex weights feasible',min(n['meta']['simplex']['w'])>=0 and math.isclose(sum(n['meta']['simplex']['w']),1,abs_tol=1e-12))
    check('saved simplex steps do not increase objective',all(r['after']<=r['before']+1e-12 for r in n['meta']['simplex']['history']))
    before=cm.meta(); original=[r.copy() for r in cm.P]
    try:
        cm.P[6]=[.999,.001,.5];cm.P[7]=[.002,.998,.01];after=cm.meta()
        check('apply features cannot change fit normalization',before['mu']==after['mu'] and before['sd']==after['sd'])
        check('apply features cannot change fitted simplex',before['simplex']==after['simplex'])
        check('apply features cannot change fitted Platt or logistic',before['platt']==after['platt'] and before['logistic']==after['logistic'])
    finally:
        cm.P[:]=original
    check('positive Platt keeps all toy ranks',cm.ranks([r['score'] for r in n['meta']['rows']])==cm.ranks([r['calibrated_p'] for r in n['meta']['rows']]))
    row=n['meta']['rank_rows'][0]
    check('probability versus logit average differ',abs(row['mean_p']-row['sigmoid_mean_z'])>.001)
    check('rounds exercise from five real pilots equals2543',n['exercise_answers']['E10']['rounds']==2543)
    check('toy selector has eight finite outputs',len(n['selection']['rows'])==8 and all(math.isfinite(r['selected']) for r in n['selection']['rows']))
    return n

def main():
    started=time.perf_counter()
    protected=json.loads((DEST/'protected_before.json').read_text(encoding='utf8'))
    for filename,h in protected.items(): check('protected unchanged: '+filename,digest(Path(filename))==h)
    # Cache duy nhất do các lab mới tạo; không xóa bất cứ file nguồn có trước.
    for folder in OUT.rglob('__pycache__'):
        assert folder.resolve().is_relative_to(OUT.resolve())
        for file in folder.glob('*.pyc'):
            assert str(file) not in protected
            file.unlink()
        if not any(folder.iterdir()): folder.rmdir()
    old=json.loads((OUT/'evidence/inventory_audit.json').read_text(encoding='utf8'))
    claims=old['claims']
    for c in claims:
        if c['cell1']:
            nb=json.loads(Path(c['file']).read_text(encoding='utf8'))
            source=''.join(nb['cells'][c['cell1']-1]['source'])
        else: source=Path(c['view']).read_text(encoding='utf-8-sig')
        check('source claim: '+c['fact'],c['token'] in source)
    check('at least30 sourced claims',len(claims)>=30)
    n=numerical_checks()
    originals=[]
    for key in ['V1','V3','V51']:
        nb=json.loads(Path(json.loads((OUT/'evidence/source_manifest.json').read_text(encoding='utf8'))['notebooks'][key]['source']).read_text(encoding='utf8'))
        originals.extend(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    originals.extend(p.read_text(encoding='utf-8-sig') for p in (OUT/'evidence/source_views').glob('exp_*.py'))
    lessons=[p for p in sorted(OUT.glob('*.md')) if re.match(r'(0[1-9]|11|12)_',p.name)]
    check('eleven teaching chapters',len(lessons)==11)
    code_blocks=0
    for p in lessons:
        text=p.read_text(encoding='utf8')
        check('13 required sections: '+p.name,all(f'id="s{i}"' in text for i in range(1,14)))
        part=text.split('## 12. ')[1].split('<a id="s13">')[0]
        check('4–6 misconceptions: '+p.name,4<=len(re.findall(r'^- ',part,re.M))<=6)
        for block in re.findall(r'```python\n(.*?)\n```',text,re.S):
            check('verbatim source excerpt: '+p.name,any(block in source for source in originals))
            code_blocks+=1
    st=(OUT/'20_self_test.md').read_text(encoding='utf8')
    for prefix,count in [('Q',40),('E',10),('W',10)]:
        questions=re.findall(r'^- \*\*'+prefix+r'(\d\d)',st,re.M)
        answers=re.findall(r'^\*\*'+prefix+r'(\d\d)',st,re.M)
        check(prefix+' question/answer coverage',questions==answers==[f'{i:02}' for i in range(1,count+1)])
    check('eleven cheat sheets',len(re.findall(r'^### Phiếu ',st,re.M))==11)
    pipe=(OUT/'10_pipeline_end_to_end.md').read_text(encoding='utf8')
    check('three separate Mermaid pipelines',pipe.count('```mermaid')==3)
    check('no unresolved template placeholders',not any('{{' in p.read_text(encoding='utf8') for p in OUT.glob('*.md')))
    for p in (OUT/'labs').glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    check('all lab/build scripts parse',True)
    logs=[]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for p in sorted((OUT/'labs').glob('lab0*.py')):
        tick=time.perf_counter()
        run=subprocess.run([sys.executable,'-B','-X','utf8',str(p)],cwd=WORK,env=env,capture_output=True,text=True,encoding='utf8',timeout=60)
        (DEST/(p.stem+'_stdout.txt')).write_text(run.stdout+run.stderr,encoding='utf8')
        check('fresh CPU process '+p.name,run.returncode==0 and 'PASS:' in run.stdout)
        logs.append(dict(script=p.name,exit=run.returncode,elapsed_seconds=time.perf_counter()-tick))
    real=json.loads((DEST/'real_examples.json').read_text(encoding='utf8'))
    check('eight real OOF rows with verified labels; no AUC fit',real['oof_rows']==8 and real['labels_verified_against_official_csv'] and real['models_fit']==0 and real['auc_recomputed'] is False)
    check('real test trace has ten consistent members',len(real['test_members'])==10 and real['test_id']==699960)
    pandoc=shutil.which('pandoc')
    if pandoc is not None: raise RuntimeError('Pandoc hiện có: cần xuất và render DOCX trước khi bàn giao; chưa đóng gói.')
    result=dict(status='PASS',source_claims_rechecked=len(claims),verbatim_code_blocks=code_blocks,checks=CHECKS,
                actual_full_model_training='NOT_RUN',toy_fit_rows=6,toy_apply_rows=2,toy_raw_rows=8,
                scripts_fresh_cpu=logs,real_trace=real['test_id'],real_oof_rows=8,real_auc_recomputed=False,
                docx=dict(status='SKIP',reason='pandoc not on PATH; no install'),
                available_packages={k:bool(importlib.util.find_spec(k)) for k in ['numpy','pandas','scipy','sklearn','lightgbm','xgboost','catboost']},
                elapsed_seconds_before_packaging=time.perf_counter()-started)
    report_path=OUT/'99_full_verification_log.md'
    def write_report():
        lines=['# 99. Kiểm chứng giáo trình hoàn chỉnh','',
          '**[Từ repo]** Phần tiếp tục ngày13/12/2026. Giữ nguyên log bước1; log này dành cho giáo trình/bài tính mới. PASS chỉ dành phép kiểm đã thực hiện, không chứng nhận thuật toán FULL hoặc validation toàn pipeline không leakage.','',
          'Mục lục: [Nguồn](#sources) · [Bài tính/lab](#labs) · [Nội dung](#content) · [Giới hạn](#limits) · [Tái lập](#commands). [Lộ trình](00_START_READING.md).','',
          '<a id="sources"></a>','## Khẳng định quan trọng và nguồn','',
          f'**[Từ repo]** Đã đọc lại nguồn và đối chiếu {len(claims)} khẳng định trong process kiểm hiện tại; thêm kiểm source excerpt trích nguyên văn. Bộ source/assertions từ bước1 được tái dùng, không chạy lại notebook tham chiếu. Các file đã có và nguồn được bảo vệ bằng SHA trước/sau.','',
          '| STT | [Từ repo] Khẳng định | Nguồn | Kết quả |','| --- | --- | --- | --- |']
        for i,c in enumerate(claims,1):
            locator=f"cell{c['cell1']},dòng{c['cell_line']}" if c['cell1'] else f"dòng{c['cell_line']}"
            view=Path(c['view']).relative_to(OUT).as_posix()
            lines.append(f"| {i} | {c['fact']} | `{Path(c['file']).name}`,{locator}; [bản đọc]({view}#L{c['view_line']}) | PASS source |")
        lines += ['', '<a id="labs"></a>','## Phép tính và lab thực sự đã chạy','',
          '**[Kiến thức nền] [Ví dụ minh họa, số tự đặt]** Logistic gradient được kiểm bằng finite differences; leaf optimum bằng derivative của quadratic; histogram tổng hợp đúng; simplex feasible và các bước lưu không tăng objective; thay feature hai dòng apply không đổi mean/std hoặc các fit meta/calibration; Platt giữ rank. Đây là tính tay được code kiểm, không phải API tests của các thư viện gốc.','',
          '| Lab | Process mới | Thời gian giây |','| --- | --- | --- |']
        for log in logs: lines.append(f"| [Từ repo] {log['script']} | EXIT0 CPU | {log['elapsed_seconds']:.6f} |")
        lines += ['',
          '**[Từ repo]** Script read_real_examples.py đã chạy process riêng, đọc8dòng OOF thật và IDtest699960. Kiểm fixture ID/nhãn từ metadata CSV chính thức, SHA từng array lấy lát cắt, seed mapping và margin/probability đúng code. Không tính AUC trên8dòng,không fit meta trên chúng. [Dữ liệu](evidence/full_course/real_examples.json), [OOF nhỏ](evidence/full_course/smoke_oof_8rows.csv).','',
          '<a id="content"></a>','## Nội dung, liên kết và file','',
          f'**[Từ repo]** {len(CHECKS)} phép kiểm PASS trong JSON [course_verification.json](evidence/full_course/course_verification.json). Có11bài với13mục chuẩn,6bài có thêm đầu vào/simulation;40câu Q,10bài E,10câu W đều có đáp án cuối;11phiếu ôn;3sơ đồ Mermaid có shape;{code_blocks}đoạn Python trích nguyên văn. Link file/anchor được kiểm tự động; các tài liệu web API đã mở ở lượt biên soạn.','',
          '**[Từ repo]** Bộ đóng gói ghi ZIP rồi đọc lại CRC và từng entry so byte/hash với file trên đĩa. Lệnh chỉ trả EXIT0 sau các phép kiểm này; kết quả ZIP cuối được in ở stdout. Không sửa28file bàn giao trước;không sửa raw notebook/CSV/ZIP gốc.','',
          '<a id="limits"></a>','## Phần không chạy hoặc thiếu','',
          '**[Từ repo]** FULL LightGBM/XGBoost/CatBoost/sklearn/SciPy: NOT_RUN. Interpreter có NumPy/pandas cho đọc artifact; toy optimizer dùng thư viện chuẩn,khác lbfgs/SLSQP. Spline cubic hinge của toy không giả là B-spline matrix sklearn. Các điều kiện cây đối xứng toy được đặt sẵn;không tuyên bố đã chạy split search CatBoost.','',
          '**[Từ repo]** DOCX: SKIP vì không tìm thấy pandoc trên PATH;không cài thêm. Không có DOCX render hoặc file DOCX bị bỏ ngỏ.','',
          '**[Từ repo]** ⚠️ KHÔNG TÌM THẤY source legacy E0–E7 đóng gói;OOF riêng policy full-refit V5.1;đủ serialized transforms/coefficients/per-fold meta để tính độc lập tất cả intermediate của một dòng từ raw. Có final CSV và các base prediction đã lưu,không lấp khoảng trống bằng số giả. Không khẳng định private gain hoặc causal gain từng cơ chế.','',
          '<a id="commands"></a>','## Lệnh tái lập','',
          '**[Từ repo]** Các lệnh đã chạy trong process mới,CPU và dưới5phút mỗi lượt. Không dùng Kaggle API/CLI/browser. Không cài package.','',
          '```powershell',
          'python -B -X utf8 reports/deep_dive_models/labs/run_lesson_labs.py',
          f"& '{Path(sys.executable).as_posix()}' -B -X utf8 reports/deep_dive_models/labs/read_real_examples.py",
          'python -B -X utf8 reports/deep_dive_models/labs/build_course.py',
          f"& '{Path(sys.executable).as_posix()}' -B -X utf8 reports/deep_dive_models/labs/verify_and_package_course.py",
          '```','',
          '**[Từ repo]** Hai lỗi công cụ đọc nguồn ở bước1 được lưu nguyên trong log cũ. Phần tiếp tục chỉ ghi PASS khi lệnh hoàn tất; nếu có sửa văn bản hoặc validator, chạy lại builder và verification cho phiên bản đóng gói hiện tại.','']
        report_path.write_text('\n'.join(lines),encoding='utf8')
    write_report()
    audit=DEST/'course_verification.json'
    audit.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    guide=OUT/'00_START_READING.md'
    base=guide.read_text(encoding='utf8').split('<!-- FULL_COURSE_FILE_LIST -->')[0].rstrip()+'\n\n'
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    inventory=['- [Từ repo] ['+p.relative_to(OUT).as_posix()+']('+p.as_posix()+')' for p in files]
    inventory.append('- [Từ repo] [Gói ZIP]('+ZIP.as_posix()+')')
    guide.write_text(base+'<!-- FULL_COURSE_FILE_LIST -->\n'+'\n'.join(inventory)+'\n',encoding='utf8')
    link_count,errors=links(); check('Markdown local links and anchors',not errors,errors)
    result['markdown_local_links_checked']=link_count
    result['total_checks']=len(CHECKS)
    write_report()
    audit.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    # Re-read cấu trúc/hash sau khi đã ghi mọi báo cáo cuối.
    for filename,h in protected.items(): assert digest(Path(filename))==h,filename
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files: z.write(p,arcname='deep_dive_models/'+p.relative_to(OUT).as_posix())
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        expected={'deep_dive_models/'+p.relative_to(OUT).as_posix():p for p in files}
        assert set(z.namelist())==set(expected)
        for name,p in expected.items(): assert hashlib.sha256(z.read(name)).hexdigest()==digest(p),name
    _,errors=links(); assert not errors,errors
    print(json.dumps(dict(status='PASS',checks=len(CHECKS),source_claims=len(claims),chapters=len(lessons),
         local_links=link_count,files_in_zip=len(files),zip=str(ZIP),zip_bytes=ZIP.stat().st_size,
         zip_sha256=digest(ZIP),zip_crc_and_entry_hashes='PASS',docx='SKIP: pandoc not on PATH',
         elapsed_seconds=time.perf_counter()-started),ensure_ascii=False))

if __name__=='__main__': main()

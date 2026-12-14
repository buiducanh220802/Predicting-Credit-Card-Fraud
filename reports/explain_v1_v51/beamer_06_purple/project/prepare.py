"""Prepare the 15-slide kit mapping and source-backed chart data. No model fitting."""
from pathlib import Path
import csv,hashlib,json,re,shutil

PROJECT=Path(__file__).resolve().parent
WORK=PROJECT.parent
PACK=WORK.parent
ROOT=PACK.parents[1]
KIT=PACK/'06_presentation_kit.md'
REFERENCE=Path('C:/Users/ADMIN/Downloads/draft.pdf')
for name in ['data','figures','notes','verification','build']:
    (PROJECT/name).mkdir(exist_ok=True)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


protected_path=PROJECT/'verification/protected_before.json'
if not protected_path.exists():
    old=json.loads((PACK/'_evidence/full/protected_before.json').read_bytes())
    protected={rel:sha(ROOT/rel) for rel in old}
    for p in PACK.rglob('*'):
        if p.is_file() and WORK not in p.parents and p.name!='S6E11_V1_V51_Beamer06_Purple.zip':
            protected[p.relative_to(ROOT).as_posix()]=sha(p)
    protected_path.write_text(json.dumps(protected,ensure_ascii=False,indent=2),encoding='utf-8')

text=KIT.read_text(encoding='utf-8')
rows=[]
for line in text.splitlines():
    if re.match(r'^\| \d+ ·',line):
        cells=[x.strip() for x in line.split('|')[1:-1]]
        nums=re.findall(r'\d+',cells[0])
        rows.append({'slide':int(nums[0]),'seconds':int(nums[1]),'kit_title':cells[1],
            'kit_visual':cells[2],'kit_note_and_sources':cells[3],
            'frame_label':f'kit{int(nums[0]):02d}'})
assert len(rows)==15 and [x['slide'] for x in rows]==list(range(1,16))
shutil.copy2(KIT,PROJECT/'notes/06_presentation_kit.md')
for name in ['weights.csv','folds.csv','cv_public.csv','pilot_rounds.csv','correlation.csv','generated.tex']:
    shutil.copy2(PACK/'latex_slides/data'/name,PROJECT/'data'/name)
for p in (PACK/'figures').glob('*.png'):shutil.copy2(p,PROJECT/'figures'/p.name)
shutil.copy2(PACK/'_evidence/full/facts.json',PROJECT/'data/source_facts.json')
matrix=(PACK/'latex_slides/data/correlation_tikz.tex').read_text(encoding='utf-8')
matrix=matrix.replace('Teal','FJPurple').replace('Navy','FJText').replace('x=.46cm,y=.46cm','x=.50cm,y=.50cm')
matrix=matrix.replace(r'\fontsize{5.5}{6}',r'\fontsize{5}{6}')
(PROJECT/'data/correlation_tikz.tex').write_text(matrix,encoding='utf-8')

mapping={'source_kit':str(KIT),'kit_sha256':sha(KIT),'reference_pdf':str(REFERENCE),
    'reference_sha256':sha(REFERENCE),'source_pages':22,'output_frames':15,
    'cover_policy':'Slide 1 is also the research-question slide required by kit. No extra cover or appendix frames.',
    'slides':rows}
(PROJECT/'kit_mapping.json').write_text(json.dumps(mapping,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# Đối chiếu từng slide với 06_presentation_kit','',
 'Deck có đúng 15 frame. Trang 1 tích hợp câu hỏi nghiên cứu vào bố cục bìa của mẫu.',
 'Các script nói 10/5 phút, 30 câu hỏi và 8 điều tránh khẳng định giữ nguyên trong `notes/06_presentation_kit.md`.','',
 '| Slide | Nhãn frame | Dàn ý gốc | Hình/biểu đồ cần có | Giây dự kiến |',
 '|---|---|---|---|---|']
for r in rows:lines.append(f"| {r['slide']} | `{r['frame_label']}` | {r['kit_title']} | {r['kit_visual']} | {r['seconds']} |")
lines+=['','Các biểu đồ native dùng cùng dữ liệu với PNG trong kit để giữ chữ rõ ở cỡ trình chiếu.',
 'Slide 9 hiển thị cả trọng số và tương quan. Slide 10 có fold AUC cùng OOF/public V1/V3.',
 'Slide 12 có bảng rounds và đường sigmoid. Slide 13 tách OOF/public và để thiếu OOF riêng V5.1.','']
(PROJECT/'KIT_MAPPING.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'frames':15,'kit_sha256':sha(KIT),'reference_sha256':sha(REFERENCE),'training':False}))

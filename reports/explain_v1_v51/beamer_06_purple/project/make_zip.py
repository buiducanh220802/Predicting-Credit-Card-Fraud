"""Validate the supplied kit, rendered PDF and source-backed assets before delivery."""
from pathlib import Path
import csv,hashlib,json,re,shutil,unicodedata,zipfile
from pypdf import PdfReader

PROJECT=Path(__file__).resolve().parent
WORK=PROJECT.parent
PACK=WORK.parent
ROOT=PACK.parents[1]
PDF=PROJECT/'build/main.pdf'
ZIP=PACK/'S6E11_V1_V51_Beamer06_Purple.zip'
FINAL_PDF=WORK/'S6E11_V1_V51_Beamer06_Purple.pdf'
CHECKS=[]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def check(name,ok,detail=None):CHECKS.append({'check':name,'passed':bool(ok),'detail':detail})


def norm(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).casefold()


source=(PROJECT/'main.tex').read_text(encoding='utf-8')
theme=(PROJECT/'theme_purple.tex').read_text(encoding='utf-8')
mapping=json.loads((PROJECT/'kit_mapping.json').read_bytes())
inspection=json.loads((WORK/'verification/pdf_inspection.json').read_bytes())
visual=json.loads((PROJECT/'verification/visual_review.json').read_bytes())
kit=PACK/'06_presentation_kit.md'
kit_text=kit.read_text(encoding='utf-8')
reader=PdfReader(PDF)
texts=[p.extract_text() or '' for p in reader.pages]
check('Kit source and bundled copy unchanged',sha(kit)==mapping['kit_sha256']==sha(PROJECT/'notes/06_presentation_kit.md'))
check('Exactly 15 kit rows, 15 frames, 15 rendered PDF pages',len(mapping['slides'])==15 and
      len(re.findall(r'\\begin\{frame\}',source))==15 and len(reader.pages)==15)
labels=re.findall(r'\\begin\{frame\}\[([^]]*)\]',source)
check('Frame order follows kit01 through kit15',len(labels)==15 and all(f'label=kit{i:02d}' in x for i,x in enumerate(labels,1)))
check('No extra cover or appendix frames','\\appendix' not in source and 'label=kit01' in source)
check('All frames have speaking cues and sources',source.count('\\speak{')==15 and source.count('\\fjsource{')==15)
check('30 Q&A and 8 unsupported-claim items retained',len(re.findall(r'^### Q\d{2}\.',kit_text,re.M))==30 and
      len(re.findall(r'^\| D\d{2} \|',kit_text,re.M))==8)
check('10-minute and 5-minute scripts retained','Kịch bản nói khoảng 10 phút' in kit_text and 'Kịch bản rút gọn khoảng 5 phút' in kit_text)

required={
 1:['Câu hỏi nghiên cứu','Giao dịch','Điểm rủi ro','is_fraud'],
 2:['699960','11689','299984'],
 3:['3/4','0,75','Public','private'],
 4:['V1','V3','V5.1','release V2','NB37'],
 5:['GLM','LightGBM','XGBoost','45%','20%','35%','Rank'],
 6:['60','69','Train fold','Validation','Spline V1','train+test'],
 7:['A3/A4','B5, B6, C2, D2','B2, B3, C0, D1','Mười thành viên'],
 8:['OOF','5-fold','seed 42','Simplex','BCE','bank cố định'],
 9:['Trọng số trung bình','Tương quan OOF Spearman','Weight','A3'],
 10:['0,95089886','0,95107708','0,95069','0,95092','Fold','5/5'],
 11:['OOF V3','Giữ OOF V3','Toàn train','Test mới từ full refit'],
 12:['1,10','C2','844','Platt','sigmoid'],
 13:['0,95123','0,94843','OOF legacy','Chưa có','thiếu header'],
 14:['V4.1','0,95106075','EBM','3/5'],
 15:['Ba kết luận','Một bước kiểm chứng tiếp','đề xuất','outer-held'],
}
for i,phrases in required.items():
    missing=[x for x in phrases if norm(x) not in norm(texts[i-1])]
    check(f'Kit slide {i:02d} required content visible',not missing,missing)
for i,text in enumerate(texts,1):
    check(f'Footer page number {i}/15',re.search(rf'(?<!\d){i}\s*/\s*15(?!\d)',text) is not None)
frames=re.split(r'\\begin\{frame\}',source)[1:]
check('Slide9 includes both native charts','data/weights.csv' in frames[8] and 'data/correlation_tikz.tex' in frames[8])
check('Slide12 includes pilot rounds table and sigmoid curve','844' in frames[11] and '1/(1+exp(-x))' in frames[11])
check('Slide13 leaves V5.1 OOF absent','Chưa có' in frames[12] and 'OOF riêng' in frames[12])

reference=json.loads((WORK/'verification/reference_inspection.json').read_bytes())
w,h=reference['page_sizes'][0]
check('Every page matches reference 16:9 dimensions',all(abs(float(p.mediabox.width)-w)<.01 and abs(float(p.mediabox.height)-h)<.01 for p in reader.pages))
check('Reference purple palette retained',all(x in theme for x in ['662378','33123C','9753A6','F2EBF5']))
check('Matching Latin Modern Sans font embedded',any('LMSans10-Regular' in x for x in inspection['fonts']) and any('LMSans10-Bold' in x for x in inspection['fonts']))
check('No off-page text characters in rendered PDF',all(not p['out_of_page_text'] for p in inspection['pages_detail']))
check('No overfull boxes or missing visible font glyphs',not any('Overfull' in x for x in inspection['compile_warnings']) and
      not any('Missing character' in x and 'nullfont' not in x for x in inspection['compile_warnings']))
check('All 15 pages visually reviewed at current PDF hash',visual['pdf_sha256']==sha(PDF) and visual['reviewed_pages']==list(range(1,16)))
for name,digest in visual['final_page_png_sha256'].items():
    check('Reviewed page image unchanged: '+name,sha(WORK/'verification/rendered'/name)==digest)

facts=json.loads((PROJECT/'data/source_facts.json').read_bytes())
with (PROJECT/'data/weights.csv').open(encoding='utf-8',newline='') as f:weights=list(csv.DictReader(f))
manifest=facts['V3_manifest']
check('Weights backing data match manifest',len(weights)==10 and all(
    x['member']==m.split('_')[0] and abs(float(x['weight_pct'])-100*manifest['mean_weights'][m])<1e-12
    for x,m in zip(weights,manifest['members'])))
with (PROJECT/'data/correlation.csv').open(encoding='utf-8',newline='') as f:corr=list(csv.reader(f))
check('All correlation values match verified full-OOF matrix',len(corr)==11 and all(
    float(corr[i+1][j+1])==facts['V3_OOF_correlation_recomputed'][i][j] for i in range(10) for j in range(10)))
with (PROJECT/'data/folds.csv').open(encoding='utf-8',newline='') as f:folds=list(csv.DictReader(f))
check('Fold chart matches saved V1/V3 AUC',len(folds)==5 and all(float(x['v1'])==a and float(x['v3'])==b
    for x,a,b in zip(folds,facts['V3_summary']['v1_folds'],facts['V3_summary']['win_folds'])))
with (PROJECT/'data/cv_public.csv').open(encoding='utf-8',newline='') as f:results=list(csv.DictReader(f))
check('Public/OOF CSV keeps exact recorded scopes',[float(x['public_lb']) for x in results]==[.95069,.95092,.95123] and results[2]['legacy_oof']=='')
for p in (PROJECT/'figures').glob('*.png'):check('Kit PNG unchanged: '+p.name,sha(p)==sha(PACK/'figures'/p.name))

for text in [source,theme]:
    for target in re.findall(r'\\input\{([^}]+)\}',text):
        p=PROJECT/target
        if not p.suffix:p=p.with_suffix('.tex')
        check('Local TeX input exists: '+target,p.is_file() and p.resolve().is_relative_to(PROJECT.resolve()))
check('No remote inputs or shell escape',not re.search(r'\\(?:write18|input\s*\|)',source+theme))
protected=json.loads((PROJECT/'verification/protected_before.json').read_bytes())
changed=[rel for rel,digest in protected.items() if not (ROOT/rel).is_file() or sha(ROOT/rel)!=digest]
check('Earlier source and delivery files unchanged',not changed,{'protected':len(protected),'changed':changed})
check('User PDF reference unchanged',sha(Path(mapping['reference_pdf']))==mapping['reference_sha256'])

failures=[x for x in CHECKS if not x['passed']]
report={'scope':'Kit compliance, native chart values, 15 rendered PDF pages, visual review, source preservation and ZIP integrity. No model training.',
 'pages':15,'reference_sha256':mapping['reference_sha256'],'kit_sha256':mapping['kit_sha256'],
 'pdf_sha256':sha(PDF),'source_sha256':{p.name:sha(p) for p in [PROJECT/'main.tex',PROJECT/'theme_purple.tex']},
 'checks':CHECKS,'passed':len(CHECKS)-len(failures),'failed':len(failures),
 'compile_note':'XeTeX/PGF emitted numeric nullfont internal warnings. Required visible text and all numbers were checked in the PDF and rendered pages.',
 'compiler_warning_count':len(inspection['compile_warnings']),
 'zip_main_at_root':True,'zip_crc_passed':False,'zip_members_match_sources':False}
report_path=PROJECT/'verification/package_checks.json'
report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
if failures:
    print(json.dumps(failures,ensure_ascii=False,indent=2));raise SystemExit(1)

shutil.copy2(PDF,PROJECT/'slides.pdf')
shutil.copy2(PDF,FINAL_PDF)
base=['main.tex','theme_purple.tex','README.md','SOURCES.md','KIT_MAPPING.md','kit_mapping.json',
      'prepare.py','render_verify.py','make_zip.py','slides.pdf']
files=[PROJECT/x for x in base]
for folder in ['data','figures','notes']:
    files+=sorted(p for p in (PROJECT/folder).rglob('*') if p.is_file())
files+=[PROJECT/'verification/visual_review.json',report_path]


def build():
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(PROJECT).as_posix())


def verify():
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files) and len(set(z.namelist()))==len(files)
        assert {'main.tex','theme_purple.tex','slides.pdf'}<=set(z.namelist())
        for p in files:assert hashlib.sha256(z.read(p.relative_to(PROJECT).as_posix())).hexdigest()==sha(p)


build();verify()
report['zip_crc_passed']=True;report['zip_members_match_sources']=True
report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
build();verify()
print(json.dumps({'pdf':str(FINAL_PDF),'zip':str(ZIP),'pages':15,'files':len(files),'bytes':ZIP.stat().st_size,
 'checks':len(CHECKS),'passed':len(CHECKS),'crc':'PASS','zip_sha256':sha(ZIP)},ensure_ascii=False))

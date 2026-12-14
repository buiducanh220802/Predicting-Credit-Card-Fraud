"""Validate and package an Overleaf project. No model fits and no source rewrites."""
from pathlib import Path
import csv
import hashlib
import json
import re
import time
import zipfile

PROJECT=Path(__file__).resolve().parent
PACK=PROJECT.parent
ROOT=PACK.parents[1]
ZIP=PACK/'S6E11_V1_V51_LaTeX_Slides.zip'
START=time.perf_counter()
CHECKS=[]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(name,ok,details=None):
    CHECKS.append(dict(check=name,passed=bool(ok),details=details))


source=(PROJECT/'main.tex').read_text(encoding='utf-8')
style=(PROJECT/'style.tex').read_text(encoding='utf-8')
before,after=source.split('\\appendix',1)
main_frames=len(re.findall(r'\\begin\{frame\}',before))
appendix_frames=len(re.findall(r'\\begin\{frame\}',after))
check('15 main frames and 7 appendix frames',(main_frames,appendix_frames)==(15,7),[main_frames,appendix_frames])
check('Every frame has speaker notes and sources',source.count('\\speak{')==22,source.count('\\speak{'))
labels=re.findall(r'\\begin\{frame\}\[([^]]*)\]',source)
check('All frames have unique labels',len(labels)==22 and len(set(labels))==22)
receipt=json.loads((PROJECT/'verification/desktop_compile.json').read_bytes())
check('Desktop LaTeX compiler confirms success',receipt.get('kind')=='success',receipt)
check('16:9 and Unicode engine setup','aspectratio=169' in source and '\\usepackage{fontspec}' in style)
check('Portable font fallback','TeX Gyre Heros' in style and 'Arial' in style and 'Latin Modern Sans' in style)
check('Notes hidden for the default slide PDF','\\setbeameroption{hide notes}' in style)

referenced=[]
for text in [source,style]:
    for target in re.findall(r'\\input\{([^}]+)\}',text):
        p=PROJECT/target
        if not p.suffix: p=p.with_suffix('.tex')
        referenced.append(p)
        check('Local TeX input exists: '+target,p.is_file() and p.resolve().is_relative_to(PROJECT.resolve()))
for target in re.findall(r'\]\{(data/[^}]+\.csv)\}',source):
    p=PROJECT/target
    referenced.append(p)
    check('Local chart CSV exists: '+target,p.is_file())
check('No remote inputs or shell execution',not re.search(r'\\(?:write18|input\s*\|)',source+style))

facts=json.loads((PROJECT/'data/source_facts.json').read_bytes())
manifest=json.loads((PROJECT/'data/v3_manifest.json').read_bytes())
with (PROJECT/'data/weights.csv').open(encoding='utf-8',newline='') as f:
    weights=list(csv.DictReader(f))
check('All ten native weight bars match manifest',len(weights)==10 and all(
    row['member']==member.split('_')[0] and abs(float(row['weight_pct'])-100*manifest['mean_weights'][member])<1e-12
    for row,member in zip(weights,manifest['members'])))
check('Weights sum to 100 percent',abs(sum(float(x['weight_pct']) for x in weights)-100)<1e-10)
with (PROJECT/'data/folds.csv').open(encoding='utf-8',newline='') as f:
    folds=list(csv.DictReader(f))
check('Fold chart matches saved V1/V3 scores',len(folds)==5 and all(
    float(x['v1'])==a and float(x['v3'])==b and abs(float(x['delta_ppm'])-(b-a)*1e6)<1e-10
    for x,a,b in zip(folds,facts['V3_summary']['v1_folds'],facts['V3_summary']['win_folds'])))
with (PROJECT/'data/cv_public.csv').open(encoding='utf-8',newline='') as f:
    scores=list(csv.DictReader(f))
check('Public chart values match documented source scores',
      [float(x['public_lb']) for x in scores]==[.95069,.95092,.95123])
check('No fabricated V5.1 policy OOF',scores[2]['legacy_oof']=='' and 'Chưa có riêng' in source)
with (PROJECT/'data/correlation.csv').open(encoding='utf-8',newline='') as f:
    corr=list(csv.reader(f))
check('Native heatmap has ten rows and ten columns',len(corr)==11 and all(len(x)==11 for x in corr))
check('Correlation values match recomputed full-OOF facts',all(
    float(corr[i+1][j+1])==facts['V3_OOF_correlation_recomputed'][i][j] for i in range(10) for j in range(10)))
for p in (PROJECT/'images').glob('*.png'):
    check('Reference PNG unchanged: '+p.name,sha(p)==sha(PACK/'figures'/p.name))

protected=json.loads((PROJECT/'verification/source_snapshot.json').read_bytes())
changed=[rel for rel,digest in protected.items() if not (ROOT/rel).is_file() or sha(ROOT/rel)!=digest]
check('All preexisting sources and original report ZIP unchanged',not changed,{'protected':len(protected),'changed':changed})
check('Every source ID has a documented locator',all('S'+f'{i:02}' in (PROJECT/'SOURCES.md').read_text(encoding='utf-8') for i in range(1,13)))

base_names=['main.tex','style.tex','README.md','SOURCES.md','speaker_notes.md','prepare_data.py','make_zip.py']
files=[PROJECT/name for name in base_names]
files+=sorted(p for p in (PROJECT/'data').glob('*') if p.is_file())
files+=sorted(p for p in (PROJECT/'images').glob('*.png'))
files+=[PROJECT/'verification/desktop_compile.json',PROJECT/'verification/package_checks.json']
check('All required delivery files exist',all(p.is_file() for p in files if p.name!='package_checks.json'))
failure=[x for x in CHECKS if not x['passed']]
report=dict(scope='LaTeX source, chart-data, source-integrity and ZIP checks. No model training.',
    main_frames=main_frames,appendix_frames=appendix_frames,compiler='Codex desktop XeTeX/Tectonic compiler',
    compiler_success=receipt.get('kind')=='success',
    visual_review='Compiler confirms success. Tool does not export a PDF, so pixel-level slide rendering was not available in this step.',
    pdf_in_zip=False,original_sources_unchanged=not changed,checks=CHECKS,passed=len(CHECKS)-len(failure),failed=len(failure),
    zip_main_at_root=True,zip_crc_passed=False,zip_members_match_sources=False,
    payload_sha256={p.relative_to(PROJECT).as_posix():sha(p) for p in files if p.name!='package_checks.json'},
    elapsed_seconds=time.perf_counter()-START)
receipt_path=PROJECT/'verification/package_checks.json'
receipt_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
if failure:
    print(json.dumps(failure,ensure_ascii=False,indent=2))
    raise SystemExit(1)


def build():
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            z.write(p,p.relative_to(PROJECT).as_posix())


def verify():
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files) and 'main.tex' in z.namelist()
        for p in files:
            assert hashlib.sha256(z.read(p.relative_to(PROJECT).as_posix())).hexdigest()==sha(p)


build();verify()
report['zip_crc_passed']=True
report['zip_members_match_sources']=True
receipt_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
build();verify()
print(json.dumps({'zip':str(ZIP),'bytes':ZIP.stat().st_size,'files':len(files),'checks':len(CHECKS),
                  'passed':len(CHECKS),'compiler':'success','crc':'PASS','sha256':sha(ZIP)},ensure_ascii=False))

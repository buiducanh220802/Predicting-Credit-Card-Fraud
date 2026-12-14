"""Validate template fidelity, source evidence and self-contained Overleaf ZIP."""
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
ARCHIVE=PACK/'S6E11_V1_V51_FJCAI2027_Report.zip'
START=time.perf_counter()
CHECKS=[]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name,ok,detail=None):
    CHECKS.append(dict(check=name,passed=bool(ok),detail=detail))


provenance=json.loads((PROJECT/'verification/template_provenance.json').read_bytes())
receipt=json.loads((PROJECT/'verification/desktop_compile.json').read_bytes())
main=(PROJECT/'main.tex').read_text(encoding='utf-8')
preamble=(PROJECT/'preamble.tex').read_text(encoding='utf-8')
template=(PROJECT/'template_original/FJCAI2027_Template_LaTeX.tex').read_text(encoding='utf-8')
sections=sorted((PROJECT/'sections').glob('*.tex'))
body=main+'\n'+'\n'.join(p.read_text(encoding='utf-8') for p in sections)
bib=(PROJECT/'references.tex').read_text(encoding='utf-8')
check('Desktop compiler confirms success',receipt.get('kind')=='success',receipt)
check('Template ZIP matches original fingerprint',sha(ROOT/'FJCAI2027-Template.zip')==
      '6704840815c757a70c051cddeb89cc7b35a41995a8ce40d72d16aa79efae2bfe')
with zipfile.ZipFile(ROOT/'FJCAI2027-Template.zip') as z:
    check('IEEEtran.cls copied without modification',(PROJECT/'IEEEtran.cls').read_bytes()==z.read('IEEEtran.cls'))
    check('Original sample TeX retained without modification',(PROJECT/'template_original/FJCAI2027_Template_LaTeX.tex').read_bytes()==z.read('FJCAI2027_Template_LaTeX.tex'))
check('Original template archive retained',sha(PROJECT/'template_original/FJCAI2027-Template.zip')==sha(ROOT/'FJCAI2027-Template.zip'))

def options(s):
    m=re.search(r'\\documentclass\[([^]]+)\]\{IEEEtran\}',s)
    return [x.strip() for x in m.group(1).split(',')] if m else []

check('Class options exactly match supplied template',options(main)==options(template),options(main))
for key in ['top','bottom','left','right']:
    pattern=rf'\b{key}\s*=\s*([-\d.]+)\s*cm'
    a=re.search(pattern,template);b=re.search(pattern,preamble)
    check('Template margin retained: '+key,a is not None and b is not None and float(a.group(1))==float(b.group(1)))
for key in ['headsep','headheight','footskip','voffset']:
    pattern=rf'\\{key}\s*=\s*([-\d.]+)\s*cm'
    a=re.search(pattern,template);b=re.search(pattern,preamble)
    check('Template dimension retained: '+key,a is not None and b is not None and float(a.group(1))==float(b.group(1)))
check('Title/body size and no-page-number conventions retained',all(x in preamble for x in
      ['\\fontsize{16}{18}','\\fontsize{9}{3.5}','\\vskip4em']) and
      '\\fontsize{9}{10}' in main and '\\pagenumbering{gobble}' in main)
check('Unicode engine and Times-compatible font setup','\\usepackage{fontspec}' in preamble and
      'TeX Gyre Termes' in preamble and 'Times New Roman' in preamble and 'xelatex' in main.lower())
check('No conflicting forced graphic drivers',not re.search(r'\\usepackage\[(?:pdftex|dvips)\]\{graphicx\}',preamble))
check('No template authors or example research copied into report',
      not any(x in body for x in ['Nguyễn Văn A','nguyen\\_van\\_a@abc.xyz','The abstract goes here','ex.jpg']))
check('Author field remains unassigned','\\author{}' in main)

tex_files=[PROJECT/'main.tex',PROJECT/'preamble.tex',PROJECT/'references.tex']+sections+list((PROJECT/'data').glob('*.tex'))
all_tex='\n'.join(p.read_text(encoding='utf-8') for p in tex_files)
for target in sorted(set(re.findall(r'\\input\{([^}]+)\}',all_tex))):
    p=PROJECT/target
    if not p.suffix:p=p.with_suffix('.tex')
    check('Relative TeX input resolves: '+target,p.is_file() and p.resolve().is_relative_to(PROJECT.resolve()))
for target in sorted(set(re.findall(r'\]\{(data/[^}]+\.csv)\}',all_tex))):
    check('Chart CSV resolves: '+target,(PROJECT/target).is_file())
check('No remote input or shell execution',not re.search(r'\\(?:write18|input\s*\|)',all_tex))
cites=set()
for value in re.findall(r'\\cite\{([^}]+)\}',body):cites.update(x.strip() for x in value.split(','))
entries=re.findall(r'\\bibitem\{([^}]+)\}',bib)
check('All citation keys resolve',cites<=set(entries),sorted(cites-set(entries)))
check('All bibliography entries used and unique',set(entries)<=cites and len(entries)==len(set(entries)),len(entries))
labels=re.findall(r'\\label\{([^}]+)\}',body)
refs=re.findall(r'\\ref\{([^}]+)\}',body)
check('Labels unique and cross-references resolve',len(labels)==len(set(labels)) and set(refs)<=set(labels))
check('All evidence classes explicitly separated',all(x in preamble for x in
      ['[Sự thật từ repo]','[Kiến thức nền]','[Suy luận]']) and all(x in body for x in ['\\repo','\\background','\\inference']))

facts=json.loads((PROJECT/'evidence/facts.json').read_bytes())
manifest=json.loads((PROJECT/'evidence/v3_manifest_original.json').read_bytes())
check('Collected facts copied unchanged',sha(PROJECT/'evidence/facts.json')==sha(PACK/'_evidence/full/facts.json'))
with (PROJECT/'data/results.csv').open(encoding='utf-8',newline='') as f:results=list(csv.DictReader(f))
check('OOF/public table data matches canonical evidence',
      float(results[0]['oof'])==facts['V3_summary']['v1_ens_oof_auc'] and
      float(results[1]['oof'])==facts['V3_summary']['final_oof_auc'] and
      [float(x['public']) for x in results]==[.95069,.95092,.95123])
check('Missing V5.1 policy OOF preserved as missing',results[2]['oof']=='' and 'Chưa có riêng' in body)
with (PROJECT/'data/weights.csv').open(encoding='utf-8',newline='') as f:weights=list(csv.DictReader(f))
check('Ten chart weights match manifest',len(weights)==10 and all(
      x['member']==m.split('_')[0] and abs(float(x['weight_pct'])-100*manifest['mean_weights'][m])<1e-12
      for x,m in zip(weights,manifest['members'])))
with (PROJECT/'data/folds.csv').open(encoding='utf-8',newline='') as f:folds=list(csv.DictReader(f))
check('Fold chart matches saved scores',len(folds)==5 and all(float(x['v1'])==a and float(x['v3'])==b
      for x,a,b in zip(folds,facts['V3_summary']['v1_folds'],facts['V3_summary']['win_folds'])))
with (PROJECT/'data/correlation.csv').open(encoding='utf-8',newline='') as f:corr=list(csv.reader(f))
check('Correlation backing data matches full-OOF evidence',len(corr)==11 and all(
      float(corr[i+1][j+1])==facts['V3_OOF_correlation_recomputed'][i][j] for i in range(10) for j in range(10)))
for relative,info in provenance['extracted_sources'].items():
    with zipfile.ZipFile(ROOT/info['archive']) as z:
        payload=z.read(info['member'])
    check('Extracted source unchanged: '+relative,(PROJECT/relative).read_bytes()==payload)
for p in (PROJECT/'figures').glob('*.png'):
    check('Reference PNG unchanged: '+p.name,sha(p)==sha(PACK/'figures'/p.name))

protected=json.loads((PROJECT/'verification/protected_before.json').read_bytes())
changed=[rel for rel,h in protected.items() if not (ROOT/rel).is_file() or sha(ROOT/rel)!=h]
check('All preexisting sources and earlier ZIPs unchanged',not changed,{'files':len(protected),'changed':changed})

roots=['main.tex','IEEEtran.cls','preamble.tex','references.tex','README.md','TEMPLATE_CHANGES.md','SOURCES.md',
       'prepare_report.py','make_zip_report.py']
files=[PROJECT/name for name in roots]
for folder in ['sections','data','figures','evidence','template_original']:
    files+=sorted(p for p in (PROJECT/folder).rglob('*') if p.is_file())
files += [PROJECT/'verification/desktop_compile.json',PROJECT/'verification/template_provenance.json',PROJECT/'verification/package_checks.json']
check('All required package files exist',all(p.is_file() for p in files if p.name!='package_checks.json'))
failures=[x for x in CHECKS if not x['passed']]
report=dict(scope='Template, citation, figure-data, source-preservation and ZIP validation; zero model training',
      compiler_success=receipt.get('kind')=='success',pdf_in_zip=False,
      visual_review='Desktop compiler confirms success. The compile tool does not export PDF, so no pixel-level page rendering is claimed.',
      source_language='Vietnamese',template_class_unchanged=True,template_geometry_unchanged=True,
      source_files_protected=len(protected),earlier_sources_unchanged=not changed,
      checks=CHECKS,passed=len(CHECKS)-len(failures),failed=len(failures),
      zip_main_at_root=True,zip_crc_passed=False,zip_members_match_sources=False,
      compilation_source_sha256={p.relative_to(PROJECT).as_posix():sha(p) for p in tex_files},
      payload_sha256={p.relative_to(PROJECT).as_posix():sha(p) for p in files if p.name!='package_checks.json'},
      elapsed_seconds=time.perf_counter()-START)
report_path=PROJECT/'verification/package_checks.json'
report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
if failures:
    print(json.dumps(failures,ensure_ascii=False,indent=2));raise SystemExit(1)


def build():
    with zipfile.ZipFile(ARCHIVE,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(PROJECT).as_posix())


def verify():
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files) and len(set(z.namelist()))==len(files)
        assert {'main.tex','IEEEtran.cls','preamble.tex'}<=set(z.namelist())
        for p in files:
            assert hashlib.sha256(z.read(p.relative_to(PROJECT).as_posix())).hexdigest()==sha(p)


build();verify()
report['zip_crc_passed']=True;report['zip_members_match_sources']=True
report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
build();verify()
print(json.dumps({'zip':str(ARCHIVE),'files':len(files),'bytes':ARCHIVE.stat().st_size,'checks':len(CHECKS),
      'passed':len(CHECKS),'compile':'success','crc':'PASS','sha256':sha(ARCHIVE)},ensure_ascii=False))

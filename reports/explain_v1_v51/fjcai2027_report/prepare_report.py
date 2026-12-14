"""Copy the supplied template and verified report evidence without training or source edits."""
from pathlib import Path,PurePosixPath
import csv
import hashlib
import json
import shutil
import zipfile

PROJECT=Path(__file__).resolve().parent
PACK=PROJECT.parent
ROOT=PACK.parents[1]
TEMPLATE=ROOT/'FJCAI2027-Template.zip'
for name in ['sections','data','figures','evidence','evidence/notebooks','evidence/refit','evidence/screens','evidence/reports','template_original','verification']:
    (PROJECT/name).mkdir(exist_ok=True,parents=True)


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


snapshot=PROJECT/'verification/protected_before.json'
if not snapshot.exists():
    protected=json.loads((PACK/'_evidence/full/protected_before.json').read_bytes())
    protected={rel:sha(ROOT/rel) for rel in protected}
    for p in PACK.rglob('*'):
        if p.is_file() and PROJECT not in p.parents and p.name!='S6E11_V1_V51_FJCAI2027_Report.zip':
            protected[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in [ROOT/'reports/explain_v1_v51.zip',TEMPLATE]:
        if p.exists(): protected[p.relative_to(ROOT).as_posix()]=sha(p)
    snapshot.write_text(json.dumps(protected,ensure_ascii=False,indent=2),encoding='utf-8')

with zipfile.ZipFile(TEMPLATE) as z:
    for name in ['IEEEtran.cls','FJCAI2027_Template_LaTeX.tex']:
        target=PROJECT/name if name=='IEEEtran.cls' else PROJECT/'template_original'/name
        target.write_bytes(z.read(name))
    template_hashes={name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist() if not name.endswith('/')}
shutil.copy2(TEMPLATE,PROJECT/'template_original/FJCAI2027-Template.zip')

sources=ROOT/'outputs/v3_to_v51_lineage_20261213/sources'
for name in ['V1_Frozen_original.ipynb','V3_Research_archived_as_V2_original.ipynb']:
    shutil.copy2(sources/name,PROJECT/'evidence/notebooks'/name)
shutil.copy2(ROOT/'references/V5_01_Full_Refit.ipynb',PROJECT/'evidence/notebooks/V5_01_Full_Refit.ipynb')
shutil.copy2(ROOT/'version/Submit_V6/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb',PROJECT/'evidence/notebooks/V6_S6E11_EBM_Residual_Digit.ipynb')
for name in ['v3_manifest_original.json','V3_final_ensemble_summary_original.json','V1_README_original.md','V3_README_archived_as_V2_original.md']:
    shutil.copy2(sources/name,PROJECT/'evidence'/name)
for p in [ROOT/'outputs/v3_to_v51_lineage_20261213/lineage_audit.json',PACK/'_evidence/full/facts.json']:
    shutil.copy2(p,PROJECT/'evidence'/p.name)
shutil.copy2(ROOT/'reports/V1_V3_V51_Canonical_Flow_20261213.md',PROJECT/'evidence/canonical_flow.md')
shutil.copy2(ROOT/'outputs/v51_model_analysis_20261212/audit.json',PROJECT/'evidence/test_prediction_audit.json')
for name in ['03_models.md','04_version_by_version.md','05_limitations_and_future.md','08_inconsistencies_and_gaps.md','99_verification_log.md']:
    shutil.copy2(PACK/name,PROJECT/'evidence/reports'/name)

extracted_sources={}
def copy_member(archive,member,target_rel):
    with zipfile.ZipFile(ROOT/archive) as z: payload=z.read(member)
    (PROJECT/target_rel).write_bytes(payload)
    extracted_sources[target_rel]={'archive':archive,'member':member,'sha256':hashlib.sha256(payload).hexdigest()}

for version in ['V4.1','V4.2','V4.3','V4.4']:
    copy_member(f'version/Submit_V4/outputs/{version}.zip',f'full/{version}/{version}_screen.json',f'evidence/screens/{version}_screen.json')
copy_member('version/Submit_V5/Output/V5.1.zip','s6e11_v5/full/refit/refit.json','evidence/refit/refit.json')
copy_member('version/Submit_V5/Output/V5.1.zip','s6e11_v5/full/refit/rounds_5fold.csv','evidence/refit/rounds_5fold.csv')
copy_member('version/Submit_V5/Output/V5.2.zip','s6e11_v5/full/residual/pair_screen.json','evidence/screens/V5.2_pair_screen.json')
copy_member('version/Submit_V6/outputs/v6.zip','s6e11_v6/run_k6_csins/screening.csv','evidence/screens/V6_screening.csv')

facts=json.loads((PACK/'_evidence/full/facts.json').read_bytes())
summary=facts['V3_summary']; manifest=facts['V3_manifest']
with (PROJECT/'data/results.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['version','oof','public'])
    w.writerows([['V1',summary['v1_ens_oof_auc'],.95069],['V3',summary['final_oof_auc'],.95092],['V5.1','',.95123]])
for name in ['weights.csv','folds.csv','pilot_rounds.csv','correlation.csv']:
    shutil.copy2(PACK/'latex_slides/data'/name,PROJECT/'data'/name)

def vn(n): return f'{n:,}'.replace(',',r'\,')
macros={
 'TrainRows':vn(facts['data_profiles']['train.csv']['rows']),
 'TestRows':vn(facts['data_profiles']['test.csv']['rows']),
 'PosRows':vn(facts['data_profiles']['train.csv']['positive_rows']),
 'NegRows':vn(facts['data_profiles']['train.csv']['negative_rows']),
 'PriorPct':f"{100*facts['data_profiles']['train.csv']['positive_fraction']:.4f}".replace('.',','),
 'VOneAUC':f"{summary['v1_ens_oof_auc']:.8f}".replace('.',','),
 'VThreeAUC':f"{summary['final_oof_auc']:.8f}".replace('.',','),
 'AUCdelta':f"{summary['final_oof_auc']-summary['v1_ens_oof_auc']:.8f}".replace('.',','),
 'PublicOne':'0,95069','PublicThree':'0,95092','PublicFive':'0,95123',
}
(PROJECT/'data/macros.tex').write_text('% Generated from verified report evidence.\n'+
    '\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n',encoding='utf-8')
for p in (PACK/'figures').glob('*.png'):
    shutil.copy2(p,PROJECT/'figures'/p.name)
heatmap=(PACK/'latex_slides/data/correlation_tikz.tex').read_text(encoding='utf-8')
(PROJECT/'data/correlation_tikz.tex').write_text(heatmap.replace('Teal','ReportTeal').replace('Navy','black'),encoding='utf-8')

metadata=dict(template_path=str(TEMPLATE),template_sha256=sha(TEMPLATE),template_members=template_hashes,
    class_file_copied_unmodified=True,original_template_tex_copied_unmodified=True,
    scope='Canonical V1/V3/V5.1 report, with failed-branch evidence and technical appendices',
    language='Vietnamese',engine='XeLaTeX',paper='A4',class_options=['9pt','conference','a4paper','compsocconf'],
    layout_from_template=dict(top_cm=2.7,bottom_cm=5.4,left_cm=2.72,right_cm=2.85,
       headsep_cm=.7,headheight_cm=1,footskip_cm=1,voffset_cm=-.74),
    no_model_training=True,extracted_sources=extracted_sources)
(PROJECT/'verification/template_provenance.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'project':str(PROJECT),'template_sha256':sha(TEMPLATE),'class_unmodified':True,'training':False}))

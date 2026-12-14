"""Đọc tám OOF thật và một ID test thật để dạy cách đọc artifact.

Không train hoặc fit meta; không tính AUC trên tám dòng; không chọn mô hình.
Chỉ dùng NumPy/pandas sẵn có. CSV ID/nhãn chính thức chỉ để kiểm fixture và
ánh xạ vị trí array: không đưa các dòng ngoài fixture vào một phép fit nào.
"""
from pathlib import Path
import hashlib
import io
import json
import time
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/deep_dive_models/evidence/full_course'
RESEARCH=Path('C:/Users/ADMIN/Downloads/research_v3.zip')
RELEASE=Path('C:/Users/ADMIN/Downloads/S6E11_Three_Submitted_Solutions_Archive.zip')
V51=ROOT/'version/Submit_V5/Output/V5.1.zip'

def z(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p)-np.log1p(-p)

def token(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()[:24]

def main():
    started=time.perf_counter(); OUT.mkdir(exist_ok=True)
    fixture=pd.read_csv(ROOT/'smoke_inputs/train.csv',nrows=4096)
    selected=pd.concat([fixture[fixture.is_fraud==0].head(4),fixture[fixture.is_fraud==1].head(4)]).sort_values('id')
    assert len(selected)==8 and selected.id.is_unique
    official=pd.read_csv(ROOT/'data/train.csv',usecols=['id','is_fraud'])
    assert official.id.is_unique
    positions=pd.Series(np.arange(len(official)),index=official.id).loc[selected.id].to_numpy()
    assert np.array_equal(official.iloc[positions].is_fraud.to_numpy(),selected.is_fraud.to_numpy())
    sample=pd.read_csv(ROOT/'data/sample_submission.csv',usecols=['id'])
    test=pd.read_csv(ROOT/'smoke_inputs/test.csv',nrows=1)
    test_id=int(test.id.iloc[0]); index=int(np.flatnonzero(sample.id.to_numpy()==test_id)[0])
    assert index==0
    result={'kind':'Từ repo: artifact thật, không tái huấn luyện','oof_rows':8,'test_id':test_id,'test_array_position':index,
            'raw_test':test.iloc[0].to_dict(),'train_array_positions':positions.tolist(),'selected_train_ids':selected.id.tolist(),
            'labels_verified_against_official_csv':True,'auc_recomputed':False,'models_fit':0,'test_members':{}}
    oof=pd.DataFrame({'id':selected.id.to_numpy(),'is_fraud':selected.is_fraud.to_numpy()})
    with zipfile.ZipFile(RESEARCH) as source:
        manifest=json.loads(source.read('research_v3/checkpoints/v3_final_artifacts/v3_manifest.json'))
        summary=json.loads(source.read('research_v3/final_ensemble_summary.json'))
        members=manifest['members']; result['members']=members
        for member in members:
            arrays={}
            for split in ['oof','test']:
                raw=source.read('research_v3/checkpoints/v3_final_artifacts/'+member+'_'+split+'.npy')
                assert hashlib.sha256(raw).hexdigest()==manifest['files'][member+'_'+split+'.npy']['sha256']
                a=np.load(io.BytesIO(raw),allow_pickle=False)
                arrays[split]=a[positions].astype(float) if split=='oof' else float(a[index])
            short=member.split('_')[0]; prob=short in ['B2','B3']
            oof[short]=arrays['oof']
            result['test_members'][short]={'V3_raw':arrays['test'],'V3_margin':float(z(arrays['test'])) if prob else arrays['test'],
                                           'stored_scale':'probability' if prob else 'margin'}
        ref=pd.read_csv(io.BytesIO(source.read('research_v3/submission_v3.csv')),nrows=512,float_precision='round_trip')
        assert ref.id.iloc[index]==test_id
        result['final_V3']=float(ref.is_fraud.iloc[index])
        result['recorded_V3_platt']={'a':summary['platt_coef'],'b':summary['platt_intercept']}
        result['V3_score_recovered_from_final_probability']=(float(np.log(result['final_V3'])-np.log1p(-result['final_V3']))-summary['platt_intercept'])/summary['platt_coef']
    with zipfile.ZipFile(RELEASE) as source:
        ref=pd.read_csv(io.BytesIO(source.read('final_release/V1/submission.csv')),nrows=512,float_precision='round_trip')
        assert ref.id.iloc[index]==test_id
        result['final_V1_rank_score']=float(ref.is_fraud.iloc[index])
        result['V1_base_arrays_present']=any('/V1/' in p and p.endswith(('.npy','.npz')) for p in source.namelist())
    with zipfile.ZipFile(V51) as source:
        rounds=json.loads(source.read('s6e11_v5/full/refit/rounds_full.json')); result['V51_rounds']=rounds
        seed_rows={}
        for seed in [7,42,101,777,2026]:
            name=next(p for p in source.namelist() if p.endswith('refit100_seed_'+token([seed,rounds])+'.npz'))
            with np.load(io.BytesIO(source.read(name)),allow_pickle=False) as f:
                seed_rows[seed]={k:float(f[k][index]) for k in f.files}
        for member in members:
            short=member.split('_')[0]
            if short in ['A3','B5']: continue
            values=[seed_rows[s][short] for s in [7,42,101,777,2026] if short in seed_rows[s]]
            result['test_members'][short]['V51_raw']=float(np.mean(values))
        result['test_members']['B5']['V51_raw']=float(np.mean([seed_rows[s]['B6'] for s in [7,42,2026]]))
        full_margins=[]
        for name in source.namelist():
            if '/glm_margin_' not in name: continue
            with np.load(io.BytesIO(source.read(name)),allow_pickle=False) as f:
                if f['train'].shape==(699960,) and f['apply'].shape==(299984,):
                    full_margins.append((name,float(f['apply'][index])))
        assert len(full_margins)==1
        result['test_members']['A3']['V51_raw']=full_margins[0][1]
        result['V51_A3_full_margin_cache']=full_margins[0][0]
        ref=pd.read_csv(io.BytesIO(source.read('s6e11_v5/full/refit/submission_v5_full_refit.csv')),nrows=512,float_precision='round_trip')
        assert ref.id.iloc[index]==test_id
        result['final_V51']=float(ref.is_fraud.iloc[index])
        result['V51_meta_parameters_saved']=False
    for short,values in result['test_members'].items():
        values['V51_margin']=float(z(values['V51_raw'])) if short in ['B2','B3'] else values['V51_raw']
        assert all(np.isfinite(v) for k,v in values.items() if isinstance(v,float))
    result['amount_key_example']={'rounded_cents':int(round(float(test.amount_usd.iloc[0])*100)),
                                  'integer':int(test.amount_usd.iloc[0]),'decimal_cents':int(round(float(test.amount_usd.iloc[0])*100))%100}
    result['oof_records']=oof.to_dict('records')
    result['elapsed_seconds']=time.perf_counter()-started
    oof.to_csv(OUT/'smoke_oof_8rows.csv',index=False)
    pd.DataFrame([dict(member=k,**v) for k,v in result['test_members'].items()]).to_csv(OUT/'smoke_test_member_trace.csv',index=False)
    (OUT/'real_examples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'status':'PASS','rows':8,'models_fit':0,'auc_recomputed':False,'test_id':test_id,
                      'final_V1':result['final_V1_rank_score'],'final_V3':result['final_V3'],'final_V51':result['final_V51'],
                      'elapsed_seconds':result['elapsed_seconds']},ensure_ascii=False))

if __name__=='__main__': main()

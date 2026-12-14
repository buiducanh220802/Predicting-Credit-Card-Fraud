# ===== V51 | notebook cell 4 (index 3) =====
TASK = 'refit'
BUILD = '7b84890de8afc4ba9355'
from pathlib import Path
import gc, hashlib, io, itertools, json, os, tempfile, zipfile, warnings
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from threadpoolctl import threadpool_limits

INPUT = Path(os.getenv("V5_INPUT", "/kaggle/input"))
WORK = Path(os.getenv("V5_WORK", "/kaggle/working"))
SMOKE = os.getenv("V5_SMOKE", "0") == "1"  # True để thử luồng trên mẫu nhỏ
DATA_DIR = os.getenv("V5_DATA", "")          # tùy chọn: thư mục chứa 3 CSV
ARCHIVE = os.getenv("V5_ARCHIVE", "")       # research_v3.zip hoặc thư mục giải nén
EXT_CSV = os.getenv("V5_EXTERNAL", "")      # CSV gốc của Udit Jain
ALLOW_EXTERNAL = os.getenv("V5_ALLOW_EXTERNAL", "1") == "1"
USE_GPU = os.getenv("V5_GPU", "0") == "1"   # bật khi Kaggle đã cấp CUDA
THREADS = min(4, os.cpu_count() or 1)
SEEDS = (42,) if SMOKE else (7, 42, 101, 777, 2026)
SMALL_SEEDS = (42,) if SMOKE else (7, 42, 2026)
CONFIG = {"QUICK_RUN": SMOKE, "N_JOBS": THREADS}
SPLIT = 137 if TASK == "confirm" else 42
ROOT = WORK / "s6e11_v5" / ("smoke" if SMOKE else "full")
OUT = ROOT / TASK
OUT.mkdir(parents=True, exist_ok=True)
BLAS_LIMIT = threadpool_limits(limits=THREADS, user_api="blas")
SHORT = ["A3","A4","B2","B3","B5","B6","C0","C2","D1","D2"]

# ===== V51 | notebook cell 6 (index 5) =====
CONTINUOUS_COLS = (
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
)

SKEWED_COLS = ("amount_usd", "account_balance_usd", "hours_since_last_txn")

LINEAR_COLS = ("velocity_score", "merchant_risk_score", "distance_from_home_km")

CATEGORICAL_COLS = ("merchant_category", "card_type", "auth_method", "channel", "device_type")

BOOLEAN_COLS = (
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
)

COUNT_COLS = (
    "cvv_retry_count", "txn_count_last_24h", "customer_age",
    "card_age_months", "prior_disputes", "day_of_week", "time_of_day_hour",
)

NUM_DECIMALS = {
    "amount_usd": 2, "hours_since_last_txn": 2, "distance_from_home_km": 2,
    "account_balance_usd": 2, "velocity_score": 1, "merchant_risk_score": 1,
    "txn_count_last_24h": 0, "card_age_months": 0, "customer_age": 0,
    "cvv_retry_count": 0, "time_of_day_hour": 0, "day_of_week": 0, "prior_disputes": 0,
}

FOUR_SKEWED_2DEC = ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km")

THREE_BIN_FREQ_COLS = ("amount_usd", "account_balance_usd", "distance_from_home_km")

def fit_simplex_logit_weights(Z: np.ndarray, y_part: np.ndarray) -> np.ndarray:
    '''Convex simplex weights over standardized logits minimizing BCE + tiny L2 (exact grad).'''
    k = Z.shape[1]
    n = float(len(y_part))
    mu = Z.mean(axis=0)
    sd = np.maximum(Z.std(axis=0), 1e-6)
    Zs = np.ascontiguousarray((Z - mu) / sd, dtype=np.float64)

    def loss_and_grad(params):
        w = params[:k]
        a, b = params[k], params[k + 1]
        u = Zs @ w
        logits = a * u + b
        loss = float(np.mean(np.logaddexp(0.0, logits) - y_part * logits) + 1e-4 * np.sum(w ** 2))
        diff = (expit(logits) - y_part) / n
        g_w = a * (Zs.T @ diff) + 2e-4 * w
        return loss, np.concatenate([g_w, [float(u @ diff), float(np.sum(diff))]])

    x0 = np.concatenate([np.full(k, 1.0 / k), [1.5, float(logit(np.clip(y_part.mean(), 1e-4, 1.0 - 1e-4)))]])
    bounds = [(0.0, 1.0)] * k + [(0.1, 10.0), (-10.0, 0.0)]
    cons = {"type": "eq", "fun": lambda p: np.sum(p[:k]) - 1.0, "jac": lambda p: np.concatenate([np.ones(k), [0.0, 0.0]])}
    res = minimize(loss_and_grad, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-8})
    if not res.success or not np.isfinite(res.x).all():
        raise RuntimeError("Simplex chưa hội tụ: "+str(res.message))
    w = np.maximum(res.x[:k], 0.0)
    return w / np.sum(w)

def one(paths, item):
    paths = sorted(set(paths))
    if len(paths) != 1:
        raise ValueError(f"{item}: cần một nguồn; tìm thấy {paths}. Đặt đường dẫn ở cell cấu hình.")
    return paths[0]

def atomic(path, save):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        with tmp.open("wb") as file:
            save(file)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def dump(path, obj):
    atomic(path, lambda f: f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2).encode()))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()

def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:24]

def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()

def cached(name, token, calculate):
    p = CACHE / (name + "_" + key(token) + ".npz")
    if not p.exists():
        result = calculate()
        atomic(p, lambda f: np.savez(f, **result))
    with np.load(p, allow_pickle=False) as f:
        return dict(f)

def strat_take(rows, size, seed):
    if len(rows) <= size:
        return rows
    taken, _ = train_test_split(rows, train_size=size, stratify=y_all[rows], random_state=seed)
    return np.sort(taken)

def inner_splits(rows, count, seed):
    return StratifiedKFold(count, shuffle=True, random_state=seed).split(rows, y_all[rows])

def set_data():
    global raw_df, train_ids, test_ids, y_all, n_train, n_test, TE_IDX, FOLDS, fid, CACHE, DATA_TAG, DATA, PKG
    DATA = Path(DATA_DIR) if DATA_DIR else one([p.parent for p in INPUT.rglob("sample_submission.csv")
        if (p.parent/"train.csv").is_file() and (p.parent/"test.csv").is_file()
        and "merchant_risk_score" in pd.read_csv(p.parent/"train.csv", nrows=0)], "CSV cuộc thi")
    train, test, sample = [pd.read_csv(DATA / n) for n in ("train.csv","test.csv","sample_submission.csv")]
    assert list(sample.columns)==["id","is_fraud"] and sample.id.equals(test.id)
    assert train.id.is_unique and test.id.is_unique and not train.id.isin(test.id).any()
    assert set(train.is_fraud.unique())=={0,1}
    cols = test.columns.drop("id").tolist()
    assert set(cols)==set(CONTINUOUS_COLS+CATEGORICAL_COLS+BOOLEAN_COLS+COUNT_COLS)
    if SMOKE and len(train)>5000:
        tr,_ = train_test_split(np.arange(len(train)),train_size=5000,stratify=train.is_fraud,random_state=913)
        train=train.iloc[np.sort(tr)].reset_index(drop=True)
        test=test.iloc[:400].reset_index(drop=True)
    train_ids=train.id.to_numpy(); test_ids=test.id.to_numpy(); y_all=train.is_fraud.to_numpy(np.int8)
    n_train,n_test=len(train),len(test); TE_IDX=np.arange(n_train,n_train+n_test)
    if not SMOKE:
        assert np.array_equal(train_ids,np.arange(699960)) and np.array_equal(test_ids,np.arange(699960,999944))
    raw_df=pd.concat([train[cols],test[cols]],ignore_index=True)
    for c in cols:
        if c in CATEGORICAL_COLS:
            raw_df[c]=pd.Categorical(raw_df[c].astype(str), categories=sorted(raw_df[c].astype(str).unique()))
        else:
            raw_df[c]=raw_df[c].astype(np.int8 if c in BOOLEAN_COLS else np.float32)
    FOLDS=list(inner_splits(np.arange(n_train),5,SPLIT)); fid=np.full(n_train,-1,np.int8)
    for i,(_,va) in enumerate(FOLDS): fid[va]=i
    DATA_TAG={n:sha(DATA/n) for n in ("train.csv","test.csv","sample_submission.csv")}
    PKG={}
    for pkg in ("numpy","scipy","pandas","scikit-learn","xgboost","lightgbm","catboost","interpret-core"):
        try: PKG[pkg]=version(pkg)
        except PackageNotFoundError: pass
    CACHE=ROOT/"cache"/key([BUILD,DATA_TAG,SPLIT,SMOKE,list(SEEDS),USE_GPU,PKG,arr_sha(train_ids)])
    CACHE.mkdir(parents=True,exist_ok=True)
    print(f"{TASK} | split {SPLIT} | {n_train:,} train / {n_test:,} test | {CACHE.name}")

def archive_file(name, verified=False):
    if ARCHIVE:
        src=Path(ARCHIVE)
    else:
        z=list(INPUT.rglob("research_v3.zip"))
        src=one(z if z else [p.parent for p in INPUT.rglob("v3_manifest.json")],"Checkpoint V3")
    if src.is_dir():
        if name=="submission_v3.csv":
            return one(src.rglob(name),name).read_bytes()
        manifest=one(src.rglob("v3_manifest.json"),"v3_manifest.json")
        data=(manifest.parent/name).read_bytes()
        metadata=json.loads(manifest.read_text())
    else:
        with zipfile.ZipFile(src) as z:
            manifest=one([n for n in z.namelist() if n.endswith("/v3_manifest.json") or n=="v3_manifest.json"],"manifest")
            fn=one([n for n in z.namelist() if Path(n).name==name],name) if name=="submission_v3.csv" else (Path(manifest).parent/name).as_posix()
            data=z.read(fn)
            metadata=json.loads(z.read(manifest))
    if verified and hashlib.sha256(data).hexdigest()!=metadata["files"][name]["sha256"]:
        raise ValueError("Sai SHA-256: "+name)
    return data

def base_frozen():
    manifest=json.loads(archive_file("v3_manifest.json"))
    assert [m.split("_")[0] for m in manifest["members"]]==SHORT
    out={}
    for m in manifest["members"]:
        out[m.split("_")[0]]=tuple(np.load(io.BytesIO(archive_file(m+"_"+part+".npy",True)),allow_pickle=False)
                                   for part in ("oof","test"))
    return out

def matrix(bank, test=False):
    cols=[]
    for m,(o,t) in bank.items():
        a=np.asarray(t if test else o,dtype=np.float64)
        if m in ("B2","B3"): a=logit(np.clip(a,1e-6,1-1e-6))
        assert np.isfinite(a).all()
        cols.append(a)
    return np.column_stack(cols)

def blend(bank):
    Z=matrix(bank); T=matrix(bank,True); out=np.empty(n_train); test=np.zeros(n_test); weights=[]
    for tr,va in FOLDS:
        x=Z[tr]; mu=x.mean(0); sd=np.maximum(x.std(0),1e-6); w=fit_simplex_logit_weights(x,y_all[tr])
        out[va]=((Z[va]-mu)/sd)@w; test+=((T-mu)/sd)@w/len(FOLDS); weights.append(w)
    return out,test,np.stack(weights)

def calibrated(z,t):
    cal=LogisticRegression(C=10.,max_iter=1000).fit(z[:,None],y_all[:n_train])
    assert cal.coef_[0,0]>0
    return cal.predict_proba(t[:,None])[:,1]

def submission(name,p):
    assert len(p)==n_test and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    pd.DataFrame({"id":test_ids,"is_fraud":p}).to_csv(OUT/name,index=False)

def compare(base,z):
    y=y_all[:n_train]
    a=float(roc_auc_score(y,base)); b=float(roc_auc_score(y,z))
    deltas=[float(roc_auc_score(y[v],z[v])-roc_auc_score(y[v],base[v])) for _,v in FOLDS]
    up=int(np.count_nonzero(np.array(deltas)>0))
    return dict(base_auc=a,candidate_auc=b,delta=b-a,fold_deltas=deltas,folds_up=up,passed=bool(b-a>=.00002 and up>=4))

def summary_top(base,z):
    k=int(np.ceil(.15*n_train))
    a=np.zeros(n_train,bool); b=a.copy()
    a[np.lexsort((train_ids,-base))[:k]]=True; b[np.lexsort((train_ids,-z))[:k]]=True
    pos=y_all[:n_train]==1
    return dict(hard_before=int((~a&pos).sum()),rescued=int((~a&b&pos).sum()),newly_missed=int((a&~b&pos).sum()))

def load_base():
    bank=base_frozen() if SPLIT==42 and not SMOKE else refit_bank()
    base=blend(bank)
    if not SMOKE and SPLIT==42 and abs(roc_auc_score(y_all[:n_train],base[0])-.95107708264)>2e-6:
        raise ValueError("OOF đối chứng V3 sai. Kiểm tra ID, dữ liệu và checkpoint.")
    return bank,base

# ===== V51 | notebook cell 8 (index 7) =====
def factorize_codes(values) -> np.ndarray:
    return pd.factorize(values, sort=True)[0].astype(np.int32)

def build_key_bank(df_raw: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    '''Build purely unsupervised int32 key bank across train+test (zero labels touched).'''
    n_rows = len(df_raw)
    keys: dict[tuple[str, str], np.ndarray] = {}

    for col in df_raw.columns:
        if col in CATEGORICAL_COLS:
            keys[("exact", col)] = df_raw[col].cat.codes.to_numpy(dtype=np.int32)
        elif col in BOOLEAN_COLS:
            keys[("exact", col)] = df_raw[col].to_numpy(dtype=np.int32)
        elif col in CONTINUOUS_COLS:
            keys[("exact", col)] = factorize_codes(np.round(df_raw[col].to_numpy(dtype=np.float64), 2))
        else:
            keys[("exact", col)] = factorize_codes(np.rint(df_raw[col].to_numpy(dtype=np.float64)).astype(np.int64))

    for col in CONTINUOUS_COLS:
        d = NUM_DECIMALS[col]
        x = np.round(df_raw[col].to_numpy(dtype=np.float64), 2)
        s_col = pd.Series(x).astype(str)
        spelling = s_col.str.partition(".")
        keys[("int", col)] = factorize_codes(spelling[0])
        keys[("dec", col)] = factorize_codes(spelling[2].replace("", "none"))

        cents = np.rint(x * (10 ** d)).astype(np.int64)
        abs_c = np.abs(cents)
        ip = abs_c // (10 ** d)
        nd = np.where(ip > 0, np.floor(np.log10(np.maximum(ip, 1))).astype(np.int64) + 1, 0)

        keys[("last_dig", col)] = (abs_c % 10).astype(np.int32)
        keys[("first_dec", col)] = ((abs_c // (10 ** max(d - 1, 0))) % 10).astype(np.int32)
        if d >= 2:
            keys[("cent_rem", col)] = (abs_c % 100).astype(np.int32)
            keys[("tens", col)] = factorize_codes(cents // 1000)
            keys[("tenths", col)] = factorize_codes(cents // 10)
        else:
            keys[("cent_rem", col)] = (abs_c % 10).astype(np.int32)
            keys[("tens", col)] = factorize_codes(cents // 100)
            keys[("tenths", col)] = factorize_codes(cents // 10)

        if ip.max() >= 20:
            keys[("lead1", col)] = factorize_codes(nd * 10 + ip // (10 ** np.maximum(nd - 1, 0)))
            keys[("lead2", col)] = factorize_codes(nd * 100 + ip // (10 ** np.maximum(nd - 2, 0)))
            keys[("int_div10", col)] = factorize_codes(ip // 10)

    for col in ("customer_age", "card_age_months"):
        ip = df_raw[col].to_numpy(dtype=np.int64)
        keys[("int_div10", col)] = factorize_codes(ip // 10)

    bitmask = np.zeros(n_rows, dtype=np.int32)
    for b_i, bc in enumerate(BOOLEAN_COLS):
        bitmask |= (df_raw[bc].to_numpy(dtype=np.int32) << b_i)
    keys[("inter", "bool_6bit")] = bitmask

    mc = df_raw["merchant_category"].cat.codes.to_numpy(dtype=np.int32)
    au = df_raw["auth_method"].cat.codes.to_numpy(dtype=np.int32)
    ch = df_raw["channel"].cat.codes.to_numpy(dtype=np.int32)
    cv = np.clip(df_raw["cvv_retry_count"].to_numpy(dtype=np.int32), 0, 5)
    nm = df_raw["is_new_merchant"].to_numpy(dtype=np.int32)
    ipm = df_raw["ip_country_mismatch"].to_numpy(dtype=np.int32)
    for_tx = df_raw["is_foreign_transaction"].to_numpy(dtype=np.int32)
    vpn = df_raw["used_vpn"].to_numpy(dtype=np.int32)
    bill = df_raw["billing_shipping_mismatch"].to_numpy(dtype=np.int32)

    keys[("inter", "cvv_auth")] = factorize_codes(cv * 10 + au)
    keys[("inter", "mc_auth")] = factorize_codes(mc * 10 + au)
    keys[("inter", "mc_newm")] = factorize_codes(mc * 4 + nm)
    keys[("inter", "ip_for")] = factorize_codes(ipm * 2 + for_tx)
    keys[("inter", "chan_vpn")] = factorize_codes(ch * 2 + vpn)
    keys[("inter", "chan_bill")] = factorize_codes(ch * 2 + bill)
    return keys

def get_dot_inner_permutation(length: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(np.arange(length, dtype=np.int8) % 5)

def encode_bayesian_m_estimate(
    codes_all: np.ndarray,
    fit_rows: np.ndarray,
    fit_labels: np.ndarray,
    inner_ids: np.ndarray,
    alpha: float,
) -> np.ndarray:
    '''Vectorized leakage-free Bayesian m-estimate log-odds encoder.'''
    cardinality = int(codes_all.max()) + 1
    result = np.empty(len(codes_all), dtype=np.float32)

    prior = float(fit_labels.mean())
    cnt_all = np.bincount(codes_all[fit_rows], minlength=cardinality)
    pos_all = np.bincount(codes_all[fit_rows], weights=fit_labels, minlength=cardinality)
    rate_all = np.clip((pos_all + alpha * prior) / (cnt_all + alpha), 1e-6, 1.0 - 1e-6)
    result[:] = (np.log(rate_all) - np.log1p(-rate_all))[codes_all].astype(np.float32)

    for inner in np.unique(inner_ids):
        in_mask = inner_ids == inner
        in_rows = fit_rows[in_mask]
        out_labels = fit_labels[~in_mask]
        out_prior = float(out_labels.mean())
        cnt_in = np.bincount(codes_all[in_rows], minlength=cardinality)
        pos_in = np.bincount(codes_all[in_rows], weights=fit_labels[in_mask], minlength=cardinality)
        cnt_out = cnt_all - cnt_in
        pos_out = pos_all - pos_in
        rate_out = np.clip((pos_out + alpha * out_prior) / (cnt_out + alpha), 1e-6, 1.0 - 1e-6)
        result[in_rows] = (np.log(rate_out) - np.log1p(-rate_out))[codes_all[in_rows]].astype(np.float32)
    return result

def build_tree_design_df(fit_rows: np.ndarray, fold: int, seed: int = 42) -> pd.DataFrame:
    '''Build 69-column zero-leakage multi-resolution tree DataFrame fitted strictly on fit_rows.'''
    fit_labels = y_all[fit_rows]
    n_fit = len(fit_rows)
    inner_ids = np.full(n_fit, -1, dtype=np.int8)
    in_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + fold)
    for inner, (_, inner_held) in enumerate(in_skf.split(np.zeros(n_fit), fit_labels)):
        inner_ids[inner_held] = inner

    cols: dict[str, np.ndarray] = {}
    seed_off = (seed % 1000) * 50000
    for i, col in enumerate(CONTINUOUS_COLS):
        cols[f"int_{col}"] = encode_bayesian_m_estimate(KEYS[("int", col)], fit_rows, fit_labels, get_dot_inner_permutation(n_fit, seed_off + 1000 * fold + 10 * i), 100.0)
        cols[f"dec_{col}"] = encode_bayesian_m_estimate(KEYS[("dec", col)], fit_rows, fit_labels, get_dot_inner_permutation(n_fit, seed_off + 1000 * fold + 10 * i + 1), 100.0)

    for col in raw_df.columns:
        cols[f"exact_{col}"] = encode_bayesian_m_estimate(KEYS[("exact", col)], fit_rows, fit_labels, inner_ids, 20.0)

    mc_codes = raw_df["merchant_category"].cat.codes.to_numpy(dtype=np.int32)
    mc_card = int(mc_codes.max()) + 1
    fit_mc = mc_codes[fit_rows]

    mrs_all = raw_df["merchant_risk_score"].to_numpy(dtype=np.float32)
    cnt_mc = np.bincount(fit_mc, minlength=mc_card).astype(np.float64)
    s_mrs = np.bincount(fit_mc, weights=mrs_all[fit_rows], minlength=mc_card)
    mean_mrs = np.where(cnt_mc > 0, s_mrs / np.maximum(cnt_mc, 1.0), float(mrs_all[fit_rows].mean()))
    cols["mrs_rel_mc"] = (mrs_all - mean_mrs[mc_codes]).astype(np.float32)

    amt_all = raw_df["amount_usd"].to_numpy(dtype=np.float32)
    fit_amt = amt_all[fit_rows]
    g_med = float(np.median(fit_amt))
    med_amt = np.array([float(np.median(fit_amt[fit_mc == c])) if (fit_mc == c).any() else g_med for c in range(mc_card)], dtype=np.float64)
    cols["amt_rel_mc"] = (amt_all / (med_amt[mc_codes] + 1.0)).astype(np.float32)

    qs = np.linspace(0.0, 1.0, 21)[1:-1]
    for col in THREE_BIN_FREQ_COLS:
        vals = raw_df[col].to_numpy(dtype=np.float32)
        edges = np.unique(np.quantile(vals[fit_rows], qs))
        b_fit = np.searchsorted(edges, vals[fit_rows], side="right")
        b_all = np.searchsorted(edges, vals, side="right")
        freq = np.bincount(b_fit, minlength=len(edges) + 1).astype(np.float32) / float(n_fit)
        cols[f"{col}_bin_freq"] = freq[b_all]

    for j, col in enumerate(FOUR_SKEWED_2DEC):
        cols[f"lead2_{col}"] = encode_bayesian_m_estimate(KEYS[("lead2", col)], fit_rows, fit_labels, get_dot_inner_permutation(n_fit, seed_off + 20000 + 1000 * fold + 13 * j), 50.0)

    fe_df = pd.DataFrame(cols, index=raw_df.index)
    design_df = pd.concat([raw_df, fe_df], axis=1)
    del fe_df, cols
    gc.collect()
    return design_df

# ===== V51 | notebook cell 9 (index 8) =====
def precompute_glm_static(df_raw: pd.DataFrame) -> dict:
    n_rows = len(df_raw)
    lin_cols = list(LINEAR_COLS) + list(COUNT_COLS)
    X_lin_raw = np.column_stack([df_raw[c].to_numpy(dtype=np.float32) for c in lin_cols])
    X_log_raw = np.column_stack([np.log1p(np.maximum(df_raw[c].to_numpy(dtype=np.float32), 0.0)) for c in SKEWED_COLS])

    ch = df_raw["channel"].cat.codes.to_numpy(dtype=np.int32)
    pos_atm = (
        (ch == df_raw["channel"].cat.categories.get_loc("POS"))
        | (ch == df_raw["channel"].cat.categories.get_loc("ATM"))
    ).astype(np.float32)
    vpn = df_raw["used_vpn"].to_numpy(dtype=np.float32)
    bill = df_raw["billing_shipping_mismatch"].to_numpy(dtype=np.float32)
    ipm = df_raw["ip_country_mismatch"].to_numpy(dtype=np.float32)
    for_tx = df_raw["is_foreign_transaction"].to_numpy(dtype=np.float32)

    flag_sum = np.zeros(n_rows, dtype=np.float32)
    for c in BOOLEAN_COLS:
        flag_sum += df_raw[c].to_numpy(dtype=np.float32)

    X_bool_all = np.column_stack(
        [df_raw[c].to_numpy(dtype=np.float32) for c in BOOLEAN_COLS]
        + [
            (flag_sum / 6.0).astype(np.float32),
            (flag_sum >= 2.0).astype(np.float32),
            (flag_sum >= 3.0).astype(np.float32),
            (pos_atm * vpn).astype(np.float32),
            (pos_atm * bill).astype(np.float32),
            (ipm * for_tx).astype(np.float32),
        ]
    ).astype(np.float32)

    cat_df = pd.DataFrame({c: df_raw[c].astype(str) for c in CATEGORICAL_COLS})
    cat_df["cvv_x_auth"] = (
        pd.Series(np.clip(df_raw["cvv_retry_count"].to_numpy(dtype=np.int32), 0, 2)).astype(str)
        + "_" + cat_df["auth_method"]
    )

    sp_unif_all = np.column_stack([
        df_raw["merchant_risk_score"].to_numpy(dtype=np.float32),
        df_raw["velocity_score"].to_numpy(dtype=np.float32),
    ])
    sp_quan_all = np.column_stack([
        df_raw["customer_age"].to_numpy(dtype=np.float32),
        df_raw["card_age_months"].to_numpy(dtype=np.float32),
        np.log1p(np.maximum(df_raw["hours_since_last_txn"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(df_raw["amount_usd"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(df_raw["account_balance_usd"].to_numpy(dtype=np.float32), 0.0)),
        np.log1p(np.maximum(df_raw["distance_from_home_km"].to_numpy(dtype=np.float32), 0.0)),
    ])

    mc_codes = df_raw["merchant_category"].cat.codes.to_numpy(dtype=np.int32)
    return {
        "X_lin_raw": X_lin_raw,
        "X_log_raw": X_log_raw,
        "X_bool_all": X_bool_all,
        "cat_df": cat_df,
        "sp_unif_all": sp_unif_all,
        "sp_quan_all": sp_quan_all,
        "mrs_all": df_raw["merchant_risk_score"].to_numpy(dtype=np.float32),
        "amt_all": df_raw["amount_usd"].to_numpy(dtype=np.float32),
        "mc_codes": mc_codes,
        "mc_card": int(mc_codes.max()) + 1,
    }

def compute_te_and_rel_block(static: dict, keys: dict, y_vec: np.ndarray, fit_rows: np.ndarray, apply_rows: np.ndarray, seed_base: int, variant: str):
    fit_labels = y_vec[fit_rows]
    n_fit = len(fit_rows)
    fit_cols, app_cols = [], []
    k_idx = 0

    def add_enc(arr_all: np.ndarray):
        fit_cols.append(arr_all[fit_rows])
        app_cols.append(arr_all[apply_rows])

    for col in (*CONTINUOUS_COLS, *CATEGORICAL_COLS, *COUNT_COLS, *BOOLEAN_COLS):
        k_idx += 1
        alpha = 50.0 if col in CONTINUOUS_COLS else 30.0
        iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
        add_enc(encode_bayesian_m_estimate(keys[("exact", col)], fit_rows, fit_labels, iid, alpha))

    for col in CONTINUOUS_COLS:
        for ktype in ("int", "dec", "cent_rem", "tens", "tenths"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[(ktype, col)], fit_rows, fit_labels, iid, 50.0))

    if variant == "A4":
        for col in CONTINUOUS_COLS:
            for ktype in ("last_dig", "first_dec", "lead1", "lead2", "int_div10"):
                if (ktype, col) in keys:
                    k_idx += 1
                    iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
                    add_enc(encode_bayesian_m_estimate(keys[(ktype, col)], fit_rows, fit_labels, iid, 50.0))
        for col in ("customer_age", "card_age_months"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[("int_div10", col)], fit_rows, fit_labels, iid, 50.0))
        for kname in ("bool_6bit", "cvv_auth", "mc_auth", "mc_newm", "ip_for", "chan_vpn", "chan_bill"):
            k_idx += 1
            iid = get_dot_inner_permutation(n_fit, seed_base + 17 * k_idx)
            add_enc(encode_bayesian_m_estimate(keys[("inter", kname)], fit_rows, fit_labels, iid, 30.0))

    mc_codes, mc_card = static["mc_codes"], static["mc_card"]
    fit_mc = mc_codes[fit_rows]
    cnt_mc = np.bincount(fit_mc, minlength=mc_card).astype(np.float64)
    sum_mrs = np.bincount(fit_mc, weights=static["mrs_all"][fit_rows], minlength=mc_card)
    mean_mrs = np.where(cnt_mc > 0, sum_mrs / np.maximum(cnt_mc, 1.0), float(static["mrs_all"][fit_rows].mean()))
    add_enc((static["mrs_all"] - mean_mrs[mc_codes]).astype(np.float32))

    fit_amt = static["amt_all"][fit_rows]
    g_med = float(np.median(fit_amt))
    med_amt = np.array([float(np.median(fit_amt[fit_mc == c])) if (fit_mc == c).any() else g_med for c in range(mc_card)], dtype=np.float64)
    add_enc(np.log1p(static["amt_all"] / (med_amt[mc_codes] + 1.0)).astype(np.float32))

    for col in CONTINUOUS_COLS:
        kc = keys[("exact", col)]
        vc = np.bincount(kc[fit_rows], minlength=int(kc.max()) + 1).astype(np.float32)
        add_enc((vc[kc] / float(n_fit)).astype(np.float32))
        add_enc(np.log1p(vc[kc]).astype(np.float32))

    for col in ("merchant_category", "auth_method"):
        kc = keys[("exact", col)]
        vc = np.bincount(kc[fit_rows], minlength=int(kc.max()) + 1).astype(np.float32)
        add_enc((vc[kc] / float(n_fit)).astype(np.float32))

    mat_fit = np.column_stack(fit_cols).astype(np.float32)
    mat_app = np.column_stack(app_cols).astype(np.float32)
    del fit_cols, app_cols
    return mat_fit, mat_app

def fit_predict_glm(static: dict, keys: dict, y_vec: np.ndarray, fit_rows: np.ndarray, apply_rows: np.ndarray, seed_base: int, variant: str, C_val: float, extra_pair=None):
    te_fit, te_app = compute_te_and_rel_block(static, keys, y_vec, fit_rows, apply_rows, seed_base, variant)
    if extra_pair is not None:
        codes=pair_codes(extra_pair,fit_rows)
        inner=get_dot_inner_permutation(len(fit_rows),seed_base+99001)
        interaction=encode_bayesian_m_estimate(codes,fit_rows,y_vec[fit_rows],inner,50.)
        te_fit=np.column_stack([te_fit,interaction[fit_rows]])
        te_app=np.column_stack([te_app,interaction[apply_rows]])
    sc_lin = StandardScaler()
    X_lin_fit = sc_lin.fit_transform(static["X_lin_raw"][fit_rows]).astype(np.float32)
    sc_log = StandardScaler()
    X_log_fit = sc_log.fit_transform(static["X_log_raw"][fit_rows]).astype(np.float32)

    sp_u = SplineTransformer(n_knots=10, degree=3, knots="uniform", extrapolation="linear", include_bias=False)
    sc_su = StandardScaler()
    X_su_fit = sc_su.fit_transform(sp_u.fit_transform(static["sp_unif_all"][fit_rows])).astype(np.float32)

    sp_q = SplineTransformer(n_knots=7, degree=3, knots="quantile", extrapolation="linear", include_bias=False)
    sc_sq = StandardScaler()
    X_sq_fit = sc_sq.fit_transform(sp_q.fit_transform(static["sp_quan_all"][fit_rows])).astype(np.float32)

    sc_te = StandardScaler()
    X_te_fit = sc_te.fit_transform(te_fit).astype(np.float32)
    del te_fit

    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    X_cat_fit = ohe.fit_transform(static["cat_df"].iloc[fit_rows])

    X_fit = np.hstack([X_lin_fit, X_log_fit, static["X_bool_all"][fit_rows], X_cat_fit, X_su_fit, X_sq_fit, X_te_fit]).astype(np.float32)
    del X_lin_fit, X_log_fit, X_cat_fit, X_su_fit, X_sq_fit, X_te_fit
    gc.collect()

    max_it = 200 if CONFIG["QUICK_RUN"] else 600
    clf = LogisticRegression(C=C_val, solver="lbfgs", max_iter=max_it, tol=1e-4)
    clf.fit(X_fit, y_vec[fit_rows])
    del X_fit
    gc.collect()

    X_app = np.hstack([
        sc_lin.transform(static["X_lin_raw"][apply_rows]).astype(np.float32),
        sc_log.transform(static["X_log_raw"][apply_rows]).astype(np.float32),
        static["X_bool_all"][apply_rows],
        ohe.transform(static["cat_df"].iloc[apply_rows]),
        sc_su.transform(sp_u.transform(static["sp_unif_all"][apply_rows])).astype(np.float32),
        sc_sq.transform(sp_q.transform(static["sp_quan_all"][apply_rows])).astype(np.float32),
        sc_te.transform(te_app).astype(np.float32),
    ]).astype(np.float32)
    del te_app
    z_app = clf.decision_function(X_app)
    del X_app, clf
    gc.collect()
    return z_app

# ===== V51 | notebook cell 11 (index 10) =====
def glm(tr, app, fold, seed, variant="A1", extra_pair=None):
    return fit_predict_glm(STATIC,KEYS,y_all,tr,app,1000*fold+10000*seed,variant,
                           1.0 if variant=="A1" else .5,extra_pair=extra_pair)

def margin(tr,app,fold,official=False):
    token=(fold,arr_sha(tr),arr_sha(app),official)
    def calculate():
        if official and SPLIT==42 and not SMOKE:
            with np.load(io.BytesIO(archive_file("clean_glm_margins_5fold.npz",True))) as f:
                assert np.array_equal(tr,FOLDS[fold][0]) and np.array_equal(app,np.r_[FOLDS[fold][1],TE_IDX])
                return dict(train=f[f"margin_tr_f{fold}"],apply=np.r_[f[f"margin_va_f{fold}"],f[f"margin_te_f{fold}"]])
        z=np.empty(len(tr),np.float32)
        inner_seeds=(42,) if SMOKE else (42,2026)
        for h,(a,b) in enumerate(inner_splits(tr,3 if SMOKE else 5,100+fold)):
            pred=[fit_predict_glm(STATIC,KEYS,y_all,tr[a],tr[b],50000*fold+7000*h+100000*s,"A1",1.)
                  for s in inner_seeds]
            z[b]=np.mean(pred,axis=0)
        v=np.mean([glm(tr,app,fold,s) for s in SEEDS],axis=0)
        return dict(train=z,apply=v.astype(np.float32))
    return cached("glm_margin",token,calculate)

def groups(n,seed):
    # Thứ tự ngẫu nhiên độc lập với nhãn. Mỗi nhóm là một mẫu giao dịch của toàn thị trường.
    order=np.random.default_rng(seed).permutation(n)
    return order,np.bincount(np.arange(n)//256).astype(np.uint32)

def tree(kind,X,tr,app,seed,*,m=None,valid=None,mv=None,rounds=None,rank=False):
    """Fit trên tr. m = (offset train, offset apply), mv là offset trên valid khi chọn số vòng."""
    mt,ma=(None,None) if m is None else m
    stop=valid is not None
    caps={"C0":4500,"C2":3500,"B6":3000,"D1":4000,"D2":3000}
    nr=(8 if SMOKE else caps.get(kind,2800)) if rounds is None else int(rounds)
    patience=3 if SMOKE else 150
    if kind in ("B2","B3","B6"):
        import lightgbm as lgb
        simple=kind in ("B2","B3")
        pars=dict(objective="lambdarank" if rank else "binary",metric="ndcg" if rank else "auc",
                  max_depth=2,num_leaves=3 if kind=="B2" else 4,learning_rate=.03 if simple else .025,
                  subsample=.8,subsample_freq=1,colsample_bytree={"B2":.70,"B3":.75,"B6":.55}[kind],
                  min_child_samples={"B2":80,"B3":60,"B6":100}[kind],reg_lambda={"B2":2,"B3":1,"B6":5}[kind],
                  seed=seed,num_threads=THREADS,verbosity=-1)
        if simple and rounds is None: nr=8 if SMOKE else {"B2":2800,"B3":2200}[kind]
        def dataset(rows,offset,ref=None):
            if rank:
                order,sizes=groups(len(rows),seed)
                return lgb.Dataset(X.iloc[rows[order]],y_all[rows[order]],group=sizes,init_score=offset[order],reference=ref)
            return lgb.Dataset(X.iloc[rows],label=y_all[rows],init_score=offset,reference=ref)
        train=dataset(tr,mt)
        booster=lgb.train(pars,train,num_boost_round=nr,valid_sets=[dataset(valid,mv,train)] if stop else None,
                          callbacks=[lgb.early_stopping(patience,verbose=False)] if stop else [])
        used=booster.best_iteration if stop else nr
        pred=booster.predict(X.iloc[app],num_iteration=used,raw_score=not simple,num_threads=THREADS) if len(app) else np.array([])
        if ma is not None: pred=pred+ma
    elif kind in ("C0","C2"):
        import xgboost as xgb
        offset=kind=="C2"
        pars=dict(objective="rank:pairwise" if rank else "binary:logistic",eval_metric="ndcg" if rank else "auc",
                  tree_method="hist",device="cuda" if USE_GPU else "cpu",grow_policy="lossguide",max_depth=0,
                  max_leaves=5 if offset else 3,learning_rate=.025 if offset else .03,subsample=.8,
                  colsample_bytree=.5 if offset else .65,min_child_weight=10 if offset else 15,reg_lambda=3.,
                  max_bin=256,max_cat_to_onehot=8,seed=seed,nthread=THREADS)
        if rank: pars.update(lambdarank_pair_method="mean",lambdarank_num_pair_per_sample=4)
        def dm(rows,offset,with_y=False):
            return xgb.DMatrix(X.iloc[rows],label=y_all[rows] if with_y else None,base_margin=offset,
                               enable_categorical=True,nthread=THREADS)
        if rank:
            order,sizes=groups(len(tr),seed); train=dm(tr[order],mt[order],True); train.set_group(sizes)
        else: train=dm(tr,mt,True)
        booster=xgb.train(pars,train,num_boost_round=nr,evals=[(dm(valid,mv,True),"es")] if stop else [],
                          early_stopping_rounds=patience if stop else None,verbose_eval=False)
        used=booster.best_iteration+1 if stop else nr
        pred=booster.predict(dm(app,ma),output_margin=True,iteration_range=(0,used)) if len(app) else np.array([])
    elif kind in ("D1","D2"):
        from catboost import CatBoostClassifier, Pool
        def pool(rows,offset,train=False):
            frame=X.iloc[rows].copy()
            for col in CATEGORICAL_COLS: frame[col]=frame[col].astype(str)
            return Pool(frame,label=y_all[rows] if train else None,cat_features=list(CATEGORICAL_COLS),baseline=offset,thread_count=THREADS)
        args=dict(iterations=nr,depth=3,learning_rate=.025 if kind=="D2" else .03,
                  l2_leaf_reg=15 if kind=="D2" else 10,one_hot_max_size=16,
                  task_type="GPU" if USE_GPU else "CPU",eval_metric="AUC",random_seed=seed,
                  thread_count=THREADS,verbose=False,allow_writing_files=False)
        if kind=="D1": args["random_strength"]=1.5
        model=CatBoostClassifier(**args)
        model.fit(pool(tr,mt,True),eval_set=pool(valid,mv,True) if stop else None,
                  early_stopping_rounds=patience if stop else None,verbose=False)
        used=model.get_best_iteration()+1 if stop else nr
        pred=model.predict(pool(app,ma),prediction_type="RawFormulaVal",ntree_end=used,thread_count=THREADS) if len(app) else np.array([])
    else: raise KeyError(kind)
    return np.asarray(pred,dtype=float),int(used)

# ===== V51 | notebook cell 12 (index 11) =====
def base_fold(tr,app,fold,official=False):
    """Mười thành viên V3. B5 dùng ba trong năm seed của B6."""
    token=(fold,arr_sha(tr),arr_sha(app),official)
    def calculate():
        off=margin(tr,app,fold,official); mt,ma=off["train"],off["apply"]
        pred={name:[] for name in SHORT}
        pred["A3"]=[ma]
        c0_seed=42
        xc=build_tree_design_df(tr,fold,c0_seed)
        ft,es=next(inner_splits(tr,10,fold+c0_seed))
        _,r=tree("C0",xc,tr[ft],[],fold+c0_seed,valid=tr[es])
        c0_round=8 if SMOKE else int(np.clip((r)*1.08,600,4400))
        del xc
        for s in SEEDS:
            X=build_tree_design_df(tr,fold,s)
            f,e=next(inner_splits(tr,10,fold+s))
            pred["A4"].append(glm(tr,app,fold,s,"A4"))
            for name in ("B2","B3","C0"):
                pred[name].append(tree(name,X,tr,app,s+fold,rounds=c0_round if name=="C0" else None)[0])
            for name in ("B6","C2","D2","D1"):
                if name=="D1" and s not in SMALL_SEEDS: continue
                m=None if name=="D1" else (mt[f],ma)
                z,_=tree(name,X,tr[f],app,s+fold,m=m,valid=tr[e],mv=None if m is None else mt[e])
                pred[name].append(z)
                if name=="B6" and s in SMALL_SEEDS: pred["B5"].append(z)
            del X
            gc.collect()
        return {m:np.mean(pred[m],axis=0) for m in SHORT}
    return cached("v3_fold",token,calculate)

def refit_bank():
    result={m:(np.empty(n_train),np.zeros(n_test)) for m in SHORT}
    for k,(tr,va) in enumerate(FOLDS):
        p=base_fold(tr,np.r_[va,TE_IDX],k)
        for m in SHORT:
            o,t=result[m]; o[va]=p[m][:len(va)]; t+=p[m][len(va):]/len(FOLDS)
        print("V3",SPLIT,"fold",k+1,flush=True)
    return result

def round_pilots(tr, fold, models, seed=42):
    """Mỗi fit chọn vòng chỉ thấy phần train bên trong. Encoding/margin được dựng lại cho từng pilot."""
    models=tuple(models)
    def calculate():
        rows=[]
        original=(SPLIT==42 and not SMOKE and np.array_equal(tr,np.arange(n_train)))
        splits=FOLDS if original else inner_splits(tr,5,510+fold)
        for h,(a,b) in enumerate(splits):
            fit,valid=tr[a],tr[b]; tag=50+fold*5+h
            X=build_tree_design_df(fit,tag,seed)
            off=None
            if any(m in ("B6","C2","D2") for m in models):
                if original:
                    frozen=margin(fit,np.r_[valid,TE_IDX],h,official=True)
                    off={"train":frozen["train"],"apply":frozen["apply"][:len(valid)]}
                else: off=margin(fit,valid,tag)
            row=[]
            for name in models:
                offset=name in ("B6","C2","D2")
                _,n=tree(name,X,fit,[],seed+tag,m=(off["train"],np.empty(0)) if offset else None,
                         valid=valid,mv=off["apply"] if offset else None)
                row.append(n)
            rows.append(row)
            del X
            gc.collect()
        return {"rounds":np.asarray(rows)}
    rounds=cached("round_pilots",[arr_sha(tr),fold,models,seed],calculate)["rounds"]
    return pd.DataFrame(rounds,columns=models)

# ===== V51 | notebook cell 13 (index 12) =====
def full_refit():
    bank,base=load_base()
    y=y_all[:n_train]; all_rows=np.arange(n_train)
    pilots=round_pilots(all_rows,15,["C0","B6","C2","D1","D2"])
    pilots.to_csv(OUT/"rounds_5fold.csv",index_label="fold")
    rounds={m:int(max(1,round(1.10*pilots[m].median()))) for m in pilots}
    dump(OUT/"rounds_full.json",rounds)
    off=margin(all_rows,TE_IDX,15)
    pred={m:[] for m in SHORT}; pred["A3"]=[off["apply"]]
    for s in SEEDS:
        def once():
            X=build_tree_design_df(all_rows,15,s)
            out={"A4":glm(all_rows,TE_IDX,15,s,"A4")}
            for m in ("B2","B3","B6","C0","C2","D1","D2"):
                if m=="D1" and s not in SMALL_SEEDS: continue
                offsets=(off["train"],off["apply"]) if m in ("B6","C2","D2") else None
                out[m]=tree(m,X,all_rows,TE_IDX,s+15,m=offsets,rounds=rounds.get(m))[0]
            return out
        values=cached("refit100_seed",[s,rounds],once)
        for m,z in values.items(): pred[m].append(z)
        if s in SMALL_SEEDS: pred["B5"].append(values["B6"])
        print("Full-data seed",s,flush=True)
    changed={m:(bank[m][0],np.mean(pred[m],axis=0)) for m in SHORT}
    _,t,_=blend(changed)
    if not SMOKE:
        # Preserve the submitted reference file byte for byte when the full archive is attached.
        try: data=archive_file("submission_v3.csv")
        except (KeyError,ValueError,FileNotFoundError): data=None
        if data is None: submission("submission_v3_fold_average.csv",calibrated(base[0],base[1]))
        else:
            ref=pd.read_csv(io.BytesIO(data)); assert list(ref.columns)==["id","is_fraud"] and np.array_equal(ref.id,test_ids)
            assert np.isfinite(ref.is_fraud).all() and ref.is_fraud.between(0,1).all()
            atomic(OUT/"submission_v3_fold_average.csv",lambda f:f.write(data))
        submission("submission_v5_full_refit.csv",calibrated(base[0],t))
    dump(OUT/"refit.json",dict(train_rows=n_train,seeds=list(SEEDS),rounds=rounds,smoke=SMOKE,
                              test_spearman=float(spearmanr(t,base[1]).statistic)))

# ===== V51 | notebook cell 15 (index 14) =====
TARGET={"pair":"A4","external":"B2","xgb_rank":"C2","lgb_rank":"B6","fix_c2":"C2","fix_b6":"B6","fix_d2":"D2",
        "extra":"ExtraTrees","ebm":"EBM"}
OPTIONS={"residual":["pair"],"external":["external"],"ranking":["xgb_rank","lgb_rank"],
         "families":["ebm","extra"],"stopping":["fix_c2","fix_b6","fix_d2"]}

# ===== V51 | notebook cell 16 (index 15) =====
def prepare_models():
    global KEYS,STATIC
    KEYS=build_key_bank(raw_df); STATIC=precompute_glm_static(raw_df)

def run():
    set_data()
    # Xóa kết quả hoàn tất cũ khi bắt đầu lại; checkpoint từng phép fit vẫn dùng được.
    if TASK in OPTIONS:
        for v in OPTIONS[TASK]:
            for tail in ("_screen.json","_screen.npz"):
                (OUT/(v+tail)).unlink(missing_ok=True)
    if TASK=="confirm":
        for name in ("decision.json","submission_v5_confirmed.csv"):
            (OUT/name).unlink(missing_ok=True)
        lock=choose_winner()
        if lock["winner"] is None:
            dump(OUT/"decision.json",{"decision":"KEEP_V3_AMONG_SCREENED" if not SMOKE else "SMOKE_ONLY",**lock})
            return
        variants=[lock["winner"]]
    elif TASK=="refit": variants=[]
    else: variants=list(OPTIONS[TASK])
    if TASK=="external" and not ALLOW_EXTERNAL:
        print("Nhánh dữ liệu ngoài được tắt trong cấu hình.")
        dump(OUT/"external_status.json",{"status":"skipped","reason":"disabled_in_config"}); return
    if "ebm" in variants:
        try:
            from interpret.glassbox import ExplainableBoostingClassifier
        except ImportError as err:
            if TASK=="confirm": raise ImportError("Cần interpret-core để xác nhận EBM đã khóa.") from err
            variants.remove("ebm"); dump(OUT/"ebm_status.json",{"status":"skipped","reason":str(err)})
            print("EBM chưa chạy:",err,". ExtraTrees vẫn chạy.")
    prepare_models()
    if TASK=="refit":
        full_refit(); return
    bank,base=load_base()
    if TASK=="residual": interaction_full_diagnostics(base[0])
    if "external" in variants:
        setup_external()
        if TASK=="confirm" and EXT_SHA!=lock["external_sha"]: raise ValueError("CSV ngoài khác lượt sàng lọc.")
    all_variants(variants,bank,base,confirm=(TASK=="confirm"))

# ===== V51 | notebook cell 18 (index 17) =====
run()
print("Thư mục kết quả", OUT)


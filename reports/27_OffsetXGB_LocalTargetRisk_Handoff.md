# NB27 — paired Offset XGBoost LocalTargetRisk24

Notebook: [27_Experimental_OffsetXGB_LocalTargetRisk.ipynb](../notebooks/27_Experimental_OffsetXGB_LocalTargetRisk.ipynb).
One change: append four raw global LocalTargetRisk24 columns only to Offset XGB. No H25/H26, no LLM/API/embeddings/LLM labels.
Anchor NB24 is frozen; candidate z27=z24+.24*(zB−zA). Exact NB19 helpers extracted unchanged with AST segment hashes; irrelevant model imports omitted. A/B share D03/EDA13/Ext36/AtomicV2 once per scope, fit rows, labels, cached scope L1 margins, seeds/device/params. No L1/other five branches/smoother refit.

Registered gate vs NB24: pooled>=15ppm, macro>=10ppm, >=2 positive folds, worst>=−25ppm, logloss delta<=2e−6, AP delta>=−1e−4. Full Outer3 seed2027 reconstructed and checked against NB24 folds, y and NB19 cache query/fit IDs. Full refit test separate. A-vs-cached-XGB drift saved per scope (mean/RMSE/max and held AUC delta); feature effect uses paired B−A only. Labels reused in development; no Private guarantee.

Smoke PASS: fresh runner process exit0, 3.042s including runner startup; 2048 train/512 test; outer2 folds, inner2, CPU/seed42/threads2; XGB8 trees and auxiliary LGB8 trees. A166/B170 columns. No FULL model training locally. All local artifacts have smoke_ prefix. Command: bundled python -X utf8 notebooks/run_smoke.py notebooks/27_Experimental_OffsetXGB_LocalTargetRisk.ipynb --timeout 300.

REAL executed: D03, EDA13, Ext36 including auxiliary LightGBM, AtomicV2, cross-fitted raw LocalRisk24, both XGB arms in outer0/outer1/full_refit smoke scopes. PROXY: pre-existing L1 and six-branch anchor fixture scores; parent24 smoother cached, not refitted. NOT_RUN: full Kaggle Outer3/three-seed XGB224 and auxiliary160, GPU, full refit test, Public/Private. Smoke metrics are not selection evidence. Uses existing smoke_inputs rows and previously declared proxy score fixtures; this is technical validation only.

Readback PASS: all submission CSVs schema id,is_fraud,512 unique non-null IDs, sample order and exact set, finite probabilities [0,1];2048-row OOF complete; paired formula and fit/query disjointness; ZIP CRC; default byte copy from NB24 fixture. Real NB24 aa8c… original hash unchanged. Notebook00 rerun and blend readback checked by ID.

Dependency resolution: initial latest NumPy2.5.5 removed row_stack used by original encoder technical test; first smoke failed before training after196.845s. Local stable dependencies: sklearn1.7.2/XGB3.1.2/LGB4.6.0, existing SciPy1.16.3 and bundled NumPy. Next preflight caught fixture's custom smoke splitter differing from sklearn; matched original NB19 smoke seed42 splitter, FULL remains sklearn Outer3 seed2027. Final successful run from a fresh process. LightGBM emits feature-name UserWarnings with ndarray fit/predict; recorded in smoke_stderr.txt, no algorithm proxy or omitted column.

Kaggle: attach competition playground-series-s6e11 + exact results_h19.zip + results_h24.zip. Notebook verifies known ZIP SHA256, cache source identities and NB24 candidate aa8c… hash. Use GPU T4, AUTO, DEVICE='cuda'; CPU supported via explicit DEVICE='cpu'. Packages numpy,pandas,scipy,scikit-learn,xgboost>=2,lightgbm must exist; missing dependency/cache stops without heavy-training fallback. Internet not required. No workspace paths used in FULL. Original EDA fit convention uses same-scope cached L1 OOF margin, not other outer folds; unchanged in both arms.

Keep default /kaggle/working/h27_offset_local_risk/submission.csv = NB24 Public0.95239 byte-for-byte. Separate candidate submission_h27_offset_local_risk.csv. Bring back **/kaggle/working/h27_offset_local_risk/results_h27.zip** before deciding; includes OOF/per-fold metrics, test logits, scope paired NPZs, drift, source/environment audit and both submissions. User runs FULL/reviews/submits manually; no Kaggle API/CLI/browser used.

Evidence: outputs/27_offset_local_risk/smoke_verification.json, smoke_stdout.txt, smoke_stderr.txt, build_manifest.json; outputs/smoke/27_Offset_Local_Risk/smoke_results_h27.zip.

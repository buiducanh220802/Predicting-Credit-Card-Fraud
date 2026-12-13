# Champion Context Quantiles Implementation Plan

> Implement inline with superpowers:executing-plans; one fresh read-only review at the end.

**Goal:** One self-contained Kaggle notebook extending the exact GLM Champion with one new feature block, paired OOF and holdout evaluation, and a valid full-refit submission.

**Architecture:** Keep original GM7_Hier L1, six L2 branches and weights 24/24/14/20/2/16. Add twelve train-fitted conditional empirical-CDF features only to the two Ext36 offset branches. Run strict outer OOF and a separate holdout fit; refit the selected fixed architecture on all labels for test predictions.

**Tech Stack:** Original Champion NumPy/pandas/SciPy/sklearn/XGB/LGB/CatBoost/interpret/pytabkit/torch. Local smoke uses NumPy/pandas and an explicitly labelled numerical surrogate, never the original training configuration.

**Spec:** Latest user request; AGENTS.md; GLM Champion notebook and EDA report dated 2026-11-29.

## Global constraints and decisions

- Original code/data remain unchanged. Author in notebooks/, outputs/, reports/. Workspace is not a Git repository; do not create a worktree or commits.
- One experimental change: six contexts, two CDF columns each. Contexts: amount by merchant; velocity by merchant; risk by auth; velocity by auth; txn_count by card; age by billing mismatch.
- Per context compute train-only smoothed mid-CDF within group, shrink to train global CDF with n/(n+50), then clipped logit-CDF and clipped difference from global logit-CDF. Unknown groups use global CDF and zero difference. No y, validation/test rows or labels enter this fit.
- Preserve original locked EDA13 pairs, Ext36, original L1 cross-fit/meta algorithm and L2 hyperparameters; do not silently replace with Review v2.
- FULL: 3 outer OOF folds seed 2027, fresh L1 within each outer training set (5 L1 folds, inner offsets 3). Separate 15% holdout seed 9173; its fit sees training rows/labels only. These use reused competition labels and historical EDA, so holdout is a stability check, not an independent pristine confirmation dataset.
- Full refit: L1 original Confirm10 seed 2026 with 3 tree seeds; L2 100% train with original branch settings and only the feature append under test. Refit includes former holdout rows after evaluation.
- Gate fixed before running: complete OOF, pooled delta >=30 ppm, macro delta >=20 ppm, positive 3/3, LogLoss increase <=2e-5, AP drop <=5e-4; holdout delta AUC >=0 with same LL/AP limits. No learned weights or sweep. Otherwise select reproduced control. Optional exact historical Champion CSV may be used as clearly labelled fallback only, never as OOF.
- Always export candidate and reproduced-control full-refit CSVs; submission.csv chooses by the fixed gate (or a verified historical CSV fallback). No guarantee of improved public score.
- Partial OOF must not produce a selected submission. Checkpoints require identical source, environment, settings, fit/query IDs/order, feature data and training-label fingerprints. Branch outputs written atomically. Resume only compatible caches.
- Local: smoke_inputs only, CPU, <=4096 train/512 test, 2 outer folds, one seed, <=300 seconds; output files have smoke_ prefixes. Original algorithm training is unverified locally when dependencies are missing; surrogate checks are marked explicitly.
- Kaggle FULL only. Internet ON for missing-package bootstrap; GPU required by default. Only official competition input is mandatory. No Kaggle CLI/API/browser actions.

## Review focus

1. Any validation/holdout labels or rows entering train-fitted transforms, L1 or L2 fitting.
2. Confusing original Champion with Review v2, or passing probability arrays as logits.
3. Reusing partial/mismatched caches or allowing incomplete OOF to choose a submission.
4. Submission IDs/order/range or full-refit predictions being mislabeled OOF.
5. Missing imports/signature mismatches in the FULL path that local surrogate cannot execute.

## Tasks

- [x] 1. Write and run failing tests for conditional CDF ties/unknowns, strict OOF/holdout boundaries, cache identity, selection gate, and CSV alignment. Tests use standard unittest, NumPy and pandas.
- [x] 2. Implement outputs/17_champion_context_quantiles/experiment_runtime.py and fix tests. Interfaces: ConditionalQuantileFeatures.fit(frame).transform(frame), fit_scope(fit,y,query,tag,cfg), run_experiment(train,test,sample,cfg), write_submission(...). Original sources are embedded in the notebook; no workspace dependency on Kaggle.
- [x] 3. Build notebooks/17_GLM_Champion_ContextQuantiles_OOF_Holdout.ipynb. Config AUTO->FULL on Kaggle, SMOKE locally. Bootstrap missing packages, include hashes and cache/resume instructions, save metrics/OOF/holdout/manifest and submissions.
- [x] 4. Fresh-process smoke via notebooks/run_smoke.py, reread all prediction CSVs and run test suite. Record genuine feature/flow checks versus simulated model branches. Get a fresh read-only leakage/fold/path/source review, fix important findings, rerun affected checks and hand off one notebook.

## Progress / ledger

Ruling: proceed without another question/design approval — user explicitly redirected work to autonomous Champion improvement and a runnable notebook; AGENTS.md delegates hypothesis choice.

Ruling: use original Champion, not Review v2 — only the original CSV has reported Public 0.95219. Its outer evaluation remains strict by rebuilding the whole original pipeline inside each outer fit set; no claim that internal source is a new leak-free algorithm.

Ruling: local surrogate tests only the new feature builder, evaluation orchestration and file contracts — original algorithms are absent and reference training is prohibited locally. Cost: real GPU/runtime/model behaviour still requires Kaggle FULL.

Task 1: RED verified — 7 unittest failures: runtime not implemented; no estimator fitted.

Task 2: complete — CQ12 runtime and pipeline implemented; initial 7/7 tests GREEN. Resume regression RED→GREEN; suite 11/11 after budget/stale-publication checks.
Task 3: complete — standalone notebook embeds original sources and one authoritative runtime source; dynamic executed-source hash and live model settings govern outer checkpoints. Original three source blocks match archive cells byte-for-byte.
Task 4: complete — one fresh read-only reviewer on gpt-6.2-astra; final fixes verified without a redundant re-review. Final suite 15/15; fresh-process SMOKE exit 0 (1.637s runner), actual 4096 OOF +820 holdout +512 test rows, CSV reread and source integrity verified. Training original algorithms/GPU and Matplotlib rendering remain unverified locally.
Final: fixed attempt-local publication/status artifacts — test_same_key_attempt_clears_published_status_and_submission_before_fit RED→GREEN; source config archives owned publications before package import, preserving runs/.
Final: fixed historical fallback byte preservation — test_verified_historical_fallback_preserves_source_bytes RED→GREEN; copy verified source bytes if order matches, explicit aligned reserialization otherwise.
Final: fixed stale code/settings fingerprint — test_live_model_settings_change_top_level_cache_identity and test_notebook_hashes_the_authoritative_runtime_it_executes RED→GREEN; source string actually compiled is hashed, actual model values included before outer result reuse.
Final: addressed budget documentation — original L1 is one uninterruptible call per scope from this wrapper; soft deadline may be overshot by hours, original per-fold checkpoints remain the reuse boundary if files survive.
Final: Ruling on reviewer declined-to-judge items — package compatibility, GPU memory/runtime, hard-termination recovery and leaderboard gain require Kaggle FULL; no local/model/score success is claimed. Same-label holdout remains a stability check, not independent confirmation.
Final: deferred minors: none. Preserve authoring sources and checks in outputs/ for audit because this workspace has no Git history.

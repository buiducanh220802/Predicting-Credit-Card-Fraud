# Ultimate five ablations implementation plan

> For agentic workers: use executing-plans; root is the sole notebook writer, independent agents review source and validation.

Goal: deliver one self-contained Kaggle notebook testing all five user-authorized directions independently against fixed-four-pillar Ultimate, with honest outer evaluation and bounded local smoke.

Architecture: retain source row features and legacy encoder as control; split feature/offset construction from learner fitting so unchanged outputs are reused. Five arms: hierarchy path/backoff only; inner atomic offset CF only; constrained effective meta weights only; native residual CatBoost categories only; appended conditional Q05/Q50/Q95 surprise only. No combined arm and no automatic winner submission.

Tech: numpy/pandas/scipy/sklearn/lightgbm/catboost; optional torch CUDA for source FP64 GLM; pure Python notebook cells. Source notebook SHA ad4a205042bc9c0299b68b5e07eb3060f7a63ed2789c255a078fb12fdf8fccc9. Spec: user request to try all five plus AGENTS.md and experiment_log H30.

Constraints: work only notebooks/outputs/reports; original unchanged. No git repository exists, so new uniquely named files provide isolation; do not initialize git. No Kaggle CLI/API/browser. Local only smoke_inputs, CPU, one seed42, at most4096train/512test,2fold at every level,smallrounds,threads2,300seconds/process. FULL only Kaggle. Full outer5seed42, encoder42/137, original5inner/4inner-inner, shared5fold meta protocol. Four locked pillars;70/30refit/FA fixed. A/B distinct, no fabricated A/B OOF.

Review focus: unknown/backoff and nonnested keys; inner-held label independence of atomic offsets; outer scope exclusion including caches; native categorical baseline accounting; quantile target exclusion and crossing/floor; cache stale/reordered IDs and interrupted runs.

## Task 1 — tests, registration and source contracts
- [x] Write failing behavioral tests for path unknown/backoff and permutation invariance; fixed-split atomic held-label independence; meta effective constraints; native Pool categories+baseline; quantile feature isolation/finite values.
- [x] Register five separately falsifiable one-change hypotheses before any fitting in experiment_log.
- [x] Preserve source function hashes and document control adaptations (fixed pillars/common honest protocol/SMOKE budgets).

## Task 2 — implement engine and isolated arms
- [x] Implement fit-only path rates and share same column order/count as legacy.
- [x] Refactor source four-pillar bundle into design/offset stage and learners; keep FULL control math/params.
- [x] Implement atomic inner repair sharing deeper splits; native categorical branch only; quantile append using two cross-fit partitions,15regressors each fit, fixedFULLrounds and boundedSMOKErounds.
- [x] Implement original meta objective and constrained version; same calibration and bounds, extra sum(beta)<=w0 only.
- [x] Run unit behaviors; inspect parity and failures before proceeding.

## Task 3 — orchestration, artifacts and resumability
- [x] Implement outer5 with per-outer inner-meta5 retraining; no global bank sliced into evaluation meta fit. Inner-meta bundles also predict outer-held, enabling70/30 evaluation with matching80%fold-average fit fraction. Inner rounds scale.8,outer1,production1.25. Use same splits/seeds/query ordering across arms. Reuse unchanged baseline/atomic/cat pillars explicitly.
- [x] Reuse outer predictions for production base OOF/FA; production meta fit is not reported as evaluation OOF. Refit each train arm separately; output five candidates plus control, default original C bytes when supplied.
- [x] Save per-seed/scope logits+IDs/split/source/config hashes, fold metrics, pooled/AP/logloss, raw/calibrated/stack outputs,meta weights,fit counts, package versions, source manifest. Strict validated NPZ checkpoint reuse, atomic writes, bundle zip, bounded resume.
- [x] Handle missing champion CSV explicitly; validate every output by CSV readback. No winner selection from smoke; gate columns descriptive only FULL.

## Task 4 — smoke, independent review and handoff
- [x] Fresh-process runner on notebook, CPU real algorithms for all5; no proxy. If real dependency unavailable state exact unrun branch.
- [x] Verify row/schema/unique/order/range, source parity, outer/inner scope checks, negative wrong-ID/cache tests, and notebook independence.
- [x] Reviewer reads notebook/log; root fixes material findings and re-runs affected bounded checks.
- [x] Deliver exactly one notebook with Kaggle inputs/accelerator/output/resume instructions and explicit FULL/private unrun status.

## Progress and rulings

- 2026-12-04: user authorization explicitly expands H30-only proposal to all5; one notebook contains5 independent experiments, preserving onechangeperarm. No additional approval needed.
- Ruling after protocol review: use5meta folds FULL rather than proposed2 to match production70/30 fold-average training fraction; SMOKE remains2 everywhere. Extra cost is material, so checkpoint every scope/seed and support importing prior results_h30.zip on Kaggle. Original saved .951172 is reference-only, not the paired control score.
- No git: retain implementation workspace and evidence under outputs/30_ultimate_five; no commits/worktree operations.
- Local source SMOKE is unsafe (~25k/4k/GPU); replace local driver with enforcedCPU4096/512/2fold and small rounds. Do not execute original notebook.

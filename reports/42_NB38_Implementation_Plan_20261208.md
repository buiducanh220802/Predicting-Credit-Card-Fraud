# NB38 — regularized two-pipeline combiner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans; root is the sole notebook/runtime writer, independent agent reviews only.

**Goal:** Test one learned outer logit weight, shrunk toward 50/50, against fixed50/50 using outer-safe evaluation; preserve the exact measured CSV private0.94882.

**Architecture:** Five canonical outer SKF42 folds. Within each outer-fit, three SKF(20261208+k) folds produce held-out predictions of both COMPLETE recipes. Fit one scalar on that inner bank, then evaluate it and fixed50/50 on predictions from both complete recipes trained only on outer-fit. Final production scalar is fit to the five-fold outer endpoint bank, applied to the exact received C68/M test CSVs; no production recipe retraining.

**Tech Stack:** Python, numpy/pandas/sklearn for controller; embedded original C68 and M source; GPU torch/XGB/LGB/CB/pytabkit/interpret for FULL. Stdlib atomic/checkpoint/subprocess orchestration.

**Spec:** User approval in this chat; AGENTS.md; reports/41_Next_Experiment_Direction_20261208.txt; previous assistant proposal.

## Global Constraints

- Exactly one factor: outer weight policy. Let alpha be M weight: z=(1-alpha)z_C+alpha z_M. Minimize mean BCE +0.5*0.001*(alpha-0.5)^2 over [0,1]. No tuning lambda, epochs, features, internal weights, seeds, or private/public selection.
- Outer5 SKF42 preserves canonical historical assignment SHA6d73421634b25cd6339c40a558dc5bed537b4be30f761fcbe5334de9bc0b95fb. Historical labels/folds are not a new untouched holdout.
- Full endpoint recipes retain C68 internal5/42, encoder42/137, full-refit70/foldavg30; M internal10/2026, encoder11/42/137, RealMLP3epochs/ens16, meta50/50 and CV/refit50/50.
- Complete pipeline deployment algorithms run only inside their current fit scope. Legacy internal metaCV is NOT relabeled as evaluation. Query labels are absent from child input. Full inner/outer scope isolation includes calibration, meta and model-round decisions.
- Expected 20 pairs =40 complete recipe jobs, C68 240 bundles + M1020 main units =1260 before cache reuse. It is a multi-session experiment; no one-session/T4 runtime promise.
- Per-session MAX_NEW_UNITS=60 and MAX_RUN_HOURS=8 guard before each native unit. FULL only Kaggle. No Kaggle API/CLI/browser/upload/submit by agent.
- Exact baseline fe29192b34fa6608220e579f154eb0677fe521fcb02a25e6568abe466a5c97f0, C68 8dc97054271df775f4b0ea266934ef8f75de319aac8b348c2956610cfa2e60bb, M dfc7168c1b18f95121ba93772e57aa72f9f0b1ee17d3f6cd71c0118a4ea0bf75. M private unknown; old0.94862 never transferred.
- Research gate after ALL5folds: pooled delta>=20ppm, macro>=10ppm, >=3 positive folds, worst>=-50ppm. Failure blocks candidate export; never retune to rescue failure. Passing is not evidence of higher private.
- SMOKE CPU only, smoke_inputs only, <=4096 train/512test, one fixture seed42, two outer/inner folds, <=300s. Original GPU learners NOT_RUN locally. Explicit synthetic feature-only endpoint fixtures test orchestration; scalar optimizer and exports are real. Gate unevaluable in smoke.
- Existing workspace has no git repository; no worktree/commits. Write only notebooks/, outputs/, reports/.

## Review Focus

1. Global OOF relabeling leakage: fresh complete recipe fit per scope; query labels physically absent.
2. Raw decimal strings: scope CSVs slice dtype=str, preserving token lexemes and ordered columns/IDs.
3. Resume across scopes/env/code: context identity and every used payload SHA; no arbitrary resumed code execution, no NB37 global-cache import.
4. Partial/stale exports: incomplete folds never pass; candidate removed before new run, atomic final commit; default exact baseline.
5. Source adapters: reversible operational edits only; count/fold hash and historical quality guards adapted to scope; model functions unchanged except path resolvers/thread cap.

## Task 1 — controller/scalar/scope contracts

- [x] Write failing behavior tests for bounded convex optimizer, label invariance of scope queries, lexeme preservation, disjoint scope scheduling and incomplete gate.
- [x] Implement runtime controller functions and confirm tests GREEN.

## Task 2 — original-source adapters and authenticated resumable workers

- [x] Add failing tests for scoped paths, source function parity, per-scope cache rejection, corruption/unknown-cache rejection, budget-before-fit and safe recovery.
- [x] Embed original cells unchanged, generate reversible operational adapters, execute jobs in subprocess; atomically commit native predictions and compact only after committed final query vector.
- [x] Validate adapter AST/parity and generated worker without fitting GPU algorithms locally.

## Task 3 — one standalone notebook and handoff

- [x] Build notebooks/38_Regularized_C68_M_Blend_Nested.ipynb with all source/controller/worker logic embedded, config and Vietnamese guide.
- [x] Fresh process run via notebooks/run_smoke.py; independently read all CSV/OOF/fold/ZIP outputs and compare math, IDs, exact reference.
- [x] Independent read-only review; reproduce substantive findings as failing tests, fix, rerun targeted suite and fresh smoke after changes.
- [x] Save verification.json, report, actual scope coverage, command/timing and experiment log. Return one notebook and manual Kaggle instructions.

## Execution ledger

- User approved implementation. Root implements inline; reader agent supplied raw-decimal scope warning. Source notebooks/CSVs unchanged.
- Interface: controller emits lexical train/query CSV + expected scope context; worker consumes only these and embedded source, returns query predictions + hashed cache manifest. Final combiner consumes numeric endpoint arrays, never internal legacy metaOOF.
- Tasks1–3 complete:21behavioralchecksPASS; freshsmoke5.070s; independentdeliveryreadbackEXIT0. Details and honest algorithm coverage in reports/42_NB38_Kaggle_Handoff_20261208.txt and outputs/38_regularized_blend/verification.json.
- Fresh reviewer found four substantive issues; reproducedRED andfixedGREEN: IPythonmodulecompilation,hard-killlatestloosemanifestrecovery,Mnativeprecision,candidatecommitrollback/ERRORstatus. Reader findings stalecandidate restoration/metricsindex fixed with regressions; completed-cachehit CSV cleanup fixed. No remaining reviewer blocker reported, no GPU claim.
- Ruling: original FULL learners are intentionally not smoke-trained because real torch/pytabkit/interpret/CatBoost dependencies and GPU are unavailable locally; synthetic endpoint fixtures cover orchestration only. RealFULLalgorithm/GPUnative replay must be checked by owner onKaggle, never represented asPASS here.
- Ruling:40complete recipejobs/1260nativeunits and multipleKagglesessions are accepted implementation costs of honest nested evaluation. Production reuses exact C68/M CSVs to avoid another fullrecipe run. Gate checks historical reused folds, not a new pristine holdout; passing can still fail private.

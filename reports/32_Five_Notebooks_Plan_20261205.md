# Five notebooks with a new shared baseline

User explicitly requests five notebooks, first run before the other four, and no reuse of old H30 cache. This overrides the project default of one notebook per handoff. Existing reference notebooks and A/B/C predictions stay unchanged. Root is sole writer; other agents review read-only.

Design: NB1 computes a fresh control and H30 hierarchy direction. Its completed Output is the only shared training artifact required by NB2 atomic, NB3 constrained meta, NB4 native CatBoost and NB5 quantile. Each file embeds identical model/common runner code; only operational direction settings differ. New code identity rejects old caches. NB1 stores control query logits and cross-fitted fit offsets; dependent residual directions rebuild features but skip unchanged dense GLM fits. H32 uses CPU and shared arrays, with no pillar fits. All output predictions remain four-pillar logits until saved calibration/meta is applied.

Protocol: original nested outer5/meta5, inner5/deeper4, seeds42/137, scale .8/1/1.25, and 70/30 hybrid. Same IDs/folds/seeds between control and candidate. Training-label transformations stay within their original nested training partitions. No matched A/B/C OOF or Private improvement is claimed. SMOKE CPU uses 2048 train/512 test, two folds, seed42, rounds4/quantile3, at most300s per notebook. Scores from SMOKE cannot select a direction.

Inputs: NB1 official competition only; NB2–NB5 official competition plus completed fresh NB1 Output. Each training notebook may additionally attach its own most recent Output to resume. A/B/champion CSVs and old h30_result are not required. Explicit source directory settings and candidate listing prevent the previous nested-folder ambiguity. Identical shared and current data hashes are mandatory; training clients match original package/GPU environment, while H32 may read on CPU.

Checkpoint: compact, atomic per-scope files, no repeated inner-ID arrays or repeated ZIP copies. A run starts uncached work only within a conservative wall-clock admission budget and optional new-scope cap. PARTIAL output contains resume instructions and no final candidate submission. This is a cooperative bound, not a guarantee that an individual fit always finishes before Kaggle's limit. Dependent notebooks reject incomplete NB1 before fitting. Save final bundle once on stop/completion, with manifest state and timing log.

Implementation plan (native execution; user already specified structure):

- [ ] Add behavioral RED tests for fresh dependency contract, cache integrity, selected-only fits, offset reuse and budget/resume. Synthetic control-flow fixtures are labeled separately from real CPU model runs.
- [ ] Reuse source model functions, extend design with validated optional saved offsets, and implement compact paired scope store/common resumable runner. Do not change model parameters or feature definitions.
- [ ] Generate five self-contained notebooks with explicit config and input/output instructions; export baseline artifacts/control data once from NB1.
- [ ] Run all five from fresh bounded CPU processes in dependency order; read back CSV IDs/range/order and complete OOF/fold metrics. Check untouched columns exactly, control consistency, no H32 pillar fits and source contracts.
- [ ] Review all code for leakage/ID/path/self-containment, fix demonstrated findings, rerun affected tests, package five notebooks and a short run guide. FULL/GPU/actual runtime/Private remain unrun.

Review focus: partial baseline must fail before fit; CPU H32 must not require GPU; NB2/NB4 must not silently retrain shared dense GLMs; resume must check cached hits before applying new-work cap; control copied across environments must not be re-labeled; cached payload IDs/y/feature fingerprints must match current official CSV order; partial OOF never labeled complete; production refit kept separate from evaluation.

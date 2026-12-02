# M3.1 real integration implementation plan
Publication update (2026-12-02): implementation/experiments/backup are complete; the user subsequently authorized committing and pushing this delivery. The original no-push execution boundary below is historical.


> Execution: inline, as explicitly requested. Continue authorized work through engineering pilot and development/validation research; no GitHub commit/push this round. Original src/M2/M3 V1 and frozen evidence remain unchanged.

**Goal:** Obtain real V2 GPU integration, matched-chunk equivalence/cost evidence and an honest algorithm benefit assessment, with official-test images prepared but no confirmatory inference.

**Architecture:** Extend the versioned research/m3_1 namespace only. A validated CLI wraps the existing real models, fixed scorer and directed cache; an immutable execution specification binds seed, split, method, rule, forced routing and calibration. Run the six development images under fixed, forced and exploratory paths before collecting further dev/validation candidates. Online code never loads GREEN/reference labels.

**Tech Stack:** Existing Python3.11/PyTorch2.6/Transformers4.53.3 environments and locked BF16 MedGemma, FP32 DeBERTa, isolated FP16 GREEN. No dependencies, weights, global environment or base modifications.

## 1. Inspect and repair provenance

- [x] Verify local4180ffd state and server existing environments/models; query live GPU resources, never stop others.
- [x] Inspect actual M2 records; observed all60 group calls use batch_size1, auxiliary groups have10 chunks of1. Check per-chunk score_collection before correcting metadata.
- [x] Create `research/m3_1/supplement.py`: replay only text candidate subsets using original clustering and saved directed judgments; let real NLI supply every missing relation until complete. Save complete new judgments/timing/errors separately; never guess a count of3.
- [x] Correct current provenance descriptions with a dated erratum; keep old candidate/log files intact. Write completed-replay output separately.

## 2. Finish executable V2

Files: extend `research/m3_1/{engine,sampler,v2}.py`; add `runtime.py`, `run_gpu.py`, `calibration.py`, `tests/test_m31_runtime.py`.

- [x] Add tests for config/model lock rejection, method/forced/probe/seed/split fingerprint sensitivity, calibration binding and no-test input gate.
- [x] Add route policies `force11`, `force21`, exploratory probe stability and a no-probe simple rule; forced paths labeled engineering_only, answers unverified without valid calibration.
- [x] Retain actual Token IDs, effective LogProb and image/perturbation hashes per candidate. Use original fixed.py at5/5 and10/10 and assert score/support differences <=1e-6; save both results.
- [x] Add CLI with config, frozen manifests, seed/method, shards, resource thresholds, paths, output/partial failures and strict artifact verification. Recheck BF16 tensor operations and CUDA free memory before loading; load only approved locked local models.
- [x] Bind execution specification/source/manifest/protocol/model/seed to calibration. Keep sampling identity separate so methods share chunks while method-specific calibration cannot be substituted.
- [x] Run CPU tests and preserve raw logs; upload an isolated source snapshot under approved project outputs, not over old deployed src.

## 3. Real six-image engineering pilot

- [x] Freeze first6 development IDs in existing manifest order and seed42, record selection without labels. Run F11C/F21/F21C, D2C-force11/D2C-force21 and exploratory D2C, plus a no-probe control. Rotate condition order per image on the same GPU pair.
- [x] Verify actual seed, overlapping Token IDs/LogProb/image hashes, equivalent semantic IDs/fixed scores, cache/no-cache equality and stop-vs-unverified separation. Save failures and correct causes; never replace failed real output with fixtures.
- [x] Record generation/perturbation/NLI/probe/scoring/route/write costs, calls and both GPUs' peaks. Forced engineering routes are excluded from algorithm efficacy claims.

## 4. Algorithm study and calibration

- [x] Only after pilot passes: collect development/validation full candidates with reusable5/11/21 checkpoints. Use predeclared seeds42/20261201/20261202 as resources permit; record completed scope rather than imply all seeds completed.
- [x] Run GREEN only offline, reusing a prior score only for an identical question+primary-answer hash. Evaluate probe/no-probe rules using dev/val only; freeze selected rules before online reruns. Preserve negative results if no useful rule exists.
- [x] Calibrate by actual stopping path with original0.2 target; retain None when unattainable, count independent images rather than seed rows. Compare raw, calibrated and actual decision metrics separately.
- [x] Measure selected dynamic methods online against strong matched-batch fixed methods on development/validation; saved-candidate budget replay is not latency.

## 5. Official-test audit and delivery

- [x] Add `research/m3_1/audit_official.py`: read image/question inputs only for audit, group exact duplicates, compare near duplicates against development/validation/old internal/quarantine; save image-only contact sheets and deterministic question selection, with ambiguous groups quarantined.
- [x] Do not run official-test generation, GREEN or threshold tuning. Publish aggregate audit and protocol readiness, with patient independence unknown.
- [x] Update IMPLEMENTATION_STATUS and real result reports with completed/failed/unavailable work. Preserve V1 hashes and original results. Take back evidence with SHA checks. No GitHub push without subsequent authorization.

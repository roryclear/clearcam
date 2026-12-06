# ClearCam PT 18 — Accuracy evidence and release decision

**Numeric live release (G2): NO-GO.** The ideal projected-geometry checks passed. Neither experimental filter beat medium One Euro on the frozen synthetic jitter criterion. Physical fixture and human reference gates were **not measured**; no motion, side, device, or pipeline is qualified for live numeric promotion. Keep `PT_FILTER_EXPERIMENT` off and the existing measurement path unchanged. This is educational prototype evidence, not clinical validation.

Run: 2026-12-06, `clearcam-pt-upgrade`, baseline `5e71e18aa06c655b25eec344cab21981a64e0b2b` (PT 17), Windows/Node `v24.23.0`. No model, threshold, settings, capture, or production code changed. Criteria and intended use: [accuracy protocol](../ACCURACY_VALIDATION_PLAN.md) and [roadmap G0–G3](../IMPLEMENTATION_ROADMAP.md#classroom-release-lanes-and-gono-go-gates).

## 1. Synthetic results — geometry, temporal filtering, and comparator controls

### Ideal projected stops (software gate: PASS)

The [synthetic stop probe](pt18/projected-stops.mjs) scores all eight shoulder, elbow, knee and trunk–thigh triplets, using 0/30/60/90/120/150/180° **interior** stops, different left/right inputs, landscape 1280×720 and portrait 480×800 pixels, and identity, rotated, and rotated-and-reflected layouts. It passes normalized landmarks into `computeFrameAngles` in `projected_2d` mode at threshold `0.55`. Truth is the generating pixel-plane angle; there is no time alignment or frame exclusion.

- **336/336** finite angles passed the ≤0.02° absolute-error gate; max error **0.00° at the app's 0.01° output resolution**. No swapped output in the 336 per-side angle checks. **192/192** invalid triplets returned no angle/source (coincident ray, missing point, low visibility, or low presence), with the other side unchanged. These scripted checks are not independent setups or people.
- In the separate oblique synthetic control, projected truth was **63.43495°** (measured **63.43°**); generating world truth was **45.00°** (computed **45.00°** from the supplied world landmarks). The difference is projection, not a pose detector error. An intentional square-aspect substitution failed the right-knee stop at **72.01° vs 60.00°**.

### Frozen temporal holdout (PT 17 rerun)

The [frozen configuration](pt17/frozen-config.json) and [predeclared gates](pt17/PROTOCOL.md) were reused without tuning. The rerun reproduced the [full held-out result](pt17/held-out.json) exactly (SHA-256 `243def251557d3f700ef84a3eadcdd9bd6a98dd3cd64f26ee719a614979d7a38`). This is the original development-disjoint split for PT 17 configuration selection, not a second independent holdout: 20 seeds (`101`–`120`) × four conditions = 80 paired traces, separate from 20 development traces. All arms score the same analytic projected **right knee interior** angle on the same synthetic clock. Fixtures bypass inference; the One Euro arm represents the shipped medium temporal stage with a shared validity mask, not the entire browser Auto path.

| Condition (20 repeats each) | Valid / observable / scheduled frames | Bias / MAE / RMSE (°) | Per-trial frame MAE range (°) | RMS jitter / max trial SD (°); adjacent pairs | Peak MAE (°); matched / eligible / attempted | Abs. crossing lag median / p95 (ms); matched / eligible / attempted |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Still | 1640 / 1680 / 1680 | −0.07 / 1.01 / 1.26 | 0.69–1.53 | 0.70 / 1.81; 1500 | — | — |
| Fast | 2333 / 2373 / 2373 | +0.00 / 1.89 / 2.58 | 1.66–2.29 | 0.77 / 2.03; 560 | 1.13; 40/40/40 | 11.1 / 21.6; 80/80/80 |
| Irregular cadence | 2410 / 2450 / 2450 | +0.03 / 1.87 / 2.56 | 1.65–2.20 | 0.81 / 1.87; 600 | 1.19; 40/40/40 | 8.9 / 19.1; 80/80/80 |
| Gaps | 1789 / 1949 / 2373 | +0.06 / 1.77 / 2.40 | 1.54–2.15 | 0.99 / 2.00; 400 | 1.12; 20/20/40 | 13.5 / 20.9; 40/41/80 |

Table is **medium One Euro**; [all four arms](pt17/README.md#held-out-20-seeds--4-conditions-80-paired-traces) include raw, bounded Kalman and adaptive. Error uses native accepted samples with no waveform shift, prediction or gap filling. Jitter uses adjacent accepted samples in the annotated stationary window after 250 ms. Timing uses first direction-matching half-excursion crossings, interpolated only between valid adjacent samples ≤50 ms apart. Positive signed lag means later; the baseline signed medians were also +11.1/+8.9/+13.5 ms for fast/irregular/gaps. This is trajectory delay, not capture-to-display latency. Seed ranges describe synthetic variation, not within-person test–retest or confidence intervals for a human gate.

- **Suppression and failures:** Each arm withheld **424/424** unsupported gap slots: 384 blackout, 20 low-confidence knee, 20 injected outlier. The baseline withheld another 160/1949 otherwise observable gap slots for warm-up/recovery (60 filter resets); valid coverage was **91.79% observable**, **75.39% of all scheduled**. The other conditions each withheld 40 warm-up slots. Of 40 attempted gap peaks, 20 were independently ineligible; of 80 gap crossings, 39 were independently ineligible and one eligible crossing was missed (seed `119`). None was imputed or scored as zero error or zero delay.
- **Candidate gates: FAIL for both.** Against the paired jitter ratio limit ≤0.90, Kalman measured **3.347×** and adaptive **1.878×** versus One Euro. Kalman also failed absolute jitter in all four conditions and relative peak error in fast and gap trials. Adaptive passed the other synthetic checks, with lower median crossing lag but a higher irregular-cadence p95 than baseline. Neither is eligible for promotion. Do not retune on these published traces.

### Legacy noisy squat regression (development only)

The [legacy CLI output](pt17/legacy-accuracy-bench.json) reproduced all 50 yaw/pipeline cells. These are five development seeds × five yaw angles (0° side to 90° front), 522 frames and six attempted squats per trace: 25 unique traces, 2610 frame opportunities and 30 attempted squats per yaw, reused across the ten pipelines. It compares finite estimates at the same sample times to the **generating world knee angle**, not to independent projected truth. Best/average side selection is not a fixed-side comparator. MAE below was calculated from the exported `runPipeline` per-seed MAE, with equal seed weights; the CLI itself emits RMSE, bias, peak error, jitter, rep error and finite coverage.

| Example regression arm | Yaw | Frame MAE / RMSE (°) | Standing RMS first difference (°) | Total counted / 30 |
| --- | ---: | ---: | ---: | ---: |
| Filtered 2D, best leg | 0° | 2.54 / 3.18 | 1.12 | 30/30 |
| Filtered 2D, best leg | 45° | 10.39 / 13.37 | 1.04 | 5/30 |
| Filtered 2D, best leg | 60° | 17.55 / 22.98 | 0.97 | 0/30 |
| Filtered 2D, best leg | 90° | 33.78 / 45.33 | 0.65 | 0/30 |
| Yaw EMA blend, best leg (legacy bench) | 0° | 2.55 / 3.18 | 1.12 | 30/30 |
| Yaw EMA blend, best leg (legacy bench) | 60° | 10.48 / 13.37 | 1.64 | 30/30 |
| Offline raw blend + zero-phase 4 Hz | 0° | 1.80 / 2.20 | 0.50 | 30/30 |
| Offline raw blend + zero-phase 4 Hz | 60° | 10.35 / 13.21 | 2.06 | 29/30 |

Every legacy cell had finite estimates at every slot; that is not evidence of suppression or usefulness. The 90° 2D output was relatively quiet but missed all counts while having **79.52° peak MAE** against world truth. The 60° blend counted all repetitions but still had **13.37° frame RMSE** against world truth. Count totals are not independent event matches. Offline smoothing is noncausal, so its jitter/error cannot qualify live lag or recovery.

### Comparator control (not reference evidence)

Ran the [protocol's worked `.mot` control](../ACCURACY_VALIDATION_PLAN.md#6-manifest-and-exact-commands) using actual temporary **synthetic** files, `--source live --lag-ms 300` and `knee_angle_r:rightKnee:flexion`. One trial, 351 native samples per stream at 40 ms cadence: **1401** 10 ms interpolated pairs, **−3.00°** signed interior bias and **3.00°** MAE/RMSE. Three of three app-detected peaks paired with zero exclusions (app/reference **102/105, 92/95, 82/85°**). The CLI marked all three low confidence; this control demonstrates transform/alignment plumbing, not tracking or independent event validity. The +300 ms was **supplied** as a clock correction, not a measured movement delay. Comparator output SHA-256 `9c51253673509b4980b9bf495bba121b1d6480a142f93813c9489211072e317d`. No participant media were used. The CLI grid and app-detected windows are not the primary native-frame/independent-label protocol.

## 2. Known-angle physical fixture — not measured

**0 approved physical fixture setups, 0 scored holds and 0 timed hinge trials available**. No calibrated angle instrument, stop/uncertainty record, source-pixel triplet digitization or approved fixture package was supplied. The software stops do not establish camera/fixture readback, 2–4 s hold jitter, repositioning repeatability, physical timing, or unsupported-frame suppression. Reopen with the [checked stops and consecutive independent setups/holds in §2](../ACCURACY_VALIDATION_PLAN.md#2-reference-tiers-report-separately), including instrument uncertainty and separate known-to-digitized vs digitized-to-computed comparisons.

## 3. Human reference — not measured

**0 approved paired RGB trials, 0 eligible participants, 0 matched native frames/endpoints.** No authorized trial directory or paired paths (`TRIAL_DIR`, `KL_SESSION_JSON`, `KL_REFERENCE`), reviewed release permissions, independent labels, or compatible synchronized instrument exports were provided in the handoff, attachments or checked-in protocol inputs. Existing synthetic manifests, unrelated paper/dataset results and the historical Kinect count-only probe in [validation notes](../../validation.md) cannot fill those denominators. The conditional real `validate.mjs --source offline` comparison was **not run** (no exit code); neither was the protocol's primary authorized `--source live` pairing. Error, LoA, confidence bounds, repeatability, jitter, alignment residuals, crossing/event timing, coverage and suppression for this tier are **not estimable**, not zero.

**Release disposition:** Keep live numeric/classroom measurement (**lane M**) off: front M02 shoulder abduction, side M01 shoulder flexion, side F02 squat, and side F01 chair rise are all **not measured / not promoted**. M03 elbow and M04 seated knee remain protocol/teaching examples, not new live claims. No G1 actual-kit or G3 strict-local/consent evidence was obtained; this does not authorize qualitative volunteer camera (**lane V**) either. Retain camera-free teaching (**lane T**) as the candidate fallback, subject to its separate rehearsal and release checks. Before reconsidering M, obtain approved private paired data with matched side, view and angle convention, frozen configuration and roster, independent sync/rater/event/visibility records and the named instrument reference; score native denominators per stratum against all [§1 limits](../ACCURACY_VALIDATION_PLAN.md#1-endpoints-and-acceptance-limits). Keep files and permission records outside Git; publish aggregates only.

## Verification

Commands from repository root (`app=apps/kinelab-motion`; `evidence=$app/docs/clearcam-upgrade/evidence`):

| Command / check | Observed outcome |
| --- | --- |
| `node "$app/bench/accuracy-bench.mjs" --json` | Exit 0; 50 finite cells, deep-equal to the committed legacy JSON. |
| `node "$app/bench/filter-bench.mjs" --split held-out --config "$evidence/pt17/frozen-config.json"` | Exit 0; reproduced the committed holdout; 80 paired traces, both candidates failed. |
| `node "$evidence/pt18/projected-stops.mjs" --wrong-aspect-control`, then without that flag | Expected exit 1 on incorrect aspect; exit 0 with the correct source dimensions. |
| `node --test --test-reporter=tap "$app/tests/validation.test.mjs"` | Exit 0; 20 passed (includes CLI synthetic offset recovery). |
| `node --test --test-reporter=tap "$app/tests/synthetic-benchmarks.test.mjs" "$app/tests/frame-angles.test.mjs" "$app/tests/angle-calculations-3d.test.mjs"` | Exit 0; 34 passed. |
| `node --test --test-reporter=tap "$app"/tests/*.test.mjs` | Exit 0; 291 passed, none failed, skipped or cancelled. |
| Worked `.mot` control in protocol §6 | Exit 0 on the CLI and output assertions, injected values recovered as above. |
| `python -u "$app/serve.py" 4173`; `node "$evidence/pt14/smoke.mjs"` and the PT 15 and PT 16 counterparts | HTTP 200, all three scripts exit 0 on Chrome `158.0.8127.108`, no page console errors. Verified source/side/replay labels; occlusion, recovery, stale/invalid clock and draw-only prediction, one complete rep and no interrupted-attempt counts; front/side confirmation, oblique/wrong-side/crop rejection and recovery. Used disposable profile, fake camera/permission and injected SDK output per [PT 16 reproduction](pt16/README.md#verification). Both ports closed after teardown. No physical camera, model inference, matched runtime or clinical evidence. |

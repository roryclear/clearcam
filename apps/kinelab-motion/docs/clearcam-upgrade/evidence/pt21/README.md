# PT 21 — Observable chair-rise cycles (F01)

Open **Camera setup check → Explore the camera-free chair-rise lesson** in KineLab Motion. The [lesson](../../../../teaching/sit-to-stand.html) shows the chair, anatomical left nearest the lens, continuous framing from seated through upright and back, and the count and phase at a selected source frame. It runs only on the built-in synthetic traces. The registered live exercise and recorded-session analysis do not opt in; `PT_CLASSROOM_2D` remains off. Squat and the rest of the exercise catalog are unchanged. Reach, step initiation, gait and weight shift remain in the [feature matrix](../../PHYSICAL_THERAPY_FEATURE_MATRIX.md).

## Observation and scoring

- A fixed, level side view and a stable armless chair are setup cues, not automated safety checks. Confirm the chair by eye. The existing setup logic checks for a visible head landmark and near-side shoulder, hip, knee, ankle and foot landmarks. The near-side projected knee and trunk–thigh angles use intrinsic source pixels, not preview coordinates, selected Auto/3D angles or the opposite limb.
- Use the Standard preset. The synthetic observer confirms seated when internal knee ≤110° and hip ≤120°, and upright when knee ≥155° and hip ≥145°. A rise is entered above 125° knee angle after a seated hold. A return starts on the first non-upright sample after a held stand, provided it is not already seated. Initial sitting, upright and return each need ≥300 ms of compatible samples, spaced no more than 150 ms apart. A missing/invalid frame interval, view/side conflict or missing near landmark discards the pending attempt. No interpolation fills gaps. A partial rise or reversal to upright before a held seated return also discards it. Reset clears the current set, including its readout and any in-progress timing.
- The time origin is the synthetic source clock. Rise begins at the last observed seated sample before the rise; upright and seated return are labeled at the first sample of their confirmed holds. Return timing starts at the first sampled lowering pose and ends at the first sample of the held seated return. **Count and timing are published only after the final hold is confirmed.** The joint thresholds are not seat-off/contact timestamps.
- The [fixture source](../../../../teaching/sit-to-stand-traces.mjs) contains original schematic 640×480 landmarks nominally sampled every 100 ms, with literal reference labels authored from the scripted pose sequences before running the observer. The labels are not derived from detector output. They are authored synthetic references, not independently rated human video. View, tilt and visibility failures are deliberately injected; they are not tests of the real camera model or sensor.

## Observed vs annotated

**17 traces; 5 of 5 annotated cycles emitted; 0 extras or misses; 13 of 13 invalid/incomplete intervals withheld.** All 25 boundary/confirmation observations match the fixture labels at the sampled frames (max absolute difference **0 ms** on these traces only). Each final set count equals its annotated value. See [trace-results.json](trace-results.json) for all counts and millisecond boundaries, including censored intervals and reasons. The reset trace legitimately emitted a cycle before reset; the on-screen final set count and timing are cleared.

| Trace | Observed / annotated cycles (whole trace) | Rise / upright to lowering / return, observed = annotated (ms) |
| --- | ---: | --- |
| Two full cycles | 2 / 2 | 300 / 400 / 200; 300 / 600 / 200 |
| Partial, then fresh cycle | 1 / 1 | 300 / 400 / 200; no timing for the partial |
| Complete, then reset during second return | 1 / 1 | 300 / 400 / 200 before reset; 0 reps and no timing afterward |
| Hip occlusion, then fresh cycle | 1 / 1 | 300 / 400 / 200 for the fresh cycle only; no timing across occlusion |
| No-rise, unheld start/upright/return, start mid-cycle, unresolved/truncated return, clock gap/duplicate, crop, side conflict, front view and roll | 0 / 0 on each | No completed-cycle timing |

This is a deterministic regression check, not a timing-accuracy estimate. Sampling alone limits event resolution, and crossing a projected threshold can lead or lag a physical transition. Tests do not cover actual seat heights, arm use/assistance, physical contact, varied cadences, model error, perspective, other views/sides, or device-dependent capture/dropouts. No force, strength, stability, fall risk, clinical score or diagnosis is inferred. Live F01 timing/count claims still require the [G2 validation protocol](../../ACCURACY_VALIDATION_PLAN.md); no approved paired human or instrument data were used.

## Verification

Run at the repository root against PT 20 base `754acbfad9bae81358d538ac7ef296a88ed7d778` plus this change:

| Command | Observed result |
| --- | --- |
| `node --test --test-reporter=tap apps/kinelab-motion/tests/chair-rise-observation.test.mjs` | RED exit 1: initially 16 assertion failures (no observed events/censoring/gate); two added boundary cases also failed (exit 1). GREEN exit 0: 18 passed. |
| `node --test apps/kinelab-motion/tests/exercises.test.mjs apps/kinelab-motion/tests/rep-analysis.test.mjs apps/kinelab-motion/tests/regressions.test.mjs` | Exit 0: 53 passed. Expected injected quota/video errors are diagnostics, not test failures. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit 0: 328 passed; 0 failures, cancellations or skips. |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt21/browser-smoke.mjs 'C:/Users/soren/AppData/Local/hermes/cache/scratch'` | RED exit 1 for missing studio link. GREEN exit 0 in Chrome 158.0.8127.108: link, setup cues, phase and count, timing, absent/incomplete cycles, reset and reacquisition, and three viewport widths; zero camera requests/page errors, same-origin lesson resources, loopback listeners closed. This is not a physical-camera, real mobile or cross-browser check. |
| `git diff --cached --check` | Exit 0 before the local scoped commit. |

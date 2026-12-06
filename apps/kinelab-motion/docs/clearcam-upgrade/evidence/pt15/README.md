# PT 15 — Measurement validity and recovery

## Live contract

`src/tracking/measurement-gate.mjs` emits a `MeasurementFrame` for each inference observation: stream epoch, frame ID, intrinsic dimensions, frame time and clock, a frame-level reason, per-joint `{ value, reason, source }`, vetted landmarks, and a separate counter reason/side. The extrapolated skeleton remains a drawing; angle arcs and labels use the observation geometry and the same withheld values as the numeric UI. The tracking status and missing-angle rows show text, not just color. The status is a polite live region.

- Unusable clocks, older/duplicate observations, frame gaps over 400 ms, and loss withhold dependent values. The render-loop watchdog clears the last reading if camera callbacks stall. MediaPipe can still receive a monotonic timestamp, but a repaired time does not become a valid measurement. Pose/view history does not carry through those interruptions.
- Missing, low-confidence, clipped, held-outlier and geometrically degenerate observations withhold the affected angle. In a detected lateral view, comparable confidence or a reversal of the camera-side hint cannot silently switch sides. View is still a single-camera model estimate, not a calibrated plane or proof of which limb is in front.
- A withheld joint needs three consecutive acceptable observations to return. An exercise also needs three continuous usable observations and an observed starting posture before counting again. An interruption discards the unfinished attempt, not previous counts. An incompatible estimated view pauses the exercise; source-labeled legacy angle estimates remain available when otherwise usable. A never-observed view can use the legacy fallback when both needed sides are usable; it does not confirm camera setup.
- Opt-in recordings preserve `null` for withheld angles, including the raw re-analysis channel, and keep genuine zero values. Offline analysis splits at missing samples rather than interpolating them. There is no new persisted provenance or schema migration; frame-level or counter interruptions use the existing `tracking-lost` status. Existing interior-degree and replay source conventions are unchanged.

## Evidence

| Command/check | Observed result |
|---|---|
| `node --test --test-name-pattern='missing torso\|duplicate capture\|offline analysis leaves' apps/kinelab-motion/tests/accuracy-framing-integration.test.mjs` | RED exit 1: stale yaw `0` instead of `null`, duplicate capture without an invalid-time marker, and a fabricated `158.5°` in an offline gap. All three passed in the final targeted run. |
| `node --test --test-name-pattern='collapsed raw joint' apps/kinelab-motion/tests/accuracy-framing-integration.test.mjs` | RED exit 1: held `180°` despite collapsed source geometry. Final targeted run returned `null` with reason `geometry`. |
| `node --test --test-name-pattern='three compatible' apps/kinelab-motion/tests/accuracy-framing-integration.test.mjs` | RED exit 1: exercise resumed on the first compatible observation. Final targeted run required three. |
| `node --test apps/kinelab-motion/tests/accuracy-pipeline.test.mjs apps/kinelab-motion/tests/accuracy-framing-integration.test.mjs apps/kinelab-motion/tests/exercises.test.mjs apps/kinelab-motion/tests/pose-interpolator.test.mjs` | Exit 0; 32 passed. The side-on trace covers tied confidence, an independently recovered near-side angle, a held/clipped near landmark, and rejection of a confidence reversal. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit 0; 275 passed, 0 failed, cancelled or skipped. Quota/failure diagnostics emitted by existing deliberate fault-injection tests were not test failures. |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt15/smoke.mjs` | RED exit 1: occlusion reason absent from the numerical row. GREEN exit 0: first and second good observations still withheld; third re-enables the angle. The prediction-offset fixture leaves the degree label on the observed knee, suppresses it under occlusion, and does not affect recorded values. Partial occlusion, duplicate time, and loss/recovery at depth counted no reps; the following uninterrupted squat counted one. A camera stall cleared the current angle. The 184-frame opt-in telemetry session contained missing values, `tracking-lost`, and true zero. No video or page console errors. See [browser output](smoke-results.json). |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt14/smoke.mjs` | Exit 0: 2D/3D/Auto source labels, mirror parity, unsigned recording/replay values, and row fit at 375/768/1440 px remain intact. |

Browser: `python -u apps/kinelab-motion/serve.py 4173` served HTTP 200 on loopback. A disposable Chrome 158 profile on loopback port 4742 used `--headless --use-fake-device-for-media-stream --use-fake-ui-for-media-stream`; the smoke injected synthetic poses at the SDK boundary. Both processes were stopped (curl exit 7 on both ports).

## Remaining scope

PT 16 owns calibrated framing/readiness and explicit operator setup/view confirmation. This card adds no dependency and enables no classroom mode, roll-correction beta, or persisted provenance. Verification is synthetic; it does not establish real-model performance, human angle accuracy, physical camera setup, multi-view calibration, clinical validity, or screen-reader compatibility.

# PT 22 — Observable single-leg stance (P06)

Open **Camera setup check → Explore the camera-free single-leg stance lesson** in KineLab Motion. The [lesson](../../../../teaching/balance.html) uses original diagrams, not a camera. It shows which frames start, extend, end or invalidate an observable interval. It has no numeric hold display or challenge. The live `Single-Leg Balance` selection remains registered, but the timer and stance telemetry are unavailable on selection, incoming camera observations and reset. Other exercises, joint-angle tracking and saved session behavior do not opt in. No flags or dependencies were added or enabled. Head/trunk alignment, shoulder/pelvic symmetry and sway remain in the [feature matrix](../../PHYSICAL_THERAPY_FEATURE_MATRIX.md).

## What counts

- Use only explicitly annotated synthetic frames: fixed, level front view, both feet and the floor visible, hands and potential support observable, and no annotated support touch. The observer checks head, shoulders, hips, wrists, knees, and both ankles, heels and toes for current in-frame coordinates with confidence ≥0.55. A pose cannot attest to support or ground contact by itself.
- The three same-name foot landmark pairs must agree with the authored foot label. For a raise, all three projected heights must differ by at least 5.5% of image height toward the same side; for the annotated two-foot start/return, their differences must be at most 2.5%. These are schematic consistency checks, not estimates of ground clearance. Annotation supplies front view and fixed framing; existing device guide bounds (absolute roll <3°, pitch <8°) are applied to the supplied tilt, not measured by this lesson.
- Require a visible two-foot start. On a continuous same-side raise, count only source time from the first raised sample to the most recent one. A supported annotation of foot return ends the interval without crediting any time between the last raised sample and return. No extrapolation, interpolation or per-frame rounding. A single raised sample has no completed interval.
- Missing/invalid source time (including gaps >400 ms), occlusion, clipping/confidence loss, obscured or touched support, ambiguous foot evidence, setup mismatch and side swap clear active and previous timing. Reacquiring the raised pose does not restart it. Wait for a new observed two-foot start. Reset clears the clock and readouts as well as any pending interval.

## Observed vs. authored reference

The [fixture](../../../../teaching/balance-traces.mjs) is an original 640×480 schematic with nominal 100 ms spacing, authored foot/support/setup labels and no participant media. SHA-256 at verification: `0395629bab28d8d12ff7caeab5f0b8f573b02efb6c03fdc05b3b098c306a735e`. Tests expect literal timestamps and durations from the authored timeline. Camera/view changes are injected annotations, not camera calibration or model challenges.

| Synthetic examples | Reference and observed result |
| --- | --- |
| Visible lift and return | 100–3100 ms raised, anatomical right stance side; **3.000 s** observed. The frame at 3200 ms ends the interval; the additional 100 ms is excluded. |
| Hidden foot, unobserved hand support, visible support touch, roll, oblique view | All **5/5** interruptions clear active and prior timing. The raised frame at 400 ms stays ineligible. The separate 600–700 ms hold contributes **0.100 s** after the visible two-foot start at 500 ms. |
| Mid-hold reset | Reset clears active/best/last values. The following raised frame stays ineligible. After a fresh two-foot start, the separate hold contributes **0.100 s**. Reset of completed timing is also tested. |

[Eight raw diagnostic rows](trace-results.json) match a fresh test run. Additional negatives cover missing level/view, pitch, camera motion, floor crop, held/lost/low-confidence landmarks, toe disagreement, unknown foot return, missing/duplicate/backward clock, side switch and a lone raised sample. The matched 3.000 s is an exact fixture result, **not** a human timing-accuracy estimate. Pose projection cannot establish contact, loading, stability, center of pressure, fall risk, safety or diagnosis. No sway proxy is shown.

## Verification and release decision

Base: `c95fdca32e6ba1097e8d9172f00f279cf59ca794` on `clearcam-pt-upgrade`. Node v24.23.0, Windows, local synthetic source clock; no inference delegate, participant camera, video upload or external service.

| Command | Observed outcome |
| --- | --- |
| `node --test --test-reporter=dot apps/kinelab-motion/tests/balance-observation.test.mjs` | RED exit 1: 28 expected assertion failures. Three more confidence/toe/completed-history cases each also failed before implementation (filtered TAP, exit 1). |
| `node --test apps/kinelab-motion/tests/balance-observation.test.mjs` | GREEN exit 0: 31 passed. Fourteen independently removed or changed guards each tripped an intended assertion in temporary in-memory mutation runs; no working-tree edits. |
| `node --test apps/kinelab-motion/tests/exercises.test.mjs` | Updated live hold test RED exit 1 on `0 !== null` in the filtered run. GREEN exit 0: 7 passed. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit 0: 359 passed, 0 failed/skipped/cancelled. |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt22/browser-smoke.mjs 'C:/Users/soren/AppData/Local/hermes/cache/scratch'` | RED exit 1: live selection displayed `00` instead of unavailable. GREEN exit 0 in local Chrome 158.0.8127.108: studio selection/reset, lesson link, keyboard scrub, return, occlusion, known/unknown support, tilt/view, reset and fresh start; no horizontal overflow at 375/768/1440 px, 0 camera requests and page errors, lesson resources same-origin, both loopback listeners closed. |
| `git diff --cached --check` | Exit 0 before the scoped local commit. |

**Disposition: camera-free nonnumeric lesson only; defer live timing.** The state machine passed its synthetic cases, but visibility and support labels were authored, not obtained from a camera. No real camera/model, physical mobile/cross-browser, or paired human/reference data were measured. Reopen only with an approved fixed-front protocol and independently synchronized foot-off/return and hand/foot-support labels, including hidden support and varied clearance, camera distance, view and device. Reverting the observer/lesson must not restore the unqualified legacy live timer.

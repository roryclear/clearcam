# PT 20 — Standing front shoulder abduction teaching workflow (M02)

Open **Explore the camera-free shoulder ROM lesson** below the studio’s camera setup, or open [`/teaching/shoulder-rom.html`](../../../../teaching/shoulder-rom.html) on the local app server. The page runs a built-in synthetic lesson, not the live camera, tracker, recording or settings path. The shipped live exercise counter is unchanged, and no experimental feature was enabled. This work leaves PT 18/19’s actual-kit and live numeric gates unchanged.

## Observations

The lesson uses one fixed front setup; one anatomical side raises at a time. The side stays tied to the source landmark IDs when the diagram is mirrored. The freeze-frame highlights shoulder→elbow and shoulder→same-side hip; projected angles use source pixel proportions. The scrubber steps through original synthetic observations, including the cropped elbow; it does not interpolate a gap.

| Synthetic example | Observed result |
| --- | --- |
| Complete anatomical left | 10° rest, 105° peak, 95° rest-to-peak excursion |
| Complete anatomical right | 10° rest, 80° peak, 70° rest-to-peak excursion |
| One elbow leaves the frame at the first peak sample | Attempt and paired comparison withheld, including when scrubbing to the next visible frame |
| Trace ends on first arms-down sample | Return insufficiently observed; both summaries withheld for this selection |
| Torso faces front but upper arm leaves plane | Synthetic depth cue rejects the trial; no angle or paired summary shown |
| Visible trunk tilt change | Projected unilateral excursion remains descriptive; separate trunk note; paired comparison withheld |
| Side view, seated, supine | Frontal view not verified, seated unverified, supine deferred, respectively; no degrees |

For this prototype, the code requires three stable arms-down observations at rest, near-peak support in adjacent samples bracketed by observations on the rise and descent, and three arms-down observations after lowering. A second raise, interrupted time series, missing/low-confidence point, unsuitable geometry, contradictory view or arm-depth cue withholds the attempt rather than replacing it with an estimate. Pairing requires individually eligible opposite sides with the same annotated setup, view and source dimensions, and no clear change in projected trunk tilt in either. Thresholds are software teaching rules, not normal values, clinical cutoffs or a movement quality score.

## Verification

Run from the repository root on `clearcam-pt-upgrade`. Test inputs are original synthetic landmarks; no participant media, identifiers, or third-party fixture assets were used.

| Command | Outcome |
| --- | --- |
| `node --test apps/kinelab-motion/tests/shoulder-rom.test.mjs` | Before implementation (TAP): exit 1, 19 expected assertion failures for the absent behavior. After implementation: exit 0, 19 passed. |
| `node --test apps/kinelab-motion/tests/exercises.test.mjs apps/kinelab-motion/tests/rep-analysis.test.mjs` | Exit 0; 41 passed. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit 0; 310 passed, zero failures, skips or cancellations. |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt20/browser-smoke.mjs 'C:/Users/soren/AppData/Local/hermes/cache/scratch'` | Missing studio entry link reproduced before UI implementation (exit 1, both listeners closed). Final smoke: exit 0, Chrome 158.0.8127.108 on Windows; studio entry, complete pair, preview mirror, phases, interruption, truncation, out-of-plane, unsupported positions/view, trunk cue, anatomical right and 375 CSS-pixel layout verified. The teaching document loaded resources from loopback only, made zero camera requests and reported no page errors. Both loopback listeners closed. The screenshot is written under the provided scratch directory, not tracked in Git. |
| `git diff --cached --check` | Scoped staged changes checked before commit (exit 0). |

## Limits

The workflow teaches arm elevation relative to the trunk in an image, not isolated glenohumeral ROM, pathology, strength, or why the trunk moved. The out-of-plane example uses idealized synthetic depth; a single RGB view cannot prove the arm stayed in plane. No human or instrumented reference, participant repeatability, physical camera, independent browser engine, real mobile device, seated/supine validation or live M02 numeric approval was obtained. Keep live M02 off until its separate gates pass.

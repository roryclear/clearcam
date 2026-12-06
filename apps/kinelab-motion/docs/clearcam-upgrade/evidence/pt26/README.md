# PT 26 — Local session observation summary

Open **Recordings**, select a session, and read **Session observation summary**. The summary is generated locally from telemetry. It does not copy names, identifiers, recording dates, landmarks, or media. **What is uncertain?** provides text explanations and a separately headed educational prompt. Legacy replay metrics are folded by default; the old knee asymmetry label is now just the mean absolute knee angle difference (or unavailable). Replay, deletion, JSON/CSV downloads, and the flag-off aligned comparison retain their existing controls.

## Measurement rules

- New measured frames carry `observation: { view, counterEligible }`. `view` is a current coarse torso estimate (`side`, `front`, `oblique` or `null`), not the exercise recommendation, a selected setup, smoothed yaw, or a verified camera angle. The current gate withholds stale or incomplete torso evidence. More than one observed view is reported as mixed. `mixedExercise: true` withholds movement-specific aggregation if the selected movement changes during capture. Legacy recordings are not migrated; without these checks, the summary leaves view and qualified measures unavailable.
- Coverage is **usable primary-angle frames / recorded frame entries**, not percent time tracked, all camera opportunities, or measurement accuracy. A usable frame has a valid time, compatible observed view, eligible counter frame, and a finite interior angle with exercise-selected landmark confidence at or above the existing `0.70` rep threshold. Unknown or unusable entries remain gaps. An unsampled interval greater than the existing `400 ms` measurement discontinuity limit also censors an affected rep; it doesn't create artificial frame entries.
- The rep denominator is the number of counter increments inside the recording, across resets; a pre-existing count is not a recorded repetition. A multi-step jump cannot identify an individual cycle. The summary uses the same offline analysis rows as the rep CSV, then excludes low-confidence/partial rows, cycles without a measured return, and windows with unqualified samples or timestamp gaps. The rep CSV still reports its own rows and quality fields. Summary duration and ROM are the means of the qualified subset, in seconds and interior-angle excursion in degrees. Zero new reps is only shown for a continuous qualified span without new counts. Live single-leg hold timing stays unavailable.

## Reproduction and verification

From the repository root on Windows Git Bash (Node v24.23.0):

```bash
node --test apps/kinelab-motion/tests/session-summary.test.mjs
node --test apps/kinelab-motion/tests/sessions.test.mjs apps/kinelab-motion/tests/rep-analysis.test.mjs
node --test apps/kinelab-motion/tests/*.test.mjs
scratch="${LOCALAPPDATA//\\//}/hermes/cache/scratch"
node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt26/browser-smoke.mjs "$scratch"
```

| Check | Observed outcome |
| --- | --- |
| Targeted TDD | Red exit 1: missing observation summary and recorded view. Red exit 1 for a previously rejected valid return beyond the initial posture. Final exit 0: 13 passed. |
| Session and rep regressions | Exit 0: 40 passed. |
| Full suite | Exit 0: 399 passed, no failures or skips. Includes the intentional video-play `NotSupportedError` fallback test. |
| PT 26 loopback browser replay | Red exit 1: no observation summary. The initial green attempt reached the disclosure but exposed an incorrect CDP Space key payload. Final exit 0: Chrome 158.0.8127.108 opened and closed the disclosure via Tab/Enter/Space and exposed the heading, expanded state, coverage, counts, uncertainty and separate education heading in the accessibility tree. Section reflow checked at 375, 768 and 1440 CSS px. No uncaught page errors. Legacy telemetry played and deleting it removed the summary. Aligned comparison was off by default. |
| PT 25 replay regression on the PT 26 changes | Exit 0: same two synthetic WebM inputs (SHA-256 matched the [PT 25 record](../pt25/README.md)); timed/phase seeks, chart gaps, low-coverage refusal, and legacy video/telemetry playback and deletion still passed. |

Fixtures and actual readouts:

| Authored telemetry | Coverage | Reps with complete observations | Mean duration | Mean ROM |
| --- | --- | --- | --- | --- |
| Empty | Unavailable | Unavailable | Unavailable | Unavailable |
| Partial | 41 of 42 frames | 1 of 2 recorded counter steps | 1.400 s | 75.0° |
| Valid | 21 of 21 frames | 1 of 1 recorded counter step | 1.400 s | 75.0° |

The valid CSV row uses interior `170° → 95°`, `300–1700 ms`, `rom_deg=75`. The partial fixture's dropped angle remains unavailable even though the other row meets the legacy CSV quality criterion. The existing display conversion is not used in the summary.

The browser harness starts `python apps/kinelab-motion/serve.py 4173`, uses a disposable Chrome profile, blocks HTTPS page requests, and writes `results.json` and three PNGs outside Git. Native CDP keyboard input requires the literal Space key (`key: ' '`, `code: 'Space'`, `text: ' '`), not the name `Space` as the key value. This run's outputs were in scratch directories `pt26-browser-wU17Tg` and `pt25-browser-zlIUkn`; the Node suite log was `pt26-node-suite-e9TCTM.log`.

## Limits

Synthetic fixtures only. The browser check used Chrome's accessibility tree, not spoken output in an actual screen reader. Physical-camera, mobile device, cross-browser, and clinical-reference validation were not run. View is a coarse software estimate. Angle coordinate sources are not recorded; the summary is not a cross-camera comparison, timing validation, or a clinical measurement. No new dependencies, uploads, or experimental defaults.

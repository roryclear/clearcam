# PT 17 · Filter comparison results

**Decision: keep medium One Euro on the supported measurement path.** Neither candidate passed the frozen synthetic gates. The adaptive filter lowered median absolute crossing lag on all three motion conditions but increased stationary jitter; bounded Kalman also failed the jitter limits and worsened peak error relative to One Euro in two conditions. `PT_FILTER_EXPERIMENT` is off, and neither candidate is imported by the live app. Preview interpolation, world filtering and offline smoothing were not changed.

## Evidence

[Protocol and preregistered gates](PROTOCOL.md) · [Development sweep](development.json) · [Pre-holdout config](frozen-config.json) · [Held-out results](held-out.json) · [Legacy squat benchmark](legacy-accuracy-bench.json)

The comparison used [deterministic planar landmark traces](../../../../bench/filter-fixtures.mjs) on the PT 16 base `5a087bd3dbdadec8b45d345b365ffc8360285ed9`, with the existing projected-2D geometry path and a fixed anatomical right knee. One Euro is the shipped normalized-image x/y temporal stage with medium coefficients, replayed behind a shared observation mask; it is not the entire live Auto pipeline. All four arms shared a 0.55 confidence threshold, speed-outlier rejection, and three fresh observations before publication. During loss, all arms withheld the angle; candidate and One Euro state was cleared before reacquisition. Raw means no temporal smoothing, not no validity checks. No world coordinates, rendering, or inferred values were permitted to fill gaps. All results use the same synthetic clock; no waveform alignment or fitted phase shift was used.

Development used 5 seeds × 4 conditions (20 traces), with 6 configurations per candidate and both controls. Kalman selected acceleration SD `2` and measurement SD `0.004`; adaptive selected rest/motion time constants of `80/12 ms`. Both failed development checks; the declared ranking chose the best config in each family for a single holdout evaluation, not a live default. Their development paired jitter ratios versus One Euro were 3.725 and 1.965, respectively. Before holdout, the selection and SHA-256 values were logged on the card: recipe `9b4670144935654a46a57d6d6e02637fbb54435e8b481394c87374fd2d8d2e4b`; canonical freeze JSON `1ae8bdc60cf3ba2cf054e63aab67dcaa9adfc71063a8ca865212f4664b7377b8`.

### Held-out: 20 seeds × 4 conditions (80 paired traces)

Jitter is RMS first difference during the annotated stationary portion, including for motion trials. Error is MAE (RMSE) in interior degrees at native sample times. Lag is median / p95 absolute half-excursion crossing delay in ms. Coverage is among independently observable frames. The JSON includes signed lag, worst trial stationary SD, per-seed metrics and all-attempt denominators. Dashes mean not applicable, not zero.

| Condition | Arm | Jitter ° | Frame MAE (RMSE) ° | Peak MAE ° | Lag ms, median / p95 | Observable coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Still | Raw | 4.32 | 2.47 (3.08) | — | — | 1640/1680 |
| Still | One Euro | **0.70** | 1.01 (1.26) | — | — | 1640/1680 |
| Still | Kalman | 2.31 | 1.87 (2.32) | — | — | 1640/1680 |
| Still | Adaptive | 1.31 | 1.22 (1.51) | — | — | 1640/1680 |
| Fast | Raw | 4.56 | 2.35 (2.96) | 1.91 | 6.8 / 19.8 | 2333/2373 |
| Fast | One Euro | 0.77 | 1.89 (2.58) | 1.13 | 11.1 / 21.6 | 2333/2373 |
| Fast | Kalman | 2.44 | 1.96 (2.43) | 2.27 | 6.6 / 15.9 | 2333/2373 |
| Fast | Adaptive | 1.39 | 1.85 (2.40) | 1.13 | 7.7 / 20.2 | 2333/2373 |
| Irregular | Raw | 4.55 | 2.35 (2.96) | 1.95 | 5.4 / 17.1 | 2410/2450 |
| Irregular | One Euro | 0.81 | 1.87 (2.56) | 1.19 | 8.9 / 19.1 | 2410/2450 |
| Irregular | Kalman | 2.44 | 1.91 (2.39) | 2.16 | 4.9 / 14.1 | 2410/2450 |
| Irregular | Adaptive | 1.42 | 1.87 (2.40) | 1.14 | 7.5 / 23.3 | 2410/2450 |
| Gaps | Raw | 4.63 | 2.42 (3.05) | 2.03 | 7.8 / 21.2 | 1789/1949 |
| Gaps | One Euro | 0.99 | 1.77 (2.40) | 1.12 | 13.5 / 20.9 | 1789/1949 |
| Gaps | Kalman | 2.53 | 2.01 (2.49) | 2.47 | 7.7 / 15.1 | 1789/1949 |
| Gaps | Adaptive | 1.42 | 1.75 (2.29) | 0.94 | 8.0 / 20.2 | 1789/1949 |

- **Primary gain failed:** median paired stillness RMS-jitter ratios were **3.347× Kalman** and **1.878× adaptive**, against a maximum of **0.90×**. Kalman also failed absolute jitter in all four conditions and exceeded the +1° peak-error allowance in fast and gap trials. Adaptive passed the other held-out checks; its lower median lag did not extend to lower p95 lag at irregular cadence.
- **Gaps:** zero valid measurements across 424 deliberately unsupported opportunities per arm (384 blackout, 20 low-confidence, 20 held outliers); 160/1949 otherwise observable frames were withheld during initial warm-up/recovery. Gap coverage was 91.79% observable and 75.39% of all 2373 scheduled slots. Each temporal arm reset 60 times across 20 gap trials. All matched 20/20 eligible peaks (of 40 attempted) and 40/41 eligible crossings (of 80 attempted). The remaining eligible crossing was missed, not scored as zero lag. Fast and irregular traces each had 40/40 eligible peaks and 80/80 eligible crossings per arm.
- **Release gap:** G1 matched browser/device performance, physical known-angle repeatability and G2 matched reference accuracy were not measured. Site/browser smoke checks below are not those gates. No actual pose-model inference, physical camera data, participant data, anatomical 3D or clinical claim. Do not promote or retune on the published holdout; any new experiment needs an unseen split. PT 18 can use this as the filter decision and synthetic evidence, not as a substitute for its reference tier.

## Verification and reproduction

Run from repository root on `clearcam-pt-upgrade` with Node `v24.23.0`:

```bash
app=apps/kinelab-motion
evidence="$app/docs/clearcam-upgrade/evidence/pt17"
node --test "$app/tests/filters.test.mjs" "$app/tests/kinematic-filter.test.mjs" "$app/tests/synthetic-benchmarks.test.mjs"
node "$app/bench/accuracy-bench.mjs" --json
node --test "$app"/tests/*.test.mjs
node "$app/bench/filter-bench.mjs" --split development
node "$app/bench/filter-bench.mjs" --split held-out --config "$evidence/frozen-config.json"
```

- **Red→green:** targeted new candidate tests `--test-name-pattern='measurement-filter experiment|kalman|adaptive'` failed first (exit 1, seven assertions: missing experimental implementation); widened green selection with `[Kk]alman` to include the bounds check (exit 0, eight passed). Harness selection `--test-name-pattern='filter bench:'` failed first (exit 1, two assertions: missing harness); both passed afterward. Tests exercise constant input, step response, bounds, missing/invalid timestamps, restart, outlier hold suppression, and crossing/peak scoring without filling a loss.
- **Bound check:** widening the Kalman displacement cap in memory from 0.06 to 0.6 caused only the bounds test to fail (exit 1). No source file or freeze record was changed by this negative control.
- **Final Node checks:** targeted suite exit 0 (23 passed); full suite exit 0 (291 passed, zero failed/skipped/cancelled); legacy accuracy CLI exit 0 (10 pipelines × 5 yaw cells, all metrics finite). Candidate development and held-out CLIs exit 0; both reproduced byte-for-byte. Held-out without a freeze record exits 1 as expected (usage guard only). To re-create the freeze, append `--freeze` with a new file path to the development command; it does not overwrite existing records.
- **Loopback browser:** `python -u apps/kinelab-motion/serve.py 4173` returned HTTP 200. Chrome 158.0.8127.108 headless with disposable profile, fake camera/permission and synthetic SDK observations (see [PT 16 reproduction](../pt16/README.md#verification)). `node "$evidence/../pt14/smoke.mjs"`, similarly PT 15 and PT 16: all exit 0. [PT 14 output](pt14-browser.json) verifies source labels, mirroring and replay; [PT 15 output](pt15-browser.json) verifies predicted skeleton stays draw-only, absent telemetry stays absent and interrupted attempts do not count; [PT 16 output](pt16-browser.json) verifies setup guidance and recovery. All three reported zero page console errors; Chrome emitted local extension registry diagnostics outside page execution.
- **Teardown:** both loopback ports (4173 and 4742) refused connections after shutdown.

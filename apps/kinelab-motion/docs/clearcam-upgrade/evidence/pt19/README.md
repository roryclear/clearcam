# PT 19 — One-variable input-staging comparison

**Retain the shipped path.** Fixed 480×360 staging lowered the matched CPU inference p95 by a median **7.5%**, short of the frozen **10%** minimum. It also changed both projected knee-angle series beyond the agreement screen despite identical clip coverage, and one headed GPU pair had three additional callback gaps. No runtime change, flag, package, model, device default or worker was shipped. PT 18's numeric release no-go (G2) still stands.

## Matched results

2026-12-06 on the PT 09 Alienware m18 R2 / i9-14900HX laptop, Windows build 26300 / Ultimate Performance, Chrome 158.0.8127.108 / V8 15.8.62.84. Headed GPU: ANGLE on NVIDIA RTX 4070 Laptop GPU / D3D11, viewport 1426×750 CSS px, DPR 1.5. See the [frozen protocol](PROTOCOL.md). A = Direct/native 640×480; B = Balanced/staged 480×360. Inputs were verified against the frozen SHA-256 values. Both arms used the same Full float16/1 model, SDK 1.2.3, one pose, threshold 0.55 and actual delegate within each cell. No participant inputs. Compare B to the fresh A below, not to PT 09's older timings.

**Headless Full/CPU.** Inference is the timed runner call, including staging; analysis measures the stock clip path after inference, excluding the projected-angle score calculated from retained outputs after the run. Each arm in every positive pass processed the same 180 source times, with 177 timings retained after warmup exclusion. Analysis p95 was 0.2 ms in every arm (limit 0.5 ms).

| Pair (order) | A inference p50 / p95 (ms) | B inference p50 / p95 (ms) | p95 B/A |
| --- | ---: | ---: | ---: |
| 1 (AB) | 27.7 / 31.6 | 26.1 / 28.1 | 0.889 |
| 2 (BA) | 26.8 / 28.7 | 26.1 / 28.2 | 0.983 |
| 3 (AB) | 26.5 / 29.7 | 26.0 / 28.1 | 0.946 |
| 4 (BA) | 26.7 / 31.5 | 25.9 / 28.5 | 0.905 |
| **Median paired ratio** | — | — | **0.9254 (limit ≤0.90; fail)** |

All four clip pairs gave the same projected-angle differences: **left knee 1.98° mean absolute / 8.09° p95**, **right knee 2.24° / 14.25°** versus the native-input estimate (limits 1° / 5° per side). In *each* pair each knee had 180/180 matched finite outputs, 0 A-only, 0 B-only and 0 missing in both; both arms detected the avatar in every frame. Neither arm detected a pose or emitted either projected knee angle in any of the 60 solid-gray frames. Those are meaningful positive/negative counts for these synthetic inputs, not a clinical error estimate or a generalized false-positive rate. PT 18's separate ideal geometry check reproduced 336 finite stops and 192 suppressions; it bypasses inference and cannot rescue this detector comparison.

**Headed Full/GPU.** The app reported fake-camera `capture` time in every retained stage sample; the stage endpoint is the first consuming app draw, not display scan-out. Stop ended the fake track, detached the preview, released the runner and staging canvas, and stopped new inference in all eight windows. Each retained window was 10 s after 4 s warmup, with one initialization. All completed detections produced a pose; there were zero playback drops in either arm.

| Pair (order) | A / B inference p95 (ms) | A / B capture→landmarks p95 (ms) | A / B capture→overlay p95 (ms) | A / B completed inferences (FPS) | A / B callback gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (AB) | 8.8 / 9.0 | 14.2 / 14.5 | 14.9 / 15.2 | 299 (29.9) / 300 (30.0) | 0 / 0 |
| 2 (BA) | 9.2 / 9.3 | 15.0 / 14.8 | 16.2 / 15.6 | 300 (30.0) / 300 (30.0) | 0 / 0 |
| 3 (AB) | 9.0 / 9.6 | 14.6 / 15.0 | 15.5 / 16.2 | 300 (30.0) / 299 (29.9) | 0 / 0 |
| 4 (BA) | 9.5 / 9.4 | 14.9 / 14.8 | 15.8 / 15.7 | 300 (30.0) / 297 (29.7) | 0 / **3** |

GPU median paired B/A ratios met the frozen runtime limits: **1.017** inference p95, **1.007** consuming-overlay p95 (each ≤1.10), and **0.998** completed inference FPS (≥0.95). No repeat crossed the 1.50 p95 limit. Pair 4 failed the no-added-callback-gaps guard. Callback gaps are not optical drops; playback and app draw counts use other boundaries. The render loop ran at 153.9–164.2 callbacks/s, not confirmed display FPS. The fixture loops without exact GPU frame alignment; only the seek-based CPU cell supports frame-paired output comparisons.

**Limits and disposition.** This is a measured synthetic no-win, not a verdict on other sizes, physical cameras, mobile hardware, real users, recording, energy or sustained thermals. G1 on a real kit and G2 with matched approved references were not measured here; no classroom lane is promoted. The existing synchronous main-thread path has one inference call at a time and no worker queue; the app's video-frame callback/rAF branches, GPU→CPU/model fallback and Stop generation/handle cleanup stay unchanged. Balanced remains an existing manual benchmark selector, not a default or validated alternative. Keep the current Adaptive/default device policies and the PT 18 measurement disposition.

## Why test staging first?

PT 09 measured a Full/CPU clip inference p95 of **54.8 ms** for Direct, versus **0.2 ms** for the analysis that followed. That inference interval includes SDK input staging, not just model execution; the measurements do not identify any specific canvas, model, or allocation cost. On the headed GPU, both Direct and Adaptive used 640×480 after warmup, so those numbers did not test downscaling. The lowest-scope next experiment was the **existing Balanced preset**, which stages 480×360 on the same 640×480 input. That tests the combined effect of a smaller input and its required canvas copy, holding everything else constant. It does not isolate the cost of copying from the cost of inference at that size.

| Option screened | Why not change it in this slice |
| --- | --- |
| Runtime or delegate switch | Full/GPU vs Full/CPU are distinct workload cells, not causally comparable across the PT 09 paths. Keep SDK 1.2.3, Full float16/1, automatic GPU→CPU and model-ladder initialization fallback, and the existing live auto-fallback policy. |
| Quantization/model | No matched quantized artifact or accepted reference measurements. Lite changes the model, not merely the weights' precision. A speed win cannot establish landmark/angle equivalence. |
| Bounded worker | Moving a synchronous call could improve main-thread responsiveness, not necessarily detector time. Frame transfer and graphics/runtime compatibility were not measured. No worker is wired in; any later candidate must bound work to one active plus at most one newest pending frame and dispose of superseded handles. |
| Adaptive sizing / frame skipping | The baseline did not exercise a smaller warmed input. Test one fixed size; keep the shipped subject-aware default. Existing sampling caps camera cadence without a backlog. Skipping more would remove observations and potentially shift extrema; do not combine it with sizing. |
| Allocations/render | The CPU analysis interval was small and the render loop was already faster than camera cadence on the fake GPU run. These observations do not profile allocation, GC, or drawing cost. The staging canvas is reused at stable dimensions. No basis to change renderer allocations or ownership. |
| Device profiles | The source uses Full for mobile Auto and Heavy for desktop Auto; neither this Full-only comparison nor desktop emulation qualifies a profile change. |

## Reproduce

From the repository root on `clearcam-pt-upgrade`, use the PT 18 production pin `b3cb6d64186f692f40f847ca8f8e6ddbec827c9c` with only the PT 19 evidence tooling over it. Verify `git diff b3cb6d6 -- apps/kinelab-motion/src apps/kinelab-motion/index.html apps/kinelab-motion/styles.css apps/kinelab-motion/bench` is empty. Use the [PT 09 fixture generation and digests](../../PERFORMANCE_BENCHMARKS.md#exact-rerun-git-bash-on-the-benchmark-laptop) or verified existing files. Set `$FIXTURE` to the native absolute path to that local directory and `$D` to a native absolute path to an empty Hermes scratch directory. The driver requires localhost ports 4731 and 4732 free and uses disposable individual Chrome profiles. Do not run the timed commands concurrently; they share the machine and ports.

```bash
APP=apps/kinelab-motion
E="$APP/docs/clearcam-upgrade/evidence/pt19"
ffmpeg -nostdin -hide_banner -loglevel error -y \
  -f lavfi -i 'color=gray:size=640x480:rate=30:duration=2' -an \
  -c:v libvpx -threads 1 -pix_fmt yuv420p -crf 12 -b:v 0 -deadline good -cpu-used 4 \
  -g 30 -fflags +bitexact -flags:v +bitexact "$D/negative.webm"
sha256sum "$D/negative.webm"
node "$E/run.mjs" cpu "$FIXTURE" "$D/negative.webm" "$D"
node "$E/run.mjs" gpu "$FIXTURE" "$D/negative.webm" "$D"
```

The two commands print distinct output directories inside `$D`; their `raw.json` files are the inputs to `node "$E/score.mjs" CPU_RAW_JSON GPU_RAW_JSON`. Negative VP8 SHA-256: `d7aa2fdb2bdd31a10eb7576dd3c1009051623b94e12ce1efa44bb040cc37fffb`. Chrome must be `158.0.8127.108`. CPU uses the stock clip schedule and pins CPU through the same SDK initialization boundary as the PT 09 harness. GPU verifies the fake device and fixture before Start; the optional observer check watches focus/visibility and verifies Stop through 350 ms. Neither path uses an optical camera or a mocked detector. Both paths still use the app's normal online SDK/model. Commit no media, browser profiles, landmarks, identifying data or participant angles.

## Evidence and verification

Committed [CPU raw](cpu-raw.json) and [GPU raw](gpu-raw.json) contain timings, stage labels, dimensions, counts, and only the generated avatar's projected knee angles. CPU rows are `[sourceId, mediaTimeSec, inferenceMs, analysisMs, pose, leftKnee, rightKnee]`; GPU arrays preserve the observer's timing/clock pairs. Hashes refer to LF file bytes. To audit the result without Chrome, run `node "$E/score.mjs" "$E/cpu-raw.json" "$E/gpu-raw.json"`.

| Check | Observed outcome |
| --- | --- |
| Initial `run.mjs cpu` preflight | Exit 1; rejected warmup because the SDK selected its GPU delegate despite Chrome's `--disable-gpu` flag. No samples entered the comparison. After enforcing CPU at SDK creation in both arms, a fresh profile and warmup produced the retained Full/CPU pairs. |
| Retained `run.mjs cpu` then `run.mjs gpu` | Both exit 0; loopback HTTP 200; four clip pairs plus the negative control and four live pairs; Chrome and server listeners closed after each run. |
| `score.mjs` on retained JSON | Exit 0 with `retain`: primary CPU gain, both knees in all four clip pairs, and pair 4 live callback gaps failed. |
| `node --test --test-reporter=tap` on `latency-pipeline.test.mjs`, `device-level.test.mjs`, `mediapipe-scaling.test.mjs` | Exit 0; 21 passed. |
| `node "$APP/bench/accuracy-bench.mjs" --json` | Exit 0; deep-equal to the PT 17 synthetic regression output, no null metric values. Does not test staged inference. |
| `node "$APP/docs/clearcam-upgrade/evidence/pt18/projected-stops.mjs"` | Exit 0; 336 finite, 192 suppressed, zero wrong-side outputs, 0.00° maximum ideal error at output precision. |
| `node --test --test-reporter=tap "$APP"/tests/*.test.mjs` | Exit 0; 291 passed, none failed, skipped, or cancelled. |
| `score.test.mjs` and PT 09 `live-observer.test.mjs` | Scorer red: exit 1 before it existed (expected assertion); green: six passed. Combined evidence test run exit 0; eight passed. No production implementation to retest. |

Raw SHA-256: CPU `3e95419ab306800b529aa08fd18f2766b4dde3bf59a2a91a7a5626fd3dcc2745`; GPU `dc94b25bb28e6f4dd1f5bf84d8493ef312e9ded4cb8766b59dcbead6144e87b9`.

# ClearCam PT performance benchmarks

Current regression: [PT 27 post-UX candidate vs. fresh PT 09 control](#pt-27--post-ux-candidate-vs-fresh-control).

## Baseline — pinned, unmodified application

Measured 2026-12-05 on `clearcam-pt-upgrade`. App pin: `821149313e5560cabda9fed4fbf25b347111b7e2`. The checkout consumed the [PT 08 validation protocol](ACCURACY_VALIDATION_PLAN.md) at `b9e59facb837dafae48abda6f0d725af559d977f`; its angle-trace example is **not** a video fixture. The baseline uses the pinned app (including its original clip/live harness). New scripts under `docs/` generate a local fixture, observe existing monitor calls, and verify evidence; no production code, HTML, CSS, or defaults were changed.

### Machine, workload and configuration

- **Laptop:** Alienware m18 R2, Intel Core i9-14900HX (24 cores/32 logical CPUs), 16 GiB class RAM (16,853,450,752 bytes reported), NVIDIA RTX 4070 Laptop GPU (driver 621.47), Intel UHD Graphics, Windows 11 Home build `26300`, Ultimate Performance power plan. This is one machine, not a device-class estimate. Other system workloads were not isolated.
- **Browser and tools:** Google Chrome `158.0.8127.108`, CDP `1.3`, V8 `15.8.62.84`, Chromium revision `5ff9b21a37fbc784561076fb23670ae4694bb605`. Windows `chrome.exe` SHA-256 `b0e30c8a3b531dee8f5688da8dac56c8d3beef311d45ad4f304830f47dfc6ce7`; `chrome.dll` SHA-256 `b28afe12b30bc13f4b19ec63d37b3110e764221a7a231d0bee7c2f741b8c5e18`. Node `24.23.0`, Python `3.15.2`, Pillow `13.0.0`, psutil `7.2.2`, FFmpeg/ffprobe `n9.0.1-11-ge47273f4d9-20260831`. Pillow and psutil are benchmark-only, not app dependencies.
- **MediaPipe:** Tasks Vision `1.2.3`, Pose Landmarker Full `float16/1`, one pose, confidence `0.55`, no segmentation. SHA-256 of separate preflight downloads: [SDK ESM](https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/+esm) `34b0433c30a4d141b23c38e525b4d4414b4c8c3332f852eea260d3a6b0ac00e3`, [Full weights](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task) `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`. The app requested its normal CDN assets, including WASM from the versioned SDK's `/wasm` directory; this was not an offline test or an interception of asset requests.
- **Fixture:** [Procedural avatar](evidence/pt09/make-fixture.py), rendered from scratch with no people, participant media, mocap, or external assets. It depicts a repeated squat-like movement on a fixed scene; it is not a reference for angle or rep accuracy. Input: 6.000 s, 180 source frames, 640×480, 30 Hz, 4:2:0, no audio. VP8 WebM for the clip/legacy probe; raw Y4M for the Chromium fake camera. No physical camera, reference alignment, intrinsics/extrinsics, standing baseline, distance, or sensor/display calibration applies to these synthetic runs. Neither test measures the clinical outcomes in the PT 08 protocol.

| Generated file (kept outside Git) | SHA-256 |
| --- | --- |
| `avatar.webm` | `1d8b0db0c415b096fab1829b270205a7270989376e9b0ab2f50d5963e5938b7c` |
| `avatar.y4m` | `aa09643b36b8a41128c752c0b2cfcefdae5d9e043746d01c389f769fef43b635` |
| `clip.json` | `be067ed65586162ba88d3439243a77fed76c130c5696ec27fb091901b860a31b` |
| `live.json` (legacy probe manifest) | `2e2d2d5dfd1823c9363570b0d6a6d5aef12fd81c3c1b732c3cbbcf197ed6d035` |

### Headless CPU — controlled, seek-based clip

The unchanged [`phase2-browser.mjs`](../../bench/phase2-browser.mjs) runs [`clip-runner.mjs`](../../bench/clip-runner.mjs). It pins Full/CPU using the existing harness, not merely a browser flag. Headless Chrome was launched with GPU disabled. Four paired case repetitions use the identical 30 Hz sampling schedule, squat processor and Auto angle mode. Each case uses one Adaptive and one Direct pass, alternating order (`AD`, `DA`, `AD`, `DA`); each pass initializes a fresh runner state and excludes its first three timings. Model download/initialization is not timed. One complete unlogged-for-comparison probe and the legacy-live probe warmed the clip browser/profile before the retained measurement. Both presets detected a pose in all 180 frames of each pass; this verifies workload coverage, not tracking accuracy.

**Timing boundaries:** inference starts just before `runner.detectForVideo` and stops on its return (input staging/canvas copy when used + synchronous MediaPipe detection). Analysis starts after inference and ends after filtering, angle calculation, tracking status and exercise update; it excludes the subsequent export, per-pass summary, clip seek/decode, and any drawing. Nearest-rank quantiles, displayed to 0.1 ms; the pooled rows recompute from retained samples, not an average of percentiles. The requested sample schedule is **not** processed FPS. Live inference/render FPS, wall-clock stage-to-overlay E2E, and playback/camera drops are **not applicable** to the seek-based clip path. The number of planned/processed samples is recorded instead. Steady-state per-pass resources were not exposed; host resources below cover the whole CLI invocation, not only retained frames.

| Case (observed pass order) | Input | Retained n | Inference p50 / p95 (ms) | Analysis p50 / p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| avatar-1 | adaptive | 177 | 47.8 / 50.9 | 0.1 / 0.2 |
| avatar-1 | direct | 177 | 48.2 / 51.8 | 0.1 / 0.2 |
| avatar-2 | direct | 177 | 47.1 / 50.9 | 0.1 / 0.2 |
| avatar-2 | adaptive | 177 | 50.3 / 56.1 | 0.1 / 0.2 |
| avatar-3 | adaptive | 177 | 48.8 / 52.9 | 0.1 / 0.2 |
| avatar-3 | direct | 177 | 48.6 / 53.6 | 0.1 / 0.2 |
| avatar-4 | direct | 177 | 51.5 / 57.4 | 0.1 / 0.2 |
| avatar-4 | adaptive | 177 | 53.5 / 58.2 | 0.1 / 0.2 |
| Pooled | adaptive | 708 | 49.7 / 56.7 | 0.1 / 0.2 |
| Pooled | direct | 708 | 48.6 / 54.8 | 0.1 / 0.2 |

### Headed laptop — controlled live pipeline, not a physical camera

The unchanged harness `chromium live` did start the clip-backed camera path, but returned exit `1` with `Missing live timing API. Run against the Phase 2 implementation.` The pin does not expose `globalThis.kinelabTiming`; that attempt produced [error evidence](evidence/pt09/legacy-live.json), **no measurement**. The [supplementary observer](evidence/pt09/live-observer.mjs) instead reads the durations and counts already passed to `PerformanceMonitor` by the pinned app. It delegates to the original prototype methods and observes outputs/arguments; it does not force a delegate or replace `getUserMedia`. The slight observation overhead is part of this protocol. It verifies the isolated Chromium fake-camera flag and exact Y4M digest **before** starting, and never reads a physical camera.

Four new tabs, Adaptive / Direct / Direct / Adaptive, one successful Full initialization per run, 4 s warm-up **after** the camera path is ready then a fixed 10 s observation window. Production settings used except explicit Full, auto-fallback off and the app's existing `?input=adaptive|direct` selector. Squat, medium smoothing, confidence `0.55`, Auto angles, default predictive overlay on, no recording, no standing baseline or tilt correction. The app requested its default 720p ideal; the browser supplied and the observer verified 640×480 at 30 Hz. The synthetic file loops. Chromium focus emulation and the listed backgrounding flags control visibility in the laptop lab run; this is not a measurement of tab throttling, foreground switching or camera permissions.

**Timing boundaries:** inference is `PerformanceMonitor.startInference()` to entry of `endInference()`, including Adaptive staging if used, before filtering. Frame→landmarks ends just after detection; frame→overlay ends just after the first app canvas draw that consumes a pending pose (no sample when the app has no new pose to draw; an inference can be superseded before drawing). The lower boundary is the clock reported by the app: `capture` (`requestVideoFrameCallback` `captureTime`) if present/plausible, otherwise `presentation` (`presentationTime`, handing the frame to the compositor), otherwise `callback`. Never combine clock types; `presentation` and `callback` are not camera capture timestamps. Even `capture` on a fake track is synthetic, not a sensor or glass-to-glass measurement. All clock types exclude display scan-out; exposed timestamps do not separately time physical sensor exposure. FPS counts completed inference calls or app render-loop callbacks divided by wall time, not detected poses/s or confirmed display refreshes. Drops are gaps in `requestVideoFrameCallback` `presentedFrames`; they are not deliberate sampler skips or proven physical camera drops. Browser playback dropped/total-frame deltas are a separate counter, not added to gaps.

All four sessions ran **Full/GPU**. Chromium reported ANGLE NVIDIA RTX 4070 Laptop GPU / D3D11 and GPU compositing enabled. The viewport was 1426×750 CSS px at DPR 1.5. All retained inference inputs were 640×480 even with Adaptive selected: this fixture did not exercise sustained warm-window downscaling. All stage samples used the **fake track's `capture` clock**. No missing-pose intervals were observed in these windows.

| Run | Pose detections / inference n | Inference p50 / p95 (ms) | Capture→landmarks p50 / p95 (n) | Capture→overlay p50 / p95 (n) | Inference / render loop FPS | Callback gaps | Playback dropped / total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-adaptive | 300/300 | 8.4 / 14.4 | 12.1 / 17.8 (300) | 12.6 / 19.0 (300) | 30.0 / 156.3 | 0 | 0/300 |
| 2-direct | 299/299 | 8.4 / 11.7 | 12.0 / 15.9 (299) | 12.5 / 16.7 (299) | 29.9 / 158.9 | 0 | 0/300 |
| 3-direct | 297/297 | 12.1 / 14.3 | 16.0 / 19.3 (297) | 17.0 / 20.5 (297) | 29.7 / 134.8 | 0 | 0/300 |
| 4-adaptive | 300/300 | 9.4 / 25.2 | 13.1 / 28.7 (300) | 13.8 / 29.5 (300) | 30.0 / 140.1 | 0 | 0/300 |

The inference and playback counts use different event boundaries; their difference is not a drop count. The per-run latency spread and unchanged warm-window input size do not support declaring one preset faster on this workload.

### Resource observations and device gaps

Resource samples at approximately 1 Hz. CPU: delta of the isolated Chrome tree's user+system time, normalized to all 32 logical CPUs, not a standalone model cost; exited or newly spawned processes may be omitted from the delta. RAM: sum of Chrome tree resident working sets (shared pages may be counted more than once; not PSS, heap, or peak between samples). GPU and VRAM: whole NVIDIA adapter via `nvidia-smi`, including non-Chrome workloads and desktop activity; not app-attributed utilization, integrated-GPU utilization, or app GPU memory. The headless CPU clip's NVIDIA numbers describe host background activity, not a MediaPipe GPU delegate. Reported means/peaks use samples fully inside each named window, with the NVIDIA read also inside the window. Clip resource figures include navigations, initialization, seeks and export. A few sampled seconds are not thermal, energy, battery or sustained-performance evidence.

| Observation | Chrome tree CPU % mean / peak (n) | Chrome tree RSS MiB mean / peak (n) | NVIDIA adapter busy % mean / peak (n) | NVIDIA device memory used MiB mean / peak (n) |
| --- | ---: | ---: | ---: | ---: |
| Clip, whole invocation | 3.2 / 3.8 (89) | 1041.1 / 1209.3 (89) | 29.8 / 56.0 (89) | 1603.8 / 2176.0 (89) |
| 1-adaptive | 3.4 / 3.9 (9) | 1135.4 / 1260.7 (9) | 31.9 / 39.0 (9) | 1960.0 / 2073.0 (9) |
| 2-direct | 3.5 / 4.4 (9) | 1067.6 / 1078.8 (9) | 37.2 / 45.0 (9) | 2024.1 / 2074.0 (9) |
| 3-direct | 4.1 / 5.0 (9) | 1078.4 / 1081.6 (9) | 35.8 / 40.0 (9) | 2023.4 / 2264.0 (9) |
| 4-adaptive | 3.4 / 4.2 (9) | 1075.6 / 1077.3 (9) | 38.9 / 43.0 (9) | 2079.9 / 2184.0 (9) |

| Environment or metric | Status |
| --- | --- |
| Laptop physical webcam, true camera capture→overlay, sensor and display latency | **Not tested.** Webcams enumerated, but an unattended camera was not activated without an approved scene; no optical latency target or high-speed reference recording. Do not substitute the headed fake-camera numbers. |
| Android Chrome and iOS Safari, physical device | **Not tested.** No connected test phone or approved on-device capture session was available. Desktop emulation would not supply real camera/GPU/thermal evidence. |
| App-specific GPU utilization/VRAM, integrated-GPU load, Chrome PSS | **Not measured.** Whole NVIDIA adapter and summed Chrome working sets are the only corresponding host observations. The stock harness's Linux PSS supplement is unavailable on this Windows run. |
| Default desktop Auto/Heavy, other browsers/resolutions, sustained thermals, recording on, clinical validation | **Not tested.** Preserve these as distinct cells, not estimates from Full or the synthetic workout. |

**Before/after rule:** Check the exact app revision, fixture hashes, browser build/driver, launch flags, input/actual staging sizes, window bounds, model/delegate, and warm-up and case order before comparing. Use per-case p95s, counts, coverage and frame-clock labels to catch regression; don't infer a reliable speedup from a single pass, combine the CPU and GPU cells, or treat this single synthetic run as a release threshold. To add a real-device result, use an approved optical scene (synthetic target or explicitly consenting participant), document camera facing/mode and negotiated capture properties, power and thermal state, view/lighting and calibration status, feature flags and browser version, and repeat a fixed warm-up plus multiple fixed-duration observations. Keep pose coverage and same-clock latency separate from drop and FPS data. A physical capture/display measurement requires its own verified timing reference. Keep participant media, identifiers and any device IDs out of Git.

### Exact rerun (Git Bash on the benchmark laptop)

Use the specified serial checkout and confirm source is pinned. Keep the benchmark ports loopback-only; do not open another listener or use a real Chrome profile. Create a fresh output directory on each run. Use the benchmark's Chrome build and a matching FFmpeg build (on this host FFmpeg in `WindowsApps` ran from Git Bash, but Python could not spawn it there, so the same executable was copied into scratch; SHA-256 `daeea959fd6a400eec29bf1ede560962e92546ec31fe5f60ccdc076a4c3db3fa`). Regenerate and check the four fixture hashes above before timing. The example uses a scratch-only install (skip if matching versions already available in `PYTHONPATH`).

```bash
cd C:/Users/soren/Projects/clearcam-pt-kanban
test "$(git branch --show-current)" = clearcam-pt-upgrade
git diff --exit-code 821149313e5560cabda9fed4fbf25b347111b7e2 -- \
  apps/kinelab-motion/src apps/kinelab-motion/index.html apps/kinelab-motion/styles.css \
  apps/kinelab-motion/bench
S=apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt09
D=$(cygpath -m "$(mktemp -d "$(cygpath -u "$LOCALAPPDATA")/hermes/cache/scratch/clearcam-pt09.XXXXXX")")
CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe'
python -m pip install --target "$D/python-packages" Pillow==13.0.0 psutil==7.2.2
export PYTHONPATH="$D/python-packages"
cp "$(command -v ffmpeg)" "$D/ffmpeg.exe"
python "$S/make-fixture.py" "$D/fixture" "$D/ffmpeg.exe"
sha256sum "$D/fixture/"*
ffprobe -v error -show_entries 'stream=codec_name,width,height,r_frame_rate,pix_fmt:format=duration' \
  -of json "$D/fixture/avatar.webm"
node apps/kinelab-motion/bench/phase2-browser.mjs  # expects exit 1, usage only
```

Start `python apps/kinelab-motion/serve.py 4731` in a separate terminal from the same root (long-lived; check HTTP response rather than expecting it to exit). In another shell with `D` and `CHROME` set as above, start headless Chromium:

```bash
"$CHROME" --headless=new --disable-gpu --disable-extensions --disable-background-networking \
  --no-first-run --no-default-browser-check --autoplay-policy=no-user-gesture-required \
  --window-size=1440,900 --remote-debugging-address=127.0.0.1 --remote-debugging-port=4732 \
  --user-data-dir="$D/chrome-clip" about:blank
```

In the driver shell run the preflight, probe, and retained measurement in order:

```bash
curl -fsS http://127.0.0.1:4732/json/version        # verify exact version and HeadlessChrome
curl -fsS -o NUL -w '%{http_code}\n' http://127.0.0.1:4731/bench/clip-runner.html
chrome_pid() {
  powershell.exe -NoProfile -Command \
    '(Get-NetTCPConnection -State Listen -LocalAddress 127.0.0.1 -LocalPort 4732 -ErrorAction Stop).OwningProcess' | tr -d '\r'
}
BENCH_MANIFEST="$D/fixture/clip.json"
BENCH_BASELINE_JSON="$D/clip-baseline.json"
node apps/kinelab-motion/bench/phase2-browser.mjs chromium clip "$BENCH_MANIFEST" "$D/clip-probe.json" http://127.0.0.1:4731
node apps/kinelab-motion/bench/phase2-browser.mjs chromium live "$D/fixture/live.json" "$D/legacy-live.json" http://127.0.0.1:4731
# The preceding command is expected to return 1 with the missing-API error on the pin, not produce timings.
python "$S/sample-host.py" "$D/clip-host.json" "$(chrome_pid)" \
  node apps/kinelab-motion/bench/phase2-browser.mjs chromium clip "$BENCH_MANIFEST" "$BENCH_BASELINE_JSON" http://127.0.0.1:4731
```

Stop the **headless benchmark** Chrome and ensure its listener is gone. In its place, start the separate headed instance with a fresh profile (`D` and `CHROME` set from above). The inert clip page keeps a tab open while the observer opens/closes measured app tabs:

```bash
"$CHROME" --enable-automation --disable-extensions --disable-background-networking \
  --disable-backgrounding-occluded-windows --disable-renderer-backgrounding --disable-background-timer-throttling \
  --no-first-run --no-default-browser-check --autoplay-policy=no-user-gesture-required \
  --window-size=1440,900 --remote-debugging-address=127.0.0.1 --remote-debugging-port=4732 \
  --user-data-dir="$D/chrome-live-fixed" --use-fake-ui-for-media-stream --use-fake-device-for-media-stream \
  --use-file-for-fake-video-capture="$D/fixture/avatar.y4m" http://127.0.0.1:4731/bench/clip-runner.html
```

```bash
curl -fsS http://127.0.0.1:4732/json/version       # verify exact version and headed Chrome UA
python "$S/sample-host.py" "$D/live-host.json" "$(chrome_pid)" \
  node "$S/live-observer.mjs" "$D/live-baseline.json" GPU
node "$S/verify-results.mjs" "$D"
node --test --test-reporter=tap apps/kinelab-motion/tests/*.test.mjs "$S/live-observer.test.mjs"
test -s apps/kinelab-motion/docs/clearcam-upgrade/PERFORMANCE_BENCHMARKS.md
```

Stop the dedicated headed browser and loopback server when done. Raw evidence: [clip timings](evidence/pt09/clip-baseline.json), [clip host samples](evidence/pt09/clip-host.json), [live timings](evidence/pt09/live-baseline.json), [live host samples](evidence/pt09/live-host.json), [legacy live error](evidence/pt09/legacy-live.json). These contain numeric timings and non-sensitive configuration/aggregates only; no video, track/device IDs, landmarks, per-frame angles, credentials, or participant filenames. To audit the committed raw data without running a browser, run `node "$S/verify-results.mjs" "$S"`.

### Verification outcomes

Pinned source and original bench diff: exit `0`. Python server responded HTTP `200` for the clip page; both isolated browser `/json/version` probes exited `0`. Fixture generation and second generation byte comparison: exit `0` for all four files. Browser CLI with no arguments: exit `1`, usage only. Browser clip smoke and sampled rerun: exit `0`, all four paired cases in each. Legacy live: exit `1` as above, no timing data. Early headed probes were excluded after visibility/focus was lost or the browser stopped; the retained focus-controlled run and Windows sampler exited `0`, four valid windows. The evidence verifier over raw files exited `0`. Targeted observer test: `1` before implementation (module absent), `0` after (two tests); full Node test suite with observer tests: `0` (250 tests). Nonempty document and staged whitespace checks exited `0`.

## PT 19 — matched inference input staging

See the [paired comparison and decision](evidence/pt19/README.md) and [frozen protocol](evidence/pt19/PROTOCOL.md) for native 640×480 versus staged 480×360 at matched Full model settings. PT 19 measures both arms afresh on the PT 18 application pin; do not use the older PT 09 timing rows as its control.

## PT 27 — post-UX candidate vs fresh control

Run 2026-12-06 on `clearcam-pt-upgrade`: control `821149313e5560cabda9fed4fbf25b347111b7e2` (PT 09 app pin), candidate `97df86252195ea5129297de734c7ccc6637e2954` (PT 26, including PT 24 live UI). This is the cumulative app delta, not a measurement of any one UX commit. The [ADR](SYSTEM_ARCHITECTURE.md#gono-go-tests-and-evidence) and [roadmap](IMPLEMENTATION_ROADMAP.md#classroom-release-lanes-and-gono-go-gates) set the scoring limits. No feature flags or app code changed for this benchmark.

**Decision:** Controlled Full/CPU and Full/GPU regressions passed. The same synthetic geometry, filter and comparator results reproduced; the two optional filters still fail their jitter-gain gate. Physical/reference and strict-local release evidence are not supplied by this run. Keep experimental filters and comparison off by default, keep qualitative volunteer camera (V) and live numeric measurement (M) out of the demo, and rehearse only the camera-free teaching fallback (T). No physical camera, mobile, diagnostic or clinical validation claim follows from these results.

**Matched setup.** Same Alienware m18 R2 / i9-14900HX (32 logical CPUs), Windows build 26300, Ultimate Performance, RTX 4070 Laptop GPU / driver 621.47, Chrome `158.0.8127.108` (both executable and DLL SHA-256 matched), Node `24.23.0`, Python `3.15.2` and psutil `7.2.2`. All four PT 09 fixture hashes above matched. Full/CPU and Full/GPU are separate cells using the original SDK/model version pins; no blob or CDN request was redirected. CDN bytes were not independently rehashed in-browser. Control was served from a `git archive` copy on 4734; candidate was served from the unchanged branch on 4731; both bound to loopback. One isolated Chrome instance per phase, benchmark targets one at a time, fresh tab for each live window and each retained clip invocation. Four paired repeats **per preset per phase**, with pin→candidate for pairs 1/3 and candidate→pin for pairs 2/4. Timings are observations on this one machine; background load was not isolated. The report compares against the fresh, same-session control, not historical absolute timings.

### Full/CPU — exact clip schedule, not live FPS

The stock CLI and clip runner match the control files. Both revisions completed a full warm clip probe plus the legacy live startup probe before the retained measurements. As at PT 09, the legacy live API was missing on both, exit `1`, **no live timings**. The retained clip commands used one case each from the original four-case manifest (same media digest, Full/CPU assertion, 180 source times, 30 Hz seek schedule, squat/Auto, same Adaptive/Direct pass order). First three timings excluded per pass. This path does not run the live app UI, and its apparent sample rate is not live FPS.

| Preset / pair | Pin inference p50 / p95 (ms) | Candidate p50 / p95 (ms) | Paired p95 ratio |
| --- | ---: | ---: | ---: |
| Adaptive 1 | 39.2 / 42.3 | 38.6 / 43.2 | 1.021 |
| Adaptive 2 | 42.1 / 46.2 | 42.7 / 46.9 | 1.015 |
| Adaptive 3 | 40.2 / 45.3 | 42.6 / 46.8 | 1.033 |
| Adaptive 4 | 41.5 / 45.7 | 40.7 / 46.0 | 1.007 |
| Direct 1 | 39.3 / 43.1 | 39.8 / 43.0 | 0.998 |
| Direct 2 | 41.5 / 45.8 | 41.9 / 45.1 | 0.985 |
| Direct 3 | 43.4 / 47.1 | 42.3 / 45.5 | 0.966 |
| Direct 4 | 41.4 / 45.8 | 40.7 / 45.7 | 0.998 |
| Adaptive pooled (708 samples/arm) | 40.6 / 45.3 | 41.1 / 46.1 | median **1.018** |
| Direct pooled (708 samples/arm) | 41.2 / 45.9 | 41.0 / 45.2 | median **0.991** |

**CPU gate passed.** Both median paired p95 ratios ≤1.10, no single p95 ratio >1.50, and analysis p50/p95 **0.1/0.2 ms** in every pass (p95 limit 0.5 ms). Both revisions processed and detected the avatar at all 180 times per pass, with 177 retained timings. Both knees had 180 finite outputs in every pass, but no reference matches; that is coverage on this clip, not error. The fresh control p95s are below PT 09's historical 56.7/54.8 ms, even with the matching inputs/settings; no cause was isolated. Use the new interleaved comparison as its own matched session, not as evidence of speedup from PT 09.

Clip resources (whole case invocation including navigation/initialization/seek/export, both presets; no steady-state RSS gate in this path): pin→candidate Chrome tree CPU mean/peak **3.00/3.56% → 3.03/4.15%**, RSS **952.0/1280.1 → 928.6/1203.8 MiB**, 67/68 samples. Whole NVIDIA background busy **10.9/27 → 11.7/42%**, memory used **1008.4/1018 → 1010.7/1071 MiB**. The latter are host observations, not a GPU-delegate or app resource measurement.

### Full/GPU — actual app with the pinned fake camera

Sixteen valid windows: 4 s warm-up after ready, 10 s observation each. Chromium verified fake-camera flags and the Y4M digest before any start. Both arms negotiated 640×480 at 30 Hz, Full/GPU, ANGLE NVIDIA/D3D11 with GPU compositing, viewport 1426×750 CSS px and DPR 1.5. Squat, medium smoothing, confidence 0.55, Auto angles, predictive overlay on, auto-fallback off, recording off. The real candidate live graph, tracking/status and overlay code ran; replay and session-summary computation are not part of these windows. No staging tap reported a downscale. The staging and completion taps can differ by one in a fixed window when a frame crosses its boundary; this is not a dropped frame. All stage timings retained the fake track's `capture` label. PT 09's timing boundaries apply, including stage-to-draw rather than scan-out. The same observer on both arms also counted pending poses offered, superseded, cleared and first drawn, with carry-in/out at window boundaries. No offers were superseded or cleared in the retained windows, and all 16 start/stop cycles ended the fake track, detached the stream and cleared the runner/canvas without further inference in the 350 ms teardown check.

| Preset / pair | Inference p50 / p95, pin → candidate (ms) | Fake capture→landmarks p50 / p95 (ms) | Fake capture→overlay p50 / p95 (ms) | Completed inference FPS, pin → candidate |
| --- | ---: | ---: | ---: | ---: |
| Adaptive 1 | 25.4/26.2 → 11.1/17.1 | 28.0/31.7 → 14.9/21.3 | 28.7/32.4 → 15.5/21.6 | 30.0 → 29.9 |
| Adaptive 2 | 25.1/25.9 → 8.5/15.0 | 27.5/31.2 → 12.9/19.1 | 28.2/32.0 → 13.4/19.8 | 30.0 → 30.0 |
| Adaptive 3 | 25.3/25.8 → 8.5/16.2 | 27.8/31.6 → 12.3/19.8 | 28.4/32.1 → 12.9/20.3 | 29.9 → 30.0 |
| Adaptive 4 | 25.2/25.8 → 9.1/14.6 | 27.7/31.2 → 12.8/18.9 | 28.3/32.0 → 13.5/19.4 | 30.0 → 30.0 |
| Direct 1 | 25.3/26.0 → 11.0/16.2 | 27.8/31.6 → 14.9/20.7 | 28.5/32.2 → 15.3/21.1 | 30.0 → 29.9 |
| Direct 2 | 25.3/26.1 → 9.3/15.9 | 27.7/31.7 → 13.6/19.8 | 28.3/32.5 → 14.2/20.6 | 30.0 → 30.0 |
| Direct 3 | 25.2/26.0 → 8.1/13.5 | 27.6/31.7 → 11.7/18.3 | 28.2/32.3 → 12.3/18.8 | 30.0 → 30.0 |
| Direct 4 | 25.2/25.9 → 7.4/12.3 | 27.6/31.3 → 10.9/16.3 | 28.3/31.9 → 11.5/17.1 | 29.9 → 29.7 |
| Adaptive pooled (1,199 → 1,199) | 25.2/25.9 → 9.0/16.0 | 27.8/31.5 → 13.2/20.1 | 28.4/32.1 → 13.8/20.7 | 29.9–30.0 → 29.9–30.0 |
| Direct pooled (1,199 → 1,196) | 25.3/26.0 → 8.6/15.5 | 27.7/31.6 → 12.6/19.7 | 28.4/32.2 → 13.2/20.3 | 29.9–30.0 → 29.7–30.0 |

**Matched GPU runtime gate passed.** Median paired inference/overlay p95 ratios were **0.604/0.626** Adaptive and **0.564/0.608** Direct (limit 1.10, no pair above 1.50). Completed-inference FPS ratios **1.000/0.998** (floor 0.95). Both arms had 100% pose yield among completed inferences and zero callback gaps and playback drops in every window. The three fewer completed calls across the Direct candidate windows also mean three fewer detections, not three no-pose results. Render-loop cadence was **74.3–83.1 → 146.4–161.1 callbacks/s**, not measured display FPS. The old PT 09 GPU pin inference p50 was 8.4–12.1 ms, not the ~25 ms seen for the same pin today. The cause was not isolated; interpret the faster candidate versus the contemporaneous pin as a bounded regression check, not a portable speedup claim or a comparison against historical timing.

| Steady window metric, mean / sampled peak (36 samples/arm/preset) | Adaptive pin → candidate | Direct pin → candidate |
| --- | ---: | ---: |
| Chrome tree CPU % of 32 logical CPUs | 3.86/5.81 → 2.10/2.98 | 3.57/4.30 → 2.10/2.98 |
| Chrome summed RSS MiB | 907.6/1244.8 → 741.4/835.9 | 806.3/867.8 → 813.3/844.9 |
| Whole NVIDIA adapter busy % | 33.7/47 → 32.7/58 | 34.3/55 → 31.3/52 |
| Whole NVIDIA memory used MiB | 1271.6/1324 → 1287.0/1324 | 1275.2/1313 → 1288.6/1323 |

**Sampled memory gate passed.** Candidate/control RSS mean and peak ratios **0.817/0.672** Adaptive and **1.009/0.974** Direct (limits 1.10/1.20); worst per-window pair ratios 1.040/1.040. The first pin Adaptive window had the largest RSS; separate tabs within one Chrome tree do not isolate browser-wide retained allocations. CPU and whole adapter figures are contextual; per-app GPU utilization, app VRAM, iGPU load and PSS are **not measured**. Short synthetic windows and the stop check do not qualify sustained thermals, energy, long-lived queue/blob growth, recording-on, Heavy/Auto or other browsers. Android Chrome, iOS Safari, physical laptop camera, optical glass-to-glass latency, scripted input-to-visible latency and the actual-kit 10-minute gate were **not measured**. Do not substitute a fake capture clock or a desktop viewport for any of those results.

### Accuracy and coverage — PT 18 regression, not a new holdout

| Check | Candidate vs PT 18 evidence |
| --- | --- |
| Ideal projected geometry (G0 bound ≤0.02°) | **Pass:** 336/336 finite checks, 0.00° maximum at output resolution, no wrong-side output; 192/192 invalid cases withheld. Wrong-aspect control failed as intended (exit `1`). |
| Legacy accuracy CLI | Exit `0`, 50 yaw/pipeline cells deep-equal to PT 18. This is the same development-only, world-truth noisy squat check. |
| Frozen right-knee temporal trace holdout | 80 paired traces, identical inputs, seeds, thresholds, filter options, per-seed metrics and gates. **No MAE, observable coverage or lag delta** versus PT 18. The original digest-bound config correctly failed (exit `1`): PT 26 adds return metadata to `measurement-gate.mjs`. The unchanged CLI created a new recipe-bound freeze from the original *development* split. Before opening the holdout, the driver required all development inputs, scores and options to match the committed results. No thresholds/options were changed and only the two binding digests differ in the holdout JSON. |
| Frozen screen: medium One Euro | Still / fast / irregular / gaps: **1640/1680, 2333/2373, 2410/2450, 1789/1949** valid/observable. Frame MAE **1.01/1.89/1.87/1.77°**. All arms suppressed **424/424** unsupported gap slots; one eligible gap crossing was still missed (40/41). These denominators and metrics concern synthetic time-series admission, not human coverage. |
| Frozen screen: optional filters | **Fail unchanged:** Kalman **3.347×**, adaptive filter **1.878×**, vs. median paired jitter ratio limit ≤0.90. Kalman also missed other frozen limits; see [PT 18](evidence/accuracy-results.md#frozen-temporal-holdout-pt-17-rerun). Keep `PT_FILTER_EXPERIMENT` off; the adaptive *filter* is distinct from the runtime input preset. |
| Worked `.mot` comparator control | Exit `0`, exact previous output digest: 351 native slots per stream, 1,401 interpolated pairs, −3.00° bias and 3.00° MAE/RMSE, three paired peaks. The 300 ms fixed correction was injected; no measured lag or independent reference validity. |
| Physical fixture and human G2 strata | **Not measured.** No approved synchronized pair, physical fixture or calibrated reference supplied. No estimate for real-device choice, endpoint error/agreement, test–retest, crossing/event errors, reference coverage/uncertainty or their confidence bounds. The passing synthetic checks cannot approve even one live numeric endpoint. |

### Repeat or audit the run

Git Bash from the serial checkout. `fixture` must be the actual verified PT 09 fixture directory, not an empty manifest. If the scratch cache has expired, [regenerate those files and install the benchmark tools](#exact-rerun-git-bash-on-the-benchmark-laptop) first. Choose new output directories for reruns. `runtime.py` checks the branch, non-documentation source against the candidate, browser/fixture digests and unused loopback ports. It starts `serve.py 4731` and the archived control's `serve.py 4734` as separate processes; the stock CLI reads the case manifests from the run's fixture copy and writes the named raw result next to each log. `BENCH_GIT` points to native Git rather than an MSIX alias: the first preflight exited `1` at `git branch` with `WinError 5`, before either server/browser was started. No samples from that attempt were used.

```bash
cd C:/Users/soren/Projects/clearcam-pt-kanban
A=apps/kinelab-motion
S="$A/docs/clearcam-upgrade/evidence/pt27"
R="${LOCALAPPDATA//\\//}/hermes/cache/scratch"
PT09="$R/clearcam-pt09.q4saE7"
export PYTHONPATH="$PT09/python-packages"
export BENCH_GIT='C:/Program Files/Git/cmd/git.exe'
export BENCH_NODE='C:/Program Files/nodejs/node.exe'

# Run sequentially so accuracy/tests do not contend with the Chrome windows.
python -u "$S/runtime.py" cpu "$PT09/fixture" "$R/clearcam-pt27-cpu"
python -u "$S/runtime.py" gpu "$PT09/fixture" "$R/clearcam-pt27-gpu"
node "$S/accuracy.mjs" "$R/clearcam-pt27-accuracy-rebound"
node --test "$A"/tests/*.test.mjs
node --test "$S/score.test.mjs" "$S/../pt09/live-observer.test.mjs"
test -s "$A/docs/clearcam-upgrade/PERFORMANCE_BENCHMARKS.md"
node "$S/score.mjs" "$R/clearcam-pt27-cpu" "$R/clearcam-pt27-gpu"
```

Each run directory's `run.json` gives the literal browser launches, HTTP checks, expanded commands and exit codes. For example the first retained candidate clip uses `$R/clearcam-pt27-cpu/fixture/case-1.json` as `BENCH_MANIFEST`, `$R/clearcam-pt27-cpu/1-post.json` as `BENCH_POST_JSON`, and `node "$A/bench/phase2-browser.mjs" chromium clip "$BENCH_MANIFEST" "$BENCH_POST_JSON" http://127.0.0.1:4731` under the PT 09 Windows sampler. Host logs are `*-host.json`; `live.json` and `paired-live.log` record the actual app targets. The [retained raw benchmark bundle](evidence/pt27/runtime-raw.json) (SHA-256 `31781a4bf1548bdb2ffea8e9cfcbba683d0a7ec40c5e9bb37822f5267a2b5cc0`) holds the numeric per-frame, per-window and host sampler outputs without media, identifiers, browser profiles or absolute input filenames. Recompute with `node "$S/score.mjs" "$S/runtime-raw.json"`; its output matched the direct scratch-input score byte-for-byte.

`accuracy.mjs` writes expanded arguments, exits and digests to `$R/clearcam-pt27-accuracy-rebound/checks.json`. New held-out JSON SHA-256: `002c701608a73e8e94522a7013416d3174315a14a4f401c430e0c041b473732e`; compare metrics to the [committed PT 17 holdout](evidence/pt17/held-out.json). The rejection on the original accuracy attempt is preserved in `$R/clearcam-pt27-accuracy/checks.json`; the scripted rebound repeats that rejection and retains stderr before proceeding with the verified development freeze.

**Observed exits.** Both isolated browser phases exit `0`; both `/` and clip pages returned HTTP `200` for both origins in each phase. Eight sampled clip CLI invocations and both full warm clip invocations exit `0`; both legacy live probes exit `1` on missing `kinelabTiming`. The real-app supplementary driver exits `0` with 16 valid windows. Ports 4731, 4732 and 4734 were closed after teardown. The rebound accuracy script and all positive checks exit `0`; old freeze and wrong-aspect controls exit `1` as expected. Full Node app suite exit `0` (**399 passed**, zero failed/skipped); targeted scorer red exit `1` before implementation, then scorer + observer tests exit `0` (**5 passed**). Nonempty document, raw score comparison and staged whitespace checks exit `0`.

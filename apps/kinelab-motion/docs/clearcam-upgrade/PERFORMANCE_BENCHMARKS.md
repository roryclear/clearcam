# ClearCam PT performance benchmarks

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

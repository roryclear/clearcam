# ClearCam PT — repository and KineLab pipeline audit

**Checkout:** `C:/Users/soren/Projects/clearcam-pt-kanban` on `clearcam-pt-upgrade`

**Pinned app source:** `821149313e5560cabda9fed4fbf25b347111b7e2`

**Predecessor smoke:** `ac48d7f5e8f64432774dd1a76dad9887ff1d1f4e` (`docs/clearcam-upgrade/evidence/baseline-smoke.md`)

**This document:** source-and-test audit of `apps/kinelab-motion` plus the card-04 observed UX/privacy run. No production code was edited. No new stack is recommended.

**Clinical disclaimer:** nothing here is a diagnosis, ROM validation, or clinical claim. Joint numbers are software geometry from a single camera.

**How to read status**

| Tag | Meaning |
| --- | --- |
| **Verified** | Observed in this upgrade lane (predecessor smoke, Node tests, card-04 browser run, or a command table). |
| **Source-traced** | Present in source with file:line; not re-run live. |
| **Unknown** | Needs hardware, consented media, or a later card. |
| **Stale docs** | README or architecture text disagrees with source. |

Emulator vs hardware is labelled in §13. Paired clips, offline-first cold cache, Safari/iOS MediaRecorder, and overlay-to-limb alignment remain **not run**. Live permission, tracking-lost, record/replay/delete/export, and network/storage were run on 2026-12-05 (see §13). Need to keep participant media out of Git: hardware frames were stopped without capture; screenshots in `evidence/ux/` are UI plus a labelled synthetic canvas, not a person.

---

## 1. Two products in one Git tree

The repository is the Clearcam NVR/security-camera project plus a **separate browser studio**. They do not share a camera path, model, or runtime.

| Area | Purpose | Camera | Runtime | Entry |
| --- | --- | --- | --- | --- |
| Python NVR | RTSP ingest, YOLOv9 object detection, OC-SORT, events, notifications, dashboard | Network video (RTSP/HLS) | `python clearcam.py` → typically port 8080 | `clearcam.py:1`, `detection/yolov9.py`, `ocsort_tracker/`, `models/` (BlazeFace/AdaFace, not pose) |
| Android client | Remote live/events for the NVR product | NVR streams, not `getUserMedia` pose | Kotlin (`android/clearcam/…/MainActivity.kt`, `HomeScreen.kt`, `VideoHelper.kt`); `android/clearcamviewer.apk` is a 19 MB binary in Git | Not in KineLab scope |
| iOS client | Same NVR product | NVR streams | ObjC (`ios/clearcam/`, `ios/clearcam.xcodeproj`) | README: open `ios/clearcam.xcodeproj` |
| **KineLab Motion** | Single-person pose, exercises, overlays, local replay | Browser `getUserMedia` | Static HTML/CSS/ES modules; `python apps/kinelab-motion/serve.py 4173` | `apps/kinelab-motion/index.html:12` → `src/app.mjs` |

`git grep` for `kinelab` / `getUserMedia` / `PoseLandmarker` under `android/` and `ios/` returns **no hits**. Native apps are NVR viewers. KineLab does not call `clearcam.py` and does not consume RTSP.

Root `README.md:107` still says Windows needs an ffmpeg fix for the **NVR**. That does not apply to KineLab (verified served on this Windows checkout in the predecessor card).

---

## 2. Inventory

### 2.1 Languages (line counts, not pygount)

`pygount` was **not run successfully**: GitPython could not see `git` on PATH (`ImportError: Bad git executable`). Fallback: walk files, count newline-terminated lines, skip `.git`.

**Whole checkout (text-ish extensions only; binaries omitted from the table):**

| Language | Files | Lines (approx) |
| --- | ---: | ---: |
| JavaScript (`.mjs`) | 96 | 15776 |
| Objective-C (`.m`) | 19 | 8323 |
| HTML | 6 | 6646 |
| Python | 28 | 5754 |
| Markdown | 15 | 2723 |
| Kotlin | 9 | 2688 |
| CSS | 1 | 497 |
| XML | 22 | 468 |

**`apps/kinelab-motion` only:** JS 96 / 15776; Markdown 6 / 1197; HTML 2 / 721; CSS 1 / 497; Python 2 / 123 (`serve.py`, `bench/phase2-fixtures.py`).

Tracked KineLab files: `git ls-files apps/kinelab-motion` → **107**. No `package.json`, no npm lockfile, no vendored MediaPipe.

### 2.2 Entry points (browser app)

| Entry | Path | Role |
| --- | --- | --- |
| UI shell | `index.html:12` | `<script type="module" src="./src/app.mjs?v=2.6">` |
| Orchestrator | `src/app.mjs` | Camera, frame loop, inference, UI, record/replay |
| Dev server | `serve.py:31–39` | `ThreadingHTTPServer`, default bind `127.0.0.1:4173`, `Cache-Control: no-cache`, `.mjs` → `text/javascript` |
| Tests | `tests/*.test.mjs` | Node built-in runner |
| Bench | `bench/clip-runner.html`, `bench/*.mjs` | Paired-clip / accuracy / validate CLI |

NVR entry (out of scope, listed only to separate): `clearcam.py` + `requirements.txt` (tinygrad pin, numpy, opencv-headless, selfnotify).

### 2.3 Dependencies and model assets

KineLab has **zero npm dependencies**. Runtime assets are loaded from the network on first initialize:

| Asset | Source | Code |
| --- | --- | --- |
| SDK | `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/+esm` | `mediapipe-runner.mjs:6–7,31,96` |
| WASM | `${CDN_BASE}/wasm` | `mediapipe-runner.mjs:97` |
| Heavy/Full/Lite `.task` | `storage.googleapis.com/mediapipe-models/pose_landmarker/…/float16/1/` | `mediapipe-runner.mjs:9–13,109` |
| Init telemetry | `https://odml.pa.googleapis.com/v1/log` | **Not in app source.** Observed HTTP 200 during Heavy/GPU init in `evidence/baseline-smoke.md:59`. Payload **not inspected**. |

No SRI hashes. README already notes that (`apps/kinelab-motion/README.md:632`). `privacy.localProcessingOnly` is forced `true` in `settings-schema.mjs:144` but **does not block** those fetches.

**Verified (predecessor, no camera):** Heavy + GPU initialized; jsDelivr SDK/WASM and Google Heavy model returned HTTP 200. Other models/delegates, Lite/Full, CPU, and offline cache: **not run**.

NVR models (`models/blazeface.safetensors`, YOLO via tinygrad) are unused by KineLab.

### 2.4 Licenses

| Work | License | Note |
| --- | --- | --- |
| Repository | GPL-3.0 (`LICENSE.md:1–5`) | Copyleft covers the tree including KineLab sources |
| MediaPipe Tasks Vision 1.2.3 | Apache-2.0 (upstream; not vendored here) | Combined distribution needs both notices; **not independently re-verified against a downloaded LICENSE file this run** |
| Pose Landmarker `.task` files | Google model terms (fetched, not in Git) | **Unknown** local copy / redistribution rights |
| Android `google-services.json` | Firebase project config in Git | NVR client; out of KineLab scope |

### 2.5 Tests

| Claim | Where | Reality |
| --- | --- | --- |
| “74 automated … tests” | root `README.md:94` | **Stale** |
| “27 Node test files and 193 … definitions” | `apps/kinelab-motion/README.md:640` | **Stale** |
| 31 files, 248 passed | `evidence/baseline-smoke.md:9` | **Verified** this lane: `node --test apps/kinelab-motion/tests/*.test.mjs` exit 0 |

Architecture tree in `README.md:591–609` lists 18 test files; `git ls-files apps/kinelab-motion/tests` lists **31**. Missing from that tree: `accuracy-pipeline`, `auto-frame`, `clip-runner`, `device-level`, `frame-angles`, `kinematic-filter`, `latency-pipeline`, `offline-analysis`, `paired-clip`, `pose-interpolator`, `regressions`, `rep-analysis`, `session-recorder-video`, `validation`, and others.

Tests are **unit/integration with mocks**. They do not prove live camera, MediaPipe on a phone, or measurement accuracy vs mocap (`docs/validation.md`: no real-data results).

---

## 3. Pipeline trace (browser app)

```
getUserMedia stream
  → <video> + requestVideoFrameCallback (else rAF poll)
  → FrameSampler (~28 ms / ~35 inf/s cap)
  → MediaPipeRunner.detectForVideo (optional 2D canvas downscale)
  → PoseFilter (2D One Euro + outlier) + WorldPoseFilter + KinematicBoneFilter
  → ViewOrientationEstimator → computeFrameAngles (2D / 3D / auto blend)
  → exercise state machine + RepTracker
  → PoseInterpolator (display only) → OverlayRenderer on rAF
  → optional SessionRecorder (telemetry + MediaRecorder) → localStorage + IndexedDB
  → TimelinePlayer / ChartRenderer / CSV|JSON export
```

### 3.1 Capture and scheduling

| Step | Anchor | Notes |
| --- | --- | --- |
| Secure-context gate | `app.mjs:897–899` | HTTPS or localhost |
| Constraints | `app.mjs:922–931` | `audio: false`; facingMode ideal; 480p/720p/1080p; `frameRate: { ideal: 30, max: 60 }` |
| `getUserMedia` | `app.mjs:931` | **Not exercised** this lane (smoke: API present, no permission prompt) |
| Track stop | `app.mjs:864–872` | Stop camera stops tracks and `runner.close()` |
| rVFC vs rAF | `app.mjs:965–971`, `651–662`, `592–649` | rVFC when `supportsVideoFrameCallback`; else poll `currentTime` + `FRAME_INTERVAL_MS` |
| Cap | `app.mjs:219` `FRAME_INTERVAL_MS: 28`; `frame-clock.mjs:51–83` | Cap is on **camera mediaTime**, not callback spacing |
| Timestamp | `frame-clock.mjs:28–40` | captureTime → presentationTime → callback; strictly increasing for MediaPipe VIDEO |
| Dropped frames | `app.mjs:657`, `frame-clock.mjs:107–109` | `presentedFrames` gaps; 0 without rVFC |

**Stale docs:** `README.md:150` still says inference “no more often than roughly once every **75 ms** (~13.3/s)”. Source cap is **28 ms (~35/s)**. `README.md:122` still draws “bounded requestAnimationFrame loop” as the primary path.

**Bottleneck (source-traced):** `detectForVideo` is **synchronous on the main thread** (`mediapipe-runner.mjs:198–205`, `app.mjs:682`). `WorkerBridge` (`worker-bridge.mjs:15–58`) only probes feasibility; **`app.mjs` does not import it**. No worker tests.

**Incomplete:** `worker-bridge.mjs:47–51` still hard-excludes iOS. `docs/accuracy-speed-research.md:67` says that iOS OffscreenCanvas exclusion is outdated (Safari ≥17). Probe is unused either way.

### 3.2 Inference

| Step | Anchor |
| --- | --- |
| SDK/model ladder | `mediapipe-runner.mjs:16,99–147` Heavy→Full→Lite × GPU then CPU |
| VIDEO mode, `numPoses: 1` | `mediapipe-runner.mjs:112–117` |
| Adaptive input size | `mediapipe-runner.mjs:63–75,153–189` subject height → target; `direct` skips canvas (`?input=direct` in README) |
| Auto start model | `device-profile.mjs:30–32` mobile Full, desktop Heavy |
| Live fallback | `adaptive-controller.mjs:49–71` (avg latency >110 ms or FPS <8, 4 windows); `app.mjs:702–818` `runner.initialize(nextModel)` **without** camera restart |

**Stale docs:** `README.md:657` “Adaptive fallback incomplete: … without reinitializing the model until capture restart” — source **does** reinitialize live. Preference: Auto stays Auto (`device-profile.mjs:35–38`); explicit Heavy is rewritten to Full/Lite.

**Verified:** Heavy/GPU `initialize` only, no `detectForVideo` on real frames (`baseline-smoke.md:46–59`).

**Bottleneck:** extra `drawImage` into an offscreen canvas every inference unless adaptive height ≥ native (`mediapipe-runner.mjs:166,183–185`). GPU texture copy cost **not measured** here.

### 3.3 Filtering

| Filter | Anchor | Behavior |
| --- | --- | --- |
| 2D PoseFilter | `pose-filter.mjs:16–21,60–128` | visibility/presence gate; 400 ms gap reset; outlier; One Euro **x,y only**; **`z` copied raw** (`pose-filter.mjs:119`) |
| WorldPoseFilter | `world-pose-filter.mjs` (imported `app.mjs:23`) | 3D temporal smooth; applied before kinematic (`app.mjs:722–725`) |
| KinematicBoneFilter | `kinematic-filter.mjs:18–29,84–131` | EMA bone length; scale child along parent→child ray after ≥5 frames |
| PoseInterpolator | `pose-interpolator.mjs:1–14,76+`; `app.mjs:242–243,605–606,761–762` | Display chase + optional 40 ms prediction. **Angles and reps use measured landmarks, not interpolated ones.** |

Hot path (`app.mjs:712–772`): 2D filter → subject bounds / auto-frame → world filter → kinematic → view → angles → interpolator target → exercise → record.

### 3.4 Biomechanics and exercises

| Piece | Anchor |
| --- | --- |
| Eight interior angles | `angle-calculations.mjs:8–17,37–80,102–133` 2D uses pixel width/height; 3D uses world metres |
| Hip definition | `from: leftShoulder, joint: leftHip, to: leftKnee` — **trunk–thigh**, not pelvis (`angle-convention.mjs:4–9`) |
| Auto blend | `frame-angles.mjs:47–71`; yaw `view-orientation.mjs:12–19` (0° side, 90° front) |
| Sagittal 2D stretch | `angle-calculations.mjs:70–77` `width / cos(min(55,|yaw|))` for sagittal keys |
| Clinical display | `angle-convention.mjs:36–39` knee/hip/elbow shown as `180 − interior`; **exports stay interior** (`export-helpers.mjs:10–53`) |
| Tilt correction | Default **off** (`settings-schema.mjs:29`). Applied only inside `renderTelemetry` for trunk/shank (`app.mjs:386–401`), **not** in `processFrame` joint angles, overlay, exercises, or recordings |
| Registry | `exercise-registry.mjs:18–23` six modules (comment still says “5”) |
| Squat | `squat-exercise.mjs:59–70` interior 115°/155°, 350 ms, 500 ms interval, hip–ankle span backup |
| Wiring | `app.mjs:550–561,772` |

**Verified:** geometry and state machines via Node tests (`biomechanics`, `exercises`, `frame-angles`, `angle-calculations-3d`, `rep-analysis`). **Not run:** real squat footage.

### 3.5 Overlay

| Piece | Anchor |
| --- | --- |
| Display loop | `app.mjs:595–638` rAF; interpolator.step; overlay.render; E2E overlay latency |
| Layers | `overlay-renderer.mjs:38–90` ghost, trails, skeleton, arcs, labels, arrows |
| Mirror | `overlay-renderer.mjs:69–71`; video CSS `scaleX(-1)` `app.mjs:940–942` |
| Auto-frame | `app.mjs:252–261` CSS transform on `#follow-layer` |
| Predictive overlay | default on (`settings-schema.mjs:40`); HUD angles are last inference, skeleton may lead by ≤40 ms |

**Unknown:** overlay-to-limb alignment on a mirrored phone camera (listed in README “verify before release”).

### 3.6 Persistence and export

| Store | Anchor | Contents |
| --- | --- | --- |
| Settings | `settings-schema.mjs:6` `kinelab_motion_settings_v2` | localStorage |
| Session index/data | `session-storage.mjs:5–7` `kinelab_sessions_index_v1`, `kinelab_session_data_*`, max 20 | JSON telemetry; quota eviction + rollback (`session-storage.mjs:24–80`; tests in `regressions.test.mjs`) |
| Video blobs | `video-store.mjs:7–9` IndexedDB `kinelab_motion_media_v1` / `session_videos` | WebM/MP4 Blob; memory fallback if IDB missing |
| Recorder | `session-recorder.mjs:43–75,78–119` | Telemetry always; MediaRecorder timeslice 250 ms when stream exists |
| Offline re-analysis | `offline-analysis.mjs:23–52`; `app.mjs:989–994` | Zero-phase 4 Hz on `rawAngles`, else 6 Hz on live angles |
| Compare | `session-compare.mjs:11–24` | **Ordinal** pairing of finite samples, not time/phase aligned |
| Export | `export-helpers.mjs:5–80` | JSON dump; CSV of interior angles; reps CSV; Blob download |

Record start (`app.mjs:1016–1022`) passes `mediaStream`. MIME candidates include `video/webm;codecs=vp9,opus` despite **no audio track** (`session-recorder.mjs:28–34`). Fallback to telemetry-only on constructor throw (`session-recorder.mjs:67–70`). Safari/iOS mime **not run**.

**Stale docs:**

- Capture table `README.md:191` “**Does not record the underlying camera video**” vs FAQ `README.md:776–777` “Yes!” vs limit 8 `README.md:661` “No raw-video sessions” vs future table `README.md:699` “Not implemented”.
- Source: video **is** implemented; success on this machine is **unknown**.

---

## 4. Load-bearing capabilities (anchors + reproduction)

| Capability | Anchor | Reproduction / status |
| --- | --- | --- |
| Serve static app | `serve.py:31–39` | **Verified** predecessor: bind `127.0.0.1:4173`, GET `/` 200, 34316 bytes |
| Module graph | `index.html:12`, `app.mjs:7–49` | **Verified** HTTP 200 for `app.mjs` and `mediapipe-runner.mjs` |
| Camera start/stop | `app.mjs:895–986,843–893` | **Not run** (no permission) |
| Pose init | `mediapipe-runner.mjs:91–151` | **Verified** Heavy/GPU without frames |
| Per-frame detect | `app.mjs:671–790` | **Not run** live; Node mocks in `mediapipe-scaling.test.mjs`, `clip-runner.test.mjs` |
| 2D/3D/auto angles | `frame-angles.mjs`, `angle-calculations.mjs` | **Verified** unit tests; **not** vs mocap |
| Exercises | `exercises/*.mjs` | **Verified** synthetic state tests; **not** real reps |
| Overlay | `overlay-renderer.mjs`, `app.mjs:595–638` | DOM contract tests; **not** visual alignment |
| Record/replay/export | `session-recorder.mjs`, `video-store.mjs`, `timeline-player.mjs` | Node tests with mock MediaRecorder/IDB; **not** browser IDB/MediaRecorder |
| Settings persist | `settings-manager.mjs` | **Verified** `settings.test.mjs` |
| Audio cues | `audio-cues.mjs`; flag-on by default `settings-schema.mjs:46` | Unit tests; Web Audio on device **not run** |
| Feature flags | `extension-contracts.mjs:7–51` | Gesture/avatar/paint/challenges **false**; MovementChallenge **not imported** by `app.mjs` |

---

## 5. Suspected calculation defects

Each item is a **source hypothesis**. None were measured on hardware this card.

1. **Hip is trunk–thigh, labelled as hip flexion.** `angle-calculations.mjs:11–12` uses shoulder–hip–knee. `angle-convention.mjs:7–8` admits MediaPipe hips are not a pelvis. Clinical `180 − interior` (`angle-convention.mjs:38`) therefore is not ISB hip flexion. **Repro:** unit geometry in `biomechanics.test.mjs` / `angle-calculations-3d.test.mjs`. **Not run:** goniometer comparison.

2. **Tilt correction does not reach the numbers that drive coaching.** `correctImageRoll` runs only in `renderTelemetry` (`app.mjs:389–392`). `processFrame` (`app.mjs:745–772`) computes joint angles and exercise state from uncorrected landmarks. Trunk/shank HUD can disagree with knee HUD and with CSV. Default is off, so the live default is consistent; enabling the beta setting is the defect path. **Repro (not run):** enable tilt correction, roll the phone, compare knee vs trunk.

3. **2D sagittal “un-foreshorten” by stretching x.** `getJointAngles` (`angle-calculations.mjs:70–77`) inflates `width` by `1/cos(yaw)`. That is not a 3D reconstruction; it changes `angleAt` in a yaw-dependent way while landmarks stay image-plane. Blend with 3D (`frame-angles.mjs:64–65`) can hide or double-count the hack. **Repro:** `frame-angles.test.mjs` (logic); accuracy vs yaw needs clips (**not run**).

4. **Kinematic constraint is independent segments, not a rooted skeleton.** `kinematic-filter.mjs:93–127` scales each child along its current ray after calibrating on the same noisy depths it is meant to suppress. Early frames (count &lt; 5) pass unconstrained; a bad standing length locks in (`alpha` 0.02 thereafter). No joint-angle preservation — only length. **Repro:** `kinematic-filter.test.mjs`. Live depth lock **not run**.

5. **Overlay / telemetry desync by design.** Interpolator + 40 ms prediction (`pose-interpolator.mjs:9–14`, `app.mjs:242–243,605`) moves bones; `appState.lastAngles` stay at last inference (`app.mjs:765`). Degree badges can disagree with the drawn pose.

6. **Session compare is not the same movement.** `session-compare.mjs:14–21` pairs the *i*-th finite sample. Different cadence or dropped frames compare unrelated phases. README limit 9 (`README.md:662`) matches source.

7. **Clinical UI vs interior export.** Users copying CSV (`export-helpers.mjs:41–48`) get interior ~180° straight while the HUD shows ~0° flexion (`formatAngle`). Easy misread. **Repro:** `sessions.test.mjs` export shape; visual **not run**.

8. **Squat thresholds are interior degrees.** `squat-exercise.mjs:61–62` 115/155. HUD clinical squat “depth” is `180 − knee`. Operators tuning from the HUD will invert thresholds. Code comment at `squat-exercise.mjs:3` says the algorithm is preserved from an older prototype.

9. **One Euro 2D leaves `z` unsmoothed** (`pose-filter.mjs:119`) while 3D has its own filter. Image-z is unused for 2D angles (x,y only) — low live impact — but compact recordings store that raw z (`session-recorder.mjs:95–97`).

---

## 6. Bottlenecks

| Bottleneck | Anchor | Evidence |
| --- | --- | --- |
| Main-thread `detectForVideo` | `app.mjs:680–682` | Blocks rAF/input. Live FPS **unknown** here. Adaptive fallback threshold 110 ms (`adaptive-controller.mjs:18`) implies authors expected slow Heavy. |
| Canvas downscale copy | `mediapipe-runner.mjs:173–185` | Extra GPU/CPU blit per inference. |
| Model download | jsDelivr + `storage.googleapis.com` | First start needs network. Offline **not run**. |
| ~35 inf/s cap vs 60 fps camera | `app.mjs:219`, `app.mjs:660–661` | Every other frame on 60 fps; dropped-frame HUD excludes these skips (`README.md:367` matches `frame-clock`). |
| localStorage telemetry | `session-storage.mjs:7` max 20; JSON landmarks | Large sessions evict; video is IDB but JSON still quota-bound. Tests cover eviction (**verified** Node). Browser quota **not run**. |
| MediaRecorder on the live stream | `session-recorder.mjs:52–65` | Encode + pose on one main thread; interaction **not measured**. |

---

## 7. Incomplete paths

| Path | Anchor | Status |
| --- | --- | --- |
| Worker inference | `worker-bridge.mjs`; unused by `app.mjs` | Stub / probe only. **Rebuild candidate** if off-main-thread is required; not wired. |
| Movement challenge UI | `movement-challenge.mjs`; flags default false `extension-contracts.mjs:47–50` | Tests only. Flag-off. |
| Gesture / VRM / paint | `extension-contracts.mjs:9–12` | Contracts only. |
| Tilt-corrected joint angles | `app.mjs:386–392` vs `671–772` | HUD segments only. |
| `privacy.localProcessingOnly` | `settings-schema.mjs:50–52,144` | Always true; does not stop CDN or `odml.pa.googleapis.com` log. |
| Offline asset bundle | README future `README.md:700` | Not present. First run **requires** network. |
| Validation vs Kinovea/OpenSim | `bench/validate.mjs`, `docs/validation.md` | Harness exists; **no real-data results**. |
| Paired-clip bench | `bench/clip-runner.*` | HTTP 200 on the page in smoke; **no clip loaded**. |
| Camera flip / facing | `app.mjs:925` | Source-traced; hardware **not run**. |
| iOS Safari MediaRecorder | `session-recorder.mjs:28–34` | webm-first; mp4 later. **Unknown**. |
| Multi-person | `numPoses: 1` `mediapipe-runner.mjs:113` | Out of scope. |
| NVR ↔ KineLab bridge | none | No RTSP, no shared session. **Do not treat as one product.** |

---

## 8. README / source inconsistencies

| Topic | Docs | Source / measurement |
| --- | --- | --- |
| Test count | 74 (root README:94); 193 / 27 files (KineLab README:640) | **248 / 31 files, exit 0** |
| Inference period | 75 ms / 13.3/s (README:150) | 28 ms / ~35/s (`app.mjs:219`) |
| Primary scheduler | rAF diagram (README:122) | rVFC + rAF fallback (`app.mjs:651–662,640–648`) |
| Record video | Contradicts itself (README:191 vs 661 vs 699 vs 776) | MediaRecorder + IndexedDB implemented |
| Dropped-frame metric | “does not currently account for every skipped input frame” (README:658) | `missedFrames` from `presentedFrames` (`app.mjs:657`) — still 0 without rVFC |
| Adaptive fallback | Needs capture restart (README:657) | Live `initialize` (`app.mjs:800`) |
| Architecture tree | Omits `frame-clock`, `kinematic-filter`, `pose-interpolator`, `world-pose-filter`, `offline-analysis`, `device-level`, `auto-frame`, `rep-analysis`, … (README:546–590) | `git ls-files apps/kinelab-motion/src` |
| Exercise registry comment | “Register 5 core” (`exercise-registry.mjs:17`) | Six `register` calls |
| Windows | NVR “ffmpeg fix needed” (root README:107) | KineLab served on Windows in this lane |
| Worker iOS | Research doc says exclusion outdated | `worker-bridge.mjs:47–51` still excludes; unused |

KineLab README header (`README.md:4`) is dated **November 17, 2026** and is the better narrative, but several limits in §13 were already fixed in source.

---

## 9. Retain / optimize / replace / rebuild

No stack pick. Classification of **what is already here**:

| Verdict | What | Why |
| --- | --- | --- |
| **Retain** | ES module split (`tracking/`, `filters/`, `biomechanics/`, `exercises/`, `overlays/`, `sessions/`); Node tests without npm; `serve.py` localhost bind; session quota rollback; `frame-clock.mjs`; exercise registry; settings schema + freeze; clinical-vs-interior split in code (if docs catch up) | Load-bearing and test-backed |
| **Optimize** | Main-thread inference scheduling, adaptive canvas size, UI 80 ms throttle (`app.mjs:248,687`), interpolator display path | Keep architecture; measure on hardware before changing |
| **Replace (docs/stubs, not runtime)** | Root and KineLab README counts/limits/architecture tree; unused `WorkerBridge` iOS comment; “5 core exercises” comment | They actively mislead the next worker |
| **Rebuild (behavior, still in this codebase)** | Session compare (needs time/phase alignment); privacy flag vs CDN+odml log; tilt correction scope; ordinal/clinical export story | Current code cannot meet the documented intent without a redesign of those features |
| **Do not rebuild in this lane** | MediaPipe Pose Landmarker 1.2.3 path, exercise modules as heuristics, GPL NVR/native clients | Out of scope; no replacement estimator chosen |

Experimental flags stay off except `AUDIO_CUES` (default on) and `predictiveOverlay` (default on, display-only).

---

## 10. Privacy note (pointer)

Card 03 left this as source-only. **Card 04 ran the clean-profile UX/network observation** — see §13. Short remainder from source that the live run confirmed:

- Frames are not POSTed by app code; inference is in-browser after model load.
- First successful `initialize` **does** fetch jsDelivr + Google `.task` and POSTs `odml.pa.googleapis.com/v1/log` (payload is protobuf, not media; §13.7).
- Recordings: localStorage telemetry + IndexedDB video, origin-scoped, not encrypted.
- `referrer: no-referrer` on `index.html:7` (**verified** empty `referer` on the odml POST).
- Participant media is not in Git.

---

## 11. Commands and outcomes (card 03)

Run from `C:/Users/soren/Projects/clearcam-pt-kanban`.

| Command | Exit | Result |
| --- | ---: | --- |
| `git rev-parse --abbrev-ref HEAD` | 0 | `clearcam-pt-upgrade` |
| `git log -1 --oneline` at start | 0 | `ac48d7f docs(kinelab): record baseline suite and localhost smoke` |
| `git ls-tree --name-only HEAD` | 0 | `.gitattributes` `.gitignore` `LICENSE.md` `PULL_REQUEST.md` `README.md` `android` `apps` `clearcam.py` `detection` `docs` `images` `ios` `llm` `mainview.html` `models` `ocsort_tracker` `render.yaml` `requirements.txt` `test` `utils` |
| `git ls-files apps/kinelab-motion/src apps/kinelab-motion/bench apps/kinelab-motion/tests` | 0 | 58 `src` + 9 `bench` + 31 `tests` = 98 paths |
| `git grep -n -E "getUserMedia\|detectForVideo\|MediaRecorder\|indexedDB\|requestVideoFrameCallback" -- apps/kinelab-motion` | 0 | 65 matching lines |
| `test -s apps/kinelab-motion/docs/clearcam-upgrade/CLEARCAM_REPOSITORY_AUDIT.md` | 0 | Non-empty (this file) |
| `python -m pygount …` | 1 | GitPython `Bad git executable`; **not used** |
| Line-count walk (Python pathlib) | 0 | §2.1 |
| Live camera / `detectForVideo` on media | — | **Not run** |
| `git diff --exit-code 821149313e5560cabda9fed4fbf25b347111b7e2 -- apps/kinelab-motion/src apps/kinelab-motion/index.html apps/kinelab-motion/styles.css` | 0 | Pinned app source unchanged |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | 0 | 248 tests, 248 passed, 0 failed/skipped/cancelled/todo; 660.0568 ms |

No red→green production test: this card is documentation-only. Predecessor already recorded 248/248 on the pinned tree.

---

## 12. Gaps for downstream cards

Card 04 closed permission, keyboard/contrast/reflow/reduced-motion, tracking-lost, record/replay/delete/export, and asset-vs-media-vs-odml on this Windows checkout. Remaining:

- Hardware FPS / E2E overlay latency / overlay-to-limb alignment on a mirrored phone camera.
- Safari/iOS MediaRecorder (webm-first MIME) and a real permission **dialog** (this run auto-granted hardware via `--use-fake-ui-for-media-stream`; headless denied without that flag).
- Offline-first model load with an empty HTTP cache (this Chrome process had `transferSize: 0` on the Heavy `.task`).
- Consented/synthetic paired clips for accuracy (`bench/clip-runner`); still no clinical validation.
- Do not modify `clearcam.py`, `android/`, `ios/`, or push/merge/deploy.

**Retain the pinned app.** Next writers should treat KineLab README §13 limits as **suspect until re-checked against source**, and treat this audit’s file:line table as the processing map.

---

## 13. Observed UX / privacy (card 04)

Measured 2026-12-05 from `C:/Users/soren/Projects/clearcam-pt-kanban` on `clearcam-pt-upgrade`. Starting HEAD `1414302d542663b91e6c3d939f77d338cf0cc27a`. App source vs pin `821149313e5560cabda9fed4fbf25b347111b7e2` was unchanged. `python apps/kinelab-motion/serve.py 4173` bound `127.0.0.1:4173`. Screenshots: `apps/kinelab-motion/docs/clearcam-upgrade/evidence/ux/`. No production code edited. No clinical claim.

### 13.1 Emulator vs hardware (do not mix)

| Lane | What it is | What ran |
| --- | --- | --- |
| **Emulator** | Chrome DevTools MCP, `HeadlessChrome/158`, isolated context `kinelab-ux-audit-clean` (clean origin storage). Viewport resized in-process; mobile = `Emulation.setDeviceMetricsOverride` 390×844 @ 2x, `isMobile`/`hasTouch`. | Launch, keyboard, settings, permission-denied, synthetic `canvas.captureStream` camera, tracking-lost, record/replay/export/delete, stop-camera, reduced-motion, reflow. Screenshots 01–07. |
| **Hardware** | Headed `Chrome/158` (UA **without** `HeadlessChrome`), new `--user-data-dir` under Hermes scratch, `--use-fake-ui-for-media-stream` (auto-accept, **no native dialog observed**). PnP: `Integrated Webcam` and `Integrated IR Webcam` both Status=OK. | `enumerateDevices` + `getUserMedia({audio:false,video:true})` on `http://localhost:4173/`. Track label `Integrated Webcam (0bda:557f)`, settings 640×480 @ 30 fps, `facingMode: user`, then **immediate `track.stop()`** (`readyState` live → ended). **No frames saved, no screenshot of the sensor.** IR camera did **not** appear as a `videoinput`. |

The synthetic stream is **not** the laptop camera. The hardware probe did **not** run MediaPipe, record, or the UI journeys.

### 13.2 Launch (emulator)

`http://localhost:4173/` → `document.readyState === 'complete'`, `isSecureContext: true`, `protocol: http:`, `getUserMedia` present. Status: “Ready. Allow camera access when prompted.” Tracking pill: “Waiting for camera” (STANDBY). Record/Stop/Flip disabled. Sessions badge 0.

On first paint, **no** jsDelivr / Google / odml requests — only 52 localhost GETs (HTML, CSS, ES modules). Model fetch waits until camera start succeeds.

localStorage already had `kinelab_motion_settings_v2` after load (defaults). Index empty.

Footer still reads “No recording or video upload.” Privacy banner (settings) already contradicts that and names Google metrics. **Stale copy, observed live.**

Evidence: `03-launch-desktop-1440.png` (two-column workspace at 1440×900, `grid-template-columns: 1001px 320px`). `01-launch-1028px.png` is the same page under the 1050px breakpoint (telemetry stacked).

### 13.3 Keyboard, contrast / non-color status, reduced motion, reflow

**Keyboard (native Tab, emulator).** From SETTINGS, Tab landed on **Start camera** (`:focus-visible`, outline `rgb(136, 245, 223) solid 2px` / offset 3px). Disabled Stop / Flip / Record are **not** in the tab order. Programmatic focus walk: home link → Sessions → Settings → Start camera → exercise select → model select → angle/arc checkboxes → AUTO/3D/2D toggle → Reset count, then wrap. The AUTO/3D/2D toggle used a different outline (`rgb(255,255,255) solid 3px`, offset 0) under scripted `.focus()` — **unknown** whether that is headless `:focus-visible` vs the CSS rule.

**Contrast / non-color.** Tracking status is text **and** colour:

| State | Pill text | HUD | Classes / colour |
| --- | --- | --- | --- |
| Waiting | Waiting for camera | STANDBY | `tiny-status`, text `rgb(133,146,168)`, dot `rgb(123,139,165)` |
| Lost (synthetic live) | Step into camera view — No body detected | **NO POSE** | `tiny-status is-warning`, text+dot `rgb(246,208,153)` |
| Permission error | Camera permission denied. … | (idle) | `#app-message.is-error`, `rgb(255,181,174)` — text, not colour alone |
| Unavailable angles | — | — | `.angle-value.unavailable` `rgb(82,96,117)` |
| Alignment | PARALLEL vs **UNKNOWN** | | `.segment-badge` words change; colour stayed mint `rgb(114,240,213)` on UNKNOWN |
| Symmetry | BALANCED vs **NO DATA** | | word change |

WCAG contrast ratios were **not** measured with a meter.

**Reduced motion (emulator).** `prefers-reduced-motion: reduce` → `matchMedia` true. `.rec-pulse` `animation-name: none` / duration 0s; `.ambient` and `.meta-button` `transition: none`. CSS `@media (prefers-reduced-motion: reduce)` at `styles.css:492–497`.

**Narrow viewport (emulator, not a phone).** 390×844 @ dpr 2, `max-width: 680px` true. Workspace one column (`366px`). `.hero-index` and `.hud-bottom-left` `display: none`. `overflow-x` false (`scrollWidth === 390`). Start-camera focus ring still visible. Evidence: `07-narrow-390-reduced-motion.png`. **Not** a hardware phone.

### 13.4 Settings

SETTINGS opens `<dialog>` “Studio Settings” with tabs Camera / Tracking / Overlays / Exercise / Privacy (`aria-selected` toggles). Privacy tab: “Local-Only Execution”, 0 sessions (~0 KB), Clear All Data, Reset Defaults. Evidence: `02-settings-privacy.png`.

There is **no** extra recording-consent dialog. The Record control is the consent surface. The privacy banner admits MediaPipe “anonymous performance and usage metrics to Google.” `privacy.localProcessingOnly` staying true in settings does **not** block CDN or odml (observed).

### 13.5 Permission and camera lifecycle

**Emulator, real `getUserMedia`:** Start camera → `#app-message` “Camera permission denied. Enable camera access in browser settings and retry.” (`NotAllowedError` path in `app.mjs:978–979`). Stop/Record stayed disabled. **No** model/CDN/odml requests on this failed start. Evidence: `04-permission-denied-headless.png` (error text is below the 1440×900 fold; DOM `is-error` is the measurement).

**Emulator, synthetic stream (not hardware):** patched `getUserMedia` to `canvas.captureStream(30)` 640×480 drawing “SYNTHETIC NO-POSE FRAME”. Constraints requested were still `{ audio: false, video: { facingMode: { ideal: "environment" }, 720p, frameRate ideal 30 max 60 } }`. Start camera → “Initializing HEAVY model (GPU)…” → “Tracker ready: HEAVY (GPU)”. Video 640×480 playing. LIVE badge. Record enabled.

**Hardware (headed, auto-grant):** `getUserMedia` **ok** on Integrated Webcam; tracks stopped at once. Native prompt **not** observed. Phone / Safari permission **not run**.

**Stop (emulator, after synthetic live):** “Camera stopped. Frames and tracks cleared from memory.” `video.srcObject` null, pill back to Waiting for camera, STANDBY, Record disabled. Synthetic track `readyState: ended`.

### 13.6 Tracking lost (emulator, synthetic)

No person in the canvas. After Heavy/GPU init:

- HUD **NO POSE**; pill “Step into camera view — No body detected” (`is-warning`).
- Inference ~29–30 FPS, Heavy, ~7–13 ms listed (headless GPU numbers — **not** a hardware FPS claim).
- Joints “—”; squat alignment **UNKNOWN**; symmetry **NO DATA**; squat cue “Knee landmarks unavailable…”.
- Recorded frames later stored `status: "tracking-lost"`, `landmarks: null`.

Evidence: `05-tracking-lost-synthetic.png`. Sit-to-stand “Body tracking lost…” string was **not** exercised (squat module).

### 13.7 Record / replay / export / delete (synthetic only)

Record (~23 s of the labelled canvas):

- Live copy: “Session recording started. Video and joint telemetry storing locally.” Button “Stop REC”, timer 00:06…00:23.
- Save: “Session recorded: 682 frames, 0 reps saved.” Sessions badge 1. Analytics drawer opened with replay video of the **same synthetic canvas** (📹 in the session list).
- localStorage: `kinelab_sessions_index_v1` + `kinelab_session_data_session_1796509145888` (160 156 chars). Index `hasVideo: true`. JSON had **no** `videoBlob`. All 682 frames `landmarks: null`, angles null, `status: "tracking-lost"`. MIME claimed `video/webm;codecs=vp9,opus` despite **no audio track**.
- IndexedDB `kinelab_motion_media_v1` / `session_videos`: one row, 173 454 bytes, same MIME.

Replay: Play → Pause, scrubber 6.3s / 23.4s [f:183] while video showed the synthetic frame. Chart empty (no angles). Results: 00 reps, 00:23, peak —, “0 reps” reliable.

Export (hooked `<a download>`): `session_1796509145888.json` and `.csv`, **blob:** URLs. No new remote requests. CSV columns are interior angles (`export-helpers.mjs`); this session’s cells were empty because angles were null.

Delete: “Session deleted from local storage.” Badge 0. localStorage session data key gone; index `[]` (key remains). IDB `getAll()` **empty**. Replay placeholder “Telemetry Replay (No camera video stream recorded)”.

Stop camera after delete: §13.5.

Evidence: `06-replay-drawer-synthetic.png`. Blob files were **not** added to Git.

### 13.8 Network vs storage (emulator)

Launch (camera not started): localhost app assets only.

After synthetic camera + Heavy init (performance resource timing + DevTools):

| URL | Role | Notes |
| --- | --- | --- |
| `http://localhost:4173/**` | App JS/CSS/HTML | Not media, not measurements |
| `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/+esm` | SDK | HTTP 200, ~39 KB, h2 |
| `…/wasm/vision_wasm_internal.js` | WASM glue | HTTP 200, ~67 KB |
| `…/wasm/vision_wasm_internal.wasm` | WASM | HTTP 200, ~3.3 MB, h3 |
| `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task` | Model weights | HTTP 200; **this process** `transferSize: 0` / `encodedBodySize: 0` — treat as **cached or opaque**; not a cold-download measurement |
| `POST https://odml.pa.googleapis.com/v1/log` | MediaPipe telemetry | HTTP 200. `content-type: application/x-protobuf`, `content-length: 90`. Empty `referer`. `origin: http://localhost:4173`. Response body empty. Protobuf text includes `1.2.3`. **Not** a video or landmark dump at 90 bytes. Client API key present in `x-goog-api-key` (SDK-bundled; not reproduced here). |
| `OPTIONS` same odml URL | CORS preflight | HTTP 200 |
| `GET blob:http://localhost:4173/…` | Replay of **local** WebM | HTTP 206 range; not an upload |

**Not observed:** POST of camera frames, session JSON, or CSV to any host. Export stayed `blob:`. Recording did not add remote media URLs.

`privacy.localProcessingOnly` did not prevent the HTTPS SDK/model/odml traffic.

### 13.9 HTTPS

`serve.py` is **HTTP** on `127.0.0.1`. Browsers treat `http://localhost` as a **secure context** (`isSecureContext: true` on both headless and headed). Camera APIs ran. Model/SDK/odml fetches were **HTTPS**. TLS for the app origin itself was **not** stood up. Non-localhost HTTP (LAN bind) was **not** tried; source still gates on `isSecureContext` (`app.mjs:897–899`).

### 13.10 Unknowns (not assumed)

- Native camera-permission **dialog** UX (only denied-without-prompt in headless, auto-grant on headed).
- Hardware live pose, FPS, overlay alignment, Flip/facing on the Integrated Webcam.
- IR webcam as a `getUserMedia` device.
- Safari / iOS / Android Chrome.
- Cold (empty-cache) Heavy `.task` bytes.
- odml protobuf fields beyond the visible `1.2.3` and 90-byte length (not decoded).
- Whether vp9+opus MIME records silent opus or video-only on this machine (blob size 173 454 bytes for ~23 s).
- WCAG numeric contrast.
- Paired-clip bench and real-rep recording.

### 13.11 Commands and outcomes (card 04)

Run from `C:/Users/soren/Projects/clearcam-pt-kanban`.

| Command | Exit | Result |
| --- | ---: | --- |
| `git rev-parse --abbrev-ref HEAD` | 0 | `clearcam-pt-upgrade` |
| `git log -1 --oneline` at start | 0 | `1414302 docs(kinelab): audit repository and KineLab processing pipeline` |
| `python apps/kinelab-motion/serve.py 4173` | running | `127.0.0.1:4173` |
| `curl -fsS -o NUL -w '…' http://localhost:4173/` | 0 | HTTP 200, 34316 bytes |
| Chrome DevTools isolated context + headed CDP probe | 0 | §13.1–13.9 |
| `node --test apps/kinelab-motion/tests/dom-contract.test.mjs apps/kinelab-motion/tests/session-recorder-video.test.mjs apps/kinelab-motion/tests/video-store.test.mjs` | 0 | 7 passed, 0 failed; 78.1815 ms |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | 0 | 248 passed, 0 failed/skipped/cancelled/todo; 1229.403 ms |
| `test -s apps/kinelab-motion/docs/clearcam-upgrade/CLEARCAM_REPOSITORY_AUDIT.md` | 0 | this file |
| `git diff --exit-code 821149313e5560cabda9fed4fbf25b347111b7e2 -- apps/kinelab-motion/src apps/kinelab-motion/index.html apps/kinelab-motion/styles.css` | 0 | pinned app unchanged |

No red→green production test: documentation and evidence only. Experimental flags were not turned on. NVR / native clients not modified. No push / merge / deploy.

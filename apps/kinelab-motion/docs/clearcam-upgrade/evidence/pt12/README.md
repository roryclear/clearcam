# PT 12 — Camera lifecycle evidence

**Base:** `c1bd384cea8588352d0c480622dc1daa913aa84d` on `clearcam-pt-upgrade`. Scope: the KineLab Motion camera lifecycle and its MediaPipe runner. Input was synthetic; no optical camera or participant media was used.

## Reproduced gaps and fixes

- Stop invalidated the app's session but a retired runner could still resolve WASM, create a model, publish loading status, or start CPU/model fallback after an in-flight load was rejected. Guard both SDK and WASM continuations and failed model attempts by runner generation. Close any already-created landmarker that arrives late (the existing disposal path), and clear the runner's initializing flag on Stop. This does **not** cancel an SDK import, camera permission prompt, or model creation already handed to the browser/SDK; late resources are discarded rather than reused.
- A video track's `ended` event left the app LIVE. The current stream now owns a listener that uses the normal Stop path, announces reconnect/restart guidance, and is removed before teardown or switch. Stale streams cannot stop a newer camera session.
- A model-stage `NotAllowedError` was reported as denied camera permission. Startup now gives model/network and model-choice guidance for tracker load failures; real `getUserMedia` denial still points to browser camera settings without initializing the model.
- Browser smoke caught a recording-finish race: the saved session loaded into replay after Stop and repainted the **camera** canvas. The camera canvas now belongs only to the live path; the dedicated replay overlay and session saving are unchanged.

## Commands and outcomes

| Check | Result |
| --- | --- |
| `node --test apps/kinelab-motion/tests/camera-lifecycle.test.mjs` | RED, exit `1` before relevant fixes: stale SDK/WASM continuation created work (one unexpected request), stale rejection scheduled CPU fallback, disconnect stayed `LIVE`, model failure showed camera-permission copy, and completed playback repainted the camera canvas. GREEN, exit `0`: 10 passed, including denial, late permission, Stop during model creation, repeated start/flip/Stop, and separate replay drawing. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit `0`: 258 passed, no failures, skips or cancellations. Baseline on the predecessor: exit `0`. |
| `python -u apps/kinelab-motion/serve.py 4173` | Started in a separate terminal; loopback service verified via HTTP. |
| `curl -fsS -o /dev/null http://localhost:4173/` | Windows curl exited `23` on the `/dev/null` output path. Both `curl -fsS -o NUL -w 'HTTP %{http_code}\n' http://localhost:4173/` and Bash stdout redirect to `/dev/null` exited `0`; native null probe returned HTTP `200`. |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt12/smoke.mjs` | The initial browser run exited `1` on the post-recording camera-canvas check. Two successful isolated-context runs exited `0`; the retained run is [smoke-results.json](smoke-results.json). |
| `node --check` on both runtime modules, the test and the smoke script; `git diff --check` | Exit `0`. |

## Loopback smoke

On headless Chrome `158.0.8127.108`, use the dedicated Chromium fake device. The browser's permission setting was overridden for the test context (not a real user-facing prompt); the SDK/model failure and subsequent landmark output were controlled. `getUserMedia`, video playback, both canvases, MediaRecorder and the local session stores were real browser APIs.

1. Denial: `NotAllowedError`, OFFLINE, no model attempts and Start offered again.
2. Grant, then fail loading the SDK/model: the already-acquired track ended, preview detached, controls returned to OFFLINE and model retry advice was shown.
3. Retry and switch: LIVE at 1280 × 720 with a painted overlay. Requested facing changed `environment` → `user`. The old track ended and the old landmarker closed once. All requests retained `audio: false`.
4. Explicit Record followed by camera Stop: the run saved 12 telemetry frames and a 24,873-byte browser-generated WebM blob in the isolated context. The camera track ended, the landmarker closed once, inference calls stopped and the camera canvas remained blank after recording finished. The MIME string lists a codec option; this is not an audio-track measurement. No audio track was acquired by the live path.
5. A further Start/Stop ended cleanly: detached preview, zero camera-overlay pixels, and no remaining app worker targets. The default architecture is still main-thread inference; this is not a worker implementation or worker-performance claim. No uncaught page exception was observed; the two app console errors correspond to injected denial and model failure.

### Reproduce on Windows (Git Bash)

From the repository root, run the server above in one terminal. In a separate terminal launch a disposable Chrome instance, then run the smoke script from the root:

```bash
profile=$(mktemp -d "$TMPDIR/pt12-chrome.XXXXXX")
'C:/Program Files/Google/Chrome/Application/chrome.exe' \
  --headless=new --disable-gpu --disable-extensions --disable-background-networking \
  --no-first-run --no-default-browser-check --enable-automation \
  --disable-background-timer-throttling --window-size=1440,900 \
  --remote-debugging-address=127.0.0.1 --remote-debugging-port=4742 \
  --user-data-dir="$(cygpath -m "$profile")" \
  --use-fake-device-for-media-stream about:blank
```

The [smoke driver](smoke.mjs) verifies the fake-device flag before starting the camera and disposes the test browser context, including its synthetic session. Only aggregate outcomes are retained; no media is stored in this evidence directory. Stop the dedicated Chrome process and server when finished.

**Limits:** This run did not test an optical device, hardware unplug, a native permission prompt, mobile browsers, or live MediaPipe network/model availability. It does not qualify participant capture, strict-local egress, clinical measurement or diagnosis. No dependency or feature-flag default changed.

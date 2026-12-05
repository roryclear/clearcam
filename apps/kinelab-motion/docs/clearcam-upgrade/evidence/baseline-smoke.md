# ClearCam PT 02 — Baseline suite and localhost smoke

Measured 2026-12-05 in `C:/Users/soren/Projects/clearcam-pt-kanban` on `clearcam-pt-upgrade` (Windows, Git Bash). `git rev-parse HEAD HEAD^` exited 0: the starting HEAD, `88ea1ef359eebe119c062425942675cc8e6e0e8e`, added only the predecessor's `environment.md` on top of pinned source `821149313e5560cabda9fed4fbf25b347111b7e2`. `git status --short` was empty before testing.

## Existing suite and source parity

| Command | Exit | Observed result |
| --- | ---: | --- |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | 0 | Node v24.23.0: 248 tests, 248 passed, 0 failed, 0 cancelled, 0 skipped, 0 todo; runner reported 0 suites and 1214.0788 ms. The glob covered 31 tracked test files. |
| `git diff --exit-code 821149313e5560cabda9fed4fbf25b347111b7e2 -- apps/kinelab-motion/src apps/kinelab-motion/index.html apps/kinelab-motion/styles.css` | 0 | Empty diff. |
| `git diff --exit-code 821149313e5560cabda9fed4fbf25b347111b7e2 -- apps/kinelab-motion ':!apps/kinelab-motion/docs/clearcam-upgrade/evidence'` | 0 | Empty diff, including server, bench, and tests. |

`regressions.test.mjs` emitted `QuotaExceededError` and a simulated video playback `NotSupportedError` while exercising fallback paths; those tests passed. The suite does not establish live camera operation or accuracy.

## Loopback HTTP

`curl -fsS --max-time 3 -o /dev/null http://localhost:4173/` exited 7 (connection refused) before startup. Started `python apps/kinelab-motion/serve.py 4173` in a separate tracked session with `PYTHONUNBUFFERED=1` (Python 3.15.2, launch wrapper exit 0). `netstat -ano -p tcp` showed `127.0.0.1:4173` listening; HTTP requests connected to `127.0.0.1`.

| Command | Exit | Observed result |
| --- | ---: | --- |
| `curl -fsS -o /dev/null http://localhost:4173/` | 23 | Client write error (`client returned ERROR on write of 16384 bytes`). A repeat with status reporting saw HTTP 200 but wrote 0 bytes to `/dev/null`. This was a client-side failure with the native Windows curl (8.23.0); the same GET succeeded with `NUL`. |
| `curl -fsSI http://localhost:4173/src/app.mjs` | 0 | `HTTP/1.0 200 OK`, `Content-type: text/javascript`, `Content-Length: 73044`, `Cache-Control: no-cache, no-store, must-revalidate`. |

Successful GET rerun (each curl exited 0):

```bash
for path in / /index.html '/styles.css?v=2.6' '/src/app.mjs?v=2.6' /src/tracking/mediapipe-runner.mjs /bench/clip-runner.html /bench/clip-runner.mjs; do
  curl -fsS -o NUL -w '%{http_code} | %{content_type} | %{size_download} bytes | %{remote_ip}\n' "http://localhost:4173$path"
  printf '%s curl_exit=%s\n' "$path" "$?"
done
```

| Path | HTTP | Content type | Bytes |
| --- | ---: | --- | ---: |
| `/` | 200 | `text/html` | 34316 |
| `/index.html` | 200 | `text/html` | 34316 |
| `/styles.css?v=2.6` | 200 | `text/css` | 25422 |
| `/src/app.mjs?v=2.6` | 200 | `text/javascript` | 73044 |
| `/src/tracking/mediapipe-runner.mjs` | 200 | `text/javascript` | 8170 |
| `/bench/clip-runner.html` | 200 | `text/html` | 3628 |
| `/bench/clip-runner.mjs` | 200 | `text/javascript` | 24704 |

## Browser, camera, and model

- **Browser shell:** Fresh local Chrome `156.0.8078.80` (browser tool exit 0). Both pages reached `document.readyState === 'complete'` with navigation status 200 and no errors recorded by hooks for `console.error`, window errors, and unhandled rejections. The main page rendered “Make movement visible.” and its offline camera placeholder; all 51 resource timing entries returned 200. The bench rendered “Paired-clip bench”; 22 resource timing entries returned 200 and `/favicon.ico` returned 404. No clip was loaded.
- **Camera permission and hardware: not exercised.** The pages reported a secure context and exposed `navigator.mediaDevices.getUserMedia`. No camera control was activated and no permission prompt was triggered, so there is no allowed/denied result. Camera availability, streaming, and end-to-end live inference remain unverified; no hardware or permission failure was observed.
- **Model initialization: passed without camera or media.** In the main page's browser context, ran the existing runner independently of camera startup (browser tool exit 0):

  ```js
  const { MediaPipeRunner } = await import('/src/tracking/mediapipe-runner.mjs');
  const runner = new MediaPipeRunner();
  try {
    console.log(await runner.initialize('heavy', s => console.log(s)));
  } finally {
    runner.close();
  }
  ```

  The probe collected `Loading MediaPipe vision tasks library…`, `Initializing HEAVY model (GPU)…`, `Tracker ready: HEAVY (GPU)` and `{ success: true, model: 'heavy', delegate: 'GPU' }`. Browser timing reported HTTP 200 for jsDelivr `@mediapipe/tasks-vision@1.2.3/+esm`, `wasm/vision_wasm_internal.js`, `wasm/vision_wasm_internal.wasm`, and Google's `pose_landmarker_heavy.task`. It also reported 200 for `https://odml.pa.googleapis.com/v1/log` during initialization; request payload was not inspected. No initialization blocker was observed for Heavy/GPU in this run. No inference frames, camera/media samples, other model/delegate combinations, or offline run were exercised.

## Teardown

Stopped the tracked server with `process_manage` (`kill`, then `poll`: exited `-15`, explicitly reported as killed, not a natural exit). `curl -fsS --max-time 3 -o NUL http://localhost:4173/` then exited 7 (connection refused). `netstat -ano -p tcp | rg '127\.0\.0\.1:4173\s+0\.0\.0\.0:0\s+LISTENING'` returned no match (`rg` exit 1). No app fixes were made.

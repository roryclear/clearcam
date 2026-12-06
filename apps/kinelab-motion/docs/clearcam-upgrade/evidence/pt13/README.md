# PT 13 — Local recording and deletion evidence

Base: `f1d02d67d87f49b7c147bf667ba7653c74e22911`, branch `clearcam-pt-upgrade`. No runtime dependency, store schema, or experimental-flag default changed.

## What changed

- Starting the camera creates neither a session nor a video. **Record session** separately authorizes telemetry. **Include camera video (no audio)** applies to one recording only. The indicator names the active mode. The browser records only the existing video track; the saved format is reported from the recorded blob.
- The page discloses jsDelivr SDK/WASM and Google model downloads. Its `connect-src` policy permits same-origin connections and the pinned WASM/model paths, and excludes the SDK's separate Google usage-reporting endpoint. The policy and MediaPipe asset paths need to change together.
- Video writes/deletes are successful only when their IndexedDB transaction commits. If video fails, the explicitly authorized telemetry can still save. If telemetry cannot save, the staged video is removed; a failed cleanup is reported rather than hidden. Telemetry size excludes video and the session list checks actual video availability. There is no timed expiry; older sessions and linked videos can be evicted. Downloaded copies are not affected by app deletion.
- A video-delete failure keeps telemetry selectable so the action can be retried. Successful deletion removes both stores' records and clears the playback/ghost/chart/compare references and the replay URL. Partial telemetry-delete failure is reported without leaving the old video visible. Bulk delete also removes unindexed telemetry and orphaned blobs; it does not erase settings.

## Verification

| Command | Observed result |
| --- | --- |
| `node --test apps/kinelab-motion/tests/session-recorder-video.test.mjs apps/kinelab-motion/tests/video-store.test.mjs apps/kinelab-motion/tests/sessions.test.mjs` | RED (targeted runs, exit `1`): a stream enabled video by itself; success was returned on an aborted write or denied delete; failed telemetry removal lost its index entry; bulk delete did not remove residual telemetry; the recorder retained chunks after Stop. GREEN: exit `0`, 16 passed. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit `0`, 264 passed, no failures, skips or cancellations. |
| `python -u apps/kinelab-motion/serve.py 4173` | Ran on loopback; `curl -fsS -o NUL -w 'HTTP %{http_code}\n' http://localhost:4173/` exited `0`, HTTP 200. |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt13/smoke.mjs` | RED, exit `1`, for the missing one-shot opt-in, unenforced external connection allowlist, and a stale video badge after partial deletion on their respective revisions. Final GREEN, exit `0`; see [smoke-results.json](smoke-results.json). |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt12/smoke.mjs` | Exit `0` with the new explicit video opt-in; scripted denial, simulated model failure/retry, flip, video save on camera Stop, and teardown still pass. |

### Network, storage and export readback

A fresh Chrome `158.0.8127.108` context used a built-in synthetic video test pattern and a granted test permission. Real MediaPipe Heavy initialized; the driver supplied deterministic synthetic landmarks and one angle at the recorder boundary so the application exercised nonempty telemetry and exports. This does not test pose accuracy. The fake camera produced one video track and no audio tracks. Both stores were empty before Record. Default Record saved 12 telemetry frames and no video. With explicit opt-in, 12 telemetry frames and a 46,109-byte VP9 WebM were read back. The browser completed JSON and CSV downloads from `blob:` URLs; the driver checked the downloaded pose/angle fields and that the files still existed after app deletion. Test downloads and the browser context were disposed; no media or row-level telemetry is retained here.

Before the policy change, CDP observed the SDK attempt a delayed POST to Google's usage log during the storage-fault scenario. The request body and headers were not retained. With the policy, the browser reported a `connect-src` violation for a reserved test destination. The retained run observed 104 loopback HTTP GETs and four external HTTP 200 asset GETs at model start (SDK, WASM glue, WASM, model). No successful external POST, body-bearing external request, or external request during record/export/delete was observed. The trace retains only request classes, not any raw payload, credentials, full headers or query values.

Storage checks used real `localStorage` and IndexedDB with deterministic injected failures. The driver denied video deletion, denied telemetry removal after the video was gone, retried both, checked the replay URL no longer resolved, and read both stores back after reload. It also checked eviction at the 20-session cap, aborted a real IndexedDB transaction after `put` success, injected a telemetry quota error, exercised deletion during a pending save, and cleared a seeded residual video.

### Reproduce on Windows (Git Bash)

From the repository root, start `python -u apps/kinelab-motion/serve.py 4173` in one terminal. Start a dedicated Chrome in another:

```bash
profile=$(mktemp -d "$TMPDIR/pt13-chrome.XXXXXX")
'C:/Program Files/Google/Chrome/Application/chrome.exe' \
  --headless=new --disable-extensions --disable-background-networking \
  --no-first-run --no-default-browser-check --enable-automation \
  --disable-background-timer-throttling --window-size=1440,900 \
  --remote-debugging-address=127.0.0.1 --remote-debugging-port=4742 \
  --user-data-dir="$(cygpath -m "$profile")" \
  --use-fake-device-for-media-stream about:blank
```

Run the PT 13 smoke command above. The script checks the fake-device flag and disposable profile before acquiring the camera and removes its download folder in `finally`. Stop both dedicated processes after the run.

**Limits:** This covers one Chromium, one model path and an isolated tab, not the intended mobile/participant kit or strictly offline/worker egress qualification. Hosts still see ordinary model-download request metadata. Faults were injected, not a physical disk exhaustion test. The two stores cannot commit atomically across a crash or concurrent tabs; if storage remains inaccessible or a write is interrupted, retry or clear the site's browser data. This does not qualify participant capture, secure erasure, diagnosis or any clinical measurement.

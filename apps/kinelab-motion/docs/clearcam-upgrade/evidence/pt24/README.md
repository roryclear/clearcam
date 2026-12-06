# PT 24 — Live view and movement graph

The camera preview stays first and unobstructed. Tracking confidence and guidance are text, and tracker metrics are in a separate disclosure. The skeleton uses a dark outline and a solid stroke; degree badges are sized in display pixels and placed using their projected positions. Preview mirroring changes only display coordinates. The video and canvas share the same contain sizing and follow transform, with no CSS transition. No tracking model, experimental setting, recording format or dependency changed.

The live graph shows one selected joint, the latest usable estimate and its source, and a fixed 10-second / 0–180° plot. It uses gated observations (not overlay prediction), stores at most 600 observations in memory, and clears on stopping or changing exercise. Explicit invalid readings and unobserved live intervals longer than the existing 400 ms gate limit break the trace; a real zero remains a reading. The replay chart also breaks at withheld readings and keeps its original interior-angle convention and scrubber.

## Verification

Run from the repository root on `clearcam-pt-upgrade`, on top of PT 23 (`7b112e4a5e74f9a37d847c4e9f6474cfafa7318c`). The browser command takes an existing scratch directory outside the checkout and optionally a Chrome executable path. It starts `python apps/kinelab-motion/serve.py 4173` on localhost, opens an isolated headless Chrome profile, and closes both listeners on exit.

| Command / check | Result |
| --- | --- |
| `node --test apps/kinelab-motion/tests/live-view.test.mjs` | RED: exit 1, five expected failures (bridged gap, no live time axis or bounded history, undersized mirrored badge, and single translucent skeleton stroke). GREEN: exit 0, all five pass. |
| `node --test apps/kinelab-motion/tests/dom-contract.test.mjs apps/kinelab-motion/tests/accuracy-framing-integration.test.mjs` | Exit 0, 12 passed. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit 0, 372 passed; no failures, skips, or cancellations. The existing `TimelinePlayer falls back to the telemetry clock when video playback is rejected` test logs an intentional `NotSupportedError` and passes. |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt24/browser-smoke.mjs <scratch-dir>` | RED: exit 1 for the missing graph text alternative; separate RED: exit 1 for lost camera-control focus. GREEN: exit 0 in Chrome 158.0.8127.108. |
| `node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt23/browser-smoke.mjs <scratch-dir>` | Exit 0 on the same changes, including keyboard and touch disclosure, synthetic camera denial, and camera-free navigation. |

## Browser evidence

- Desktop at 1440 CSS px: Tab reaches Start and the graph's joint picker; Enter starts/stops the camera, focus moves to the enabled counterpart, and an arrow key changes the joint and textual reading. Chrome's accessibility tree exposes the chart's name and explanation. The app announces usable tracking, reports no pose after a synthetic interruption, and reports paused tracking when the source stalls. No uncaught page errors or off-origin app resources.
- At 768, 375 and 320 CSS px the page has no horizontal overflow. At 375 and 320 the camera stop control is 44 CSS px tall and the chart uses a 2× backing canvas. The graph is 144 CSS px tall across these layouts. With reduced motion emulated, the recording pulse is disabled; camera following has zero transition duration regardless of preference.
- After a deliberate synthetic pose dropout, canvas pixels show two disjoint trace runs. The computed status and graph text contrasts were 9.77–15.47:1 for the sampled text pairs; focus outline against the panel was 13.82:1 and the trace against the plot was 15:1.
- A known shoulder marker was present in the video and overlay at every alignment check. Their projected positions coincided within 0.5 CSS px on desktop and phone, with mirroring both on and off and after switching the source from 1280×720 to 640×480. This checks presentation geometry, not the accuracy of real landmark detection.
- The smoke script writes `results.json`, `live-desktop.png`, `live-phone.png`, and `live-phone-graph.png` to a fresh scratch directory. Video is generated in Chrome using `canvas.captureStream()`; pose observations are deterministic at the model boundary. No participant data, real camera, or model download is needed.

Limits: one installed Chrome version with emulated phone dimensions; no physical phone or camera, live MediaPipe inference, screen-reader session, cross-browser coverage, performance benchmark, or clinical validation. No push, merge, or deployment.

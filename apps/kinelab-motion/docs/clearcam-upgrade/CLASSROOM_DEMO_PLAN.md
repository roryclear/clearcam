# ClearCam PT classroom demonstration

**Audience:** DPT classmates and faculty. **Slot:** five minutes plus questions. **Lane:** T, camera-free teaching only; PT 29 owns final release sign-off. Based on [PT 27’s matched regressions](PERFORMANCE_BENCHMARKS.md#pt-27--post-ux-candidate-vs-fresh-control) and the [classroom release gates](IMPLEMENTATION_ROADMAP.md#classroom-release-lanes-and-gono-go-gates). **No participant, no camera or microphone, no new recording, no export.** Volunteer camera (V) and live numeric measurement (M) are no-go. Do not fall back to the legacy live/online loader or enable experimental filters, aligned comparison, or classroom/live flags.

**Learning check:** Given one clear view and one missing landmark, students should be able to name the two rays, choose which result to withhold, and explain why a gap is not zero. Ask for a rationale, not a clinical score.

## Setup checklist

- **Equipment and people:** One laptop and charger, keyboard/trackpad, classroom display and the room’s input cable/adapter if projecting. Presenter drives the lesson and narrates the readout; if available, a second person checks back-row legibility, advances the fallback if the display fails, and checks that the session is gone. The rehearsal used the laptop browser only: no projector, room setup, spoken delivery, audience or support person was exercised. If projecting, mirror only the demo window, turn off desktop notifications and screen recording, and check the text and chart from the back row. Keep the offline folder on the teaching laptop; no AV or Internet dependency for the laptop-only version.
- **Browser:** Start from a fresh, unsigned-in Chrome profile and use exactly `http://localhost:4173/` throughout; `127.0.0.1` is a different storage/permission origin. Block camera and microphone for that origin. No video saved and no downloads. On the in-room machine, disconnect external networking before launching the local path, or use the rehearsed browser-only egress-denial configuration below. Keep loopback available. Do not use Chrome’s global DevTools Offline setting for the interactive loopback part; that setting was applied for the standalone file backup only. Confirm the app loads, **Start camera** remains idle, the fixture is the only session and the [offline backup](evidence/pt28/offline/index.html) loads with all four stills. If blocked, use the static path, not a participant.
- **Camera checklist, for explaining the diagram, not for turning a camera on:** Keep the lens capped or pointed away; do not grant a prompt. The illustrated shoulder setup is standing and front-facing, one arm moving out to the side in the frontal plane; keep both shoulders, both hips and both elbows in frame through rest, peak and return. Point a fixed, level lens square to the plane at about joint height, with enough distance and clearance for the entire excursion; minimize backlight, wide-angle perspective and background clutter. Check the **anatomical** side instead of using screen left/right. Oblique or side shoulder-abduction views do not qualify; seated is unverified and supine is deferred. Side-on shoulder flexion is an anatomy illustration, not an approved numeric workflow. Other teaching views: chair rise uses a level side view with a stable armless chair, the whole chair, head, feet and the near-side chain visible; single-leg stance illustrates a level front view with the floor, both feet, hands and support visible. These are teaching setups, not tested camera placements or instructions to attempt balance in class.

### Load the synthetic replay before projecting

From the repository root on `clearcam-pt-upgrade`, start the loopback-only server in a separate terminal. Leave the port bound to its default, not the LAN.

```bash
python apps/kinelab-motion/serve.py 4173
```

In the dedicated, empty demo profile at `http://localhost:4173/`, open Chrome DevTools → Console and type this setup code **before sharing the screen**. It uses the existing PT 26 fixture and the studio’s normal storage module, not a user-facing file import. It refuses to write to a profile with existing sessions. If DevTools blocks input or any value does not match, close it and go to the offline backup rather than changing browser safety settings. Expect `true`; close DevTools. Open **Recordings**, verify one **Squat · Telemetry only** example, then close the drawer before starting the demo.

```js
const { summarySessions } = await import('/tests/fixtures/session-summaries.mjs');
const { defaultSessionStorage: store } = await import('/src/sessions/session-storage.mjs');
const { videoBlob, privateNote, ...fixture } = summarySessions().partial;
store.getIndex().length === 0 && store.saveSession(fixture);
```

The first example is the [original shoulder landmark diagram and trace](../../teaching/shoulder-rom-page.mjs); the second is a **separate**, [authored squat telemetry fixture](../../tests/fixtures/session-summaries.mjs) with one deliberately missing left-knee sample. The scripted browser rehearsal performed the same storage preparation. Neither example contains people, camera frames or patient information. The squat fixture is designed to demonstrate the timeline and summary, not a realistic skeleton or a form assessment.

## Five-minute run of show

| Clock | Show and say | Expected screen / handoff |
| --- | --- | --- |
| **0:00–0:45** | Read the consent and limitations line below while still on the studio landing page. Ask “Which view and landmarks would make this movement observable?” At **Camera setup check**, choose **Explore the camera-free shoulder ROM lesson** and point out the front view and anatomical left arm. | Shoulder lab, not the studio tracker. No permission prompt. |
| **0:45–1:45** | **Complete · anatomical left**: scrub **Freeze-frame position** to frame **1** (rest), **5** (peak), and **10** (return), then back to **5**. Point to shoulder→elbow and shoulder→same-side hip. Toggle **Mirror diagram only** once and back; side stays anatomical left. | **10° rest, 105° peak, 95° rest-to-peak excursion** for this complete synthetic trace. Scrubbing shows an already analyzed trace; it is not real-time counting. If the built-in L/R table attracts attention, explain that the two traces were authored differently and the difference does not grade asymmetry. |
| **1:45–2:35** | Switch **Example** to **Elbow leaves the frame**. Pause at frame 5, then step to 6 when the elbow is visible again. Ask: “Could you defensibly fill in the missing peak?” Briefly choose **Unsupported side view**. | The crop shows **ROM withheld** and **Comparison withheld**, not 0°. The next sample does not repair this trace. The side-view variant does not qualify. In a new attempt, reframe and start from observable rest rather than borrowing the opposite arm or carrying forward an old value. |
| **2:35–3:45** | **Back to KineLab Motion → Recordings → Select session to inspect**; choose the only squat session. Use **Play**, **Pause**, and the scrubber to **2.6 s** (frame 26, zero-based). Point to the break in **Left Knee**. Read **Session observation summary** and expand **What is uncertain?** | **Telemetry replay · No camera video available**. The time cursor advances; the missing angle is not filled. **41 of 42 recorded knee frames usable**; **1 of 2 recorded counter steps** had a complete observation. **1.400 s** and **75.0°** apply only to that qualified cycle. Chart angles are interior angles; the summary is an excursion, not the peak or a norm. Coverage is a count of recorded entries, not % time or accuracy. The stored view is a coarse estimate/tag, not a verified camera angle. |
| **3:45–4:10** | Select **Delete session** below the replay chart. Reload the same origin and re-open **Recordings**. | No saved fixture, no summary, no exportable session. State that exported copies are outside this control; none were made for the demo. |
| **4:10–5:00** | Switch to the prepared [offline backup](evidence/pt28/offline/index.html), labeled **Recorded screens · Synthetic data only**. If the interactive demo breaks earlier, switch then; do not troubleshoot on the projector. Use the headings and stills to ask “Which result would you withhold, and what observation or reference would you need?” | The static file shows the same success, withholding, graph gap, summary, and cleanup explanation. It does not actually play, save or delete a session. Use the narration and text if the projector is unreadable. This is a discussion prompt, not a score or an automated assessment. |

## Consent, claims and cleanup

**Say before showing degrees:** “This is an educational prototype, not clinically validated. Today’s diagrams and replay are synthetic and nobody is being filmed. A camera-based system estimates landmarks and angles from pixels. A single RGB view cannot verify plane or metric depth; what looks clear on screen can still be affected by perspective, occlusion, tilt, motion blur or an incorrect side. The result is arm-to-trunk elevation, not isolated glenohumeral range, a strength/MMT grade, muscle activation, force/loading, true center of pressure, or a diagnosis.” Do not infer balance or fall risk, a cause of compensation, exercise safety, normal/abnormal movement, or a treatment decision. Real accuracy, repeatability and optical latency require independent references; the [validation protocol](ACCURACY_VALIDATION_PLAN.md) is not proof they passed.

- **Today:** Tell the room no one is being recorded or asked to move. No participant consent is collected for synthetic fixtures. Do not substitute identifiable patient footage, public clips of uncertain rights, or an unplanned person in the frame. If a camera/mic prompt appears, deny it and switch to the backup.
- **Only if a separate V/M decision later qualifies the exact kit:** Obtain instructor/site approval and explicit, voluntary informed consent before opening a camera. Explain the audience, use, what would be processed, whether anything would be retained or exported, who could access it, retention/deletion, and how to stop or withdraw; offer a no-camera alternative without penalty. Verify one consenting subject and no bystanders. Keep recording and optional video off by default; obtain separate approval and explicit consent before either, including telemetry. Stop on request; never force a movement. No identifiable patient footage for this classroom example. Never commit participant media, identifiers or consent forms. PT 28 did not exercise this lane.
- **Confirm deletion, not just disappearance:** In the dedicated demo profile, delete the session, reload and verify it stays gone. If cleanup fails, use **Settings → Privacy → Delete all sessions and videos** only in the dedicated profile after checking what it contains; if still incomplete, clear site data for that exact origin from browser settings, close the profile and verify. The app stores telemetry and optional video separately locally, without app-level encryption or timed expiry. Closing a normal tab does not clean up. Separately delete any authorized downloads/copies under the applicable policy; browser deletion cannot affect them. If fallback was needed before deletion, complete cleanup once the origin/profile is accessible or clear that disposable profile; the static handout cannot do it. No linked video existed in this rehearsal; linked-video or bulk deletion was not exercised in PT 28.

## Fallback and failure cues

Open `apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt28/offline/index.html` from File Explorer via `file://` in Chrome. Keep `index.html` and the four sibling WebP stills together when copying the folder. It needs no Python, app origin, browser storage, SDK, account, or network. Do **not** open `teaching/shoulder-rom.html` directly from disk as a fallback: the interactive lesson loads JavaScript modules over the local server. Check all four backup sections before the class. If even the stills cannot be displayed, read their captions and the expected-screen column; this verbal last resort was not rehearsed.

| What you see | Action |
| --- | --- |
| Permission prompt, network/model spinner, or a camera preview | Deny/revoke permission or close the tab; demonstrate from the static file. Do not wait for a CDN or switch on camera/mobile. The stills were tested offline; offline operation of the tracker was not. |
| Blank page, refused port, unsupported browser, missing sample, unexpected summary, or projection unreadable | Check the dedicated origin and one-fixture setup off projector. If not immediately clear, use the static backup. A paused replay is not a reason to show an unrelated recording. |
| Wrong side/view, crop, out-of-plane arm, unobserved return or unstable trunk | Withhold or qualify the result; confirm both side and view and do not score the movement. The crop and unsupported side view were exercised here. The out-of-plane variant uses authored depth, not demonstrated real-world detection; see [PT 20](evidence/pt20/README.md) for those variants. Real exposure, occlusion, crowded framing and unsupported physical setups were not exercised. |
| Delete fails or fixture returns after reload | Do not say it was removed; finish cleanup using the dedicated profile/site-data path. Screen content can switch to the offline copy immediately. |

## Rehearsal and evidence

The run used the verified predecessor app revision `2d45dc1e79f48d32a9dfe827bdf2d907ef46b0f1` on `clearcam-pt-upgrade`, with the PT 28 documentation and fixture harness only. Kit: Alienware m18 R2 laptop, i9-14900HX, 16 GiB class RAM, Intel UHD / RTX 4070 Laptop GPU present; Windows 11 Home build 26300, headed Chrome 158.0.8127.108 at 1440 × 900 CSS pixels, DPR 1, Node 24.23.0 and Python 3.15.2. No hardware/optical camera, microphone, model/delegate, mobile device, second browser engine, room projection, participant or independent clinical reference was exercised. The automated rehearsal performed browser interactions at presentation cues; it is not claimed as a timed human talk, comprehension study or hardware benchmark.

[Rehearsal harness](evidence/pt28/rehearse.mjs) · [Timed observation record](evidence/pt28/rehearsal.json) · [Offline stills and handout](evidence/pt28/offline/index.html)

The paced browser run on 2026-12-06 finished in **300.006 s** (exit **0**). Actual cue windows below are elapsed milliseconds from the rehearsal clock; the gaps are scheduled presentation time, not app response time.

| Cue | Actual action window (ms) |
| --- | ---: |
| Open lesson | 11–154 |
| Observe rest, peak and return | 45,012–45,294 |
| Withhold cropped peak | 105,014–105,268 |
| Replay and open summary | 155,011–155,870 |
| Delete and reload | 225,013–225,250 |
| Stop server and open offline file | 250,012–250,315 |
| End | 300,006 |

From Windows Git Bash at the repository root, with ports 4173 and 4732 idle and the actual scratch directory present:

```bash
scratch="${LOCALAPPDATA//\\//}/hermes/cache/scratch"
test -d "$scratch" || exit 1
node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt28/rehearse.mjs "$scratch" --paced
node --test apps/kinelab-motion/tests/*.test.mjs
test -s apps/kinelab-motion/docs/clearcam-upgrade/CLASSROOM_DEMO_PLAN.md
```

Omit `--paced` for a fast rerun of identical assertions. The harness starts/stops Python in a separate process, launches installed Chrome with a disposable unsigned-in profile, denies camera/mic, and loads the studio and fixture over loopback. For page egress, it uses a non-listening loopback proxy for non-loopback requests, host resolver denial and CDP HTTPS/WebSocket blocking; a probe to the SDK’s permitted URL prefix failed. This is scoped browser evidence, **not** qualification of the strict-local camera asset pack or an OS-wide network audit. The watched page states made no camera calls, reported no off-origin resources or uncaught errors, and showed no camera video. The fallback was opened with browser networking offline and the server stopped; all four local images decoded and all four navigation sections opened. The profile was removed afterward. The host’s network adapters were not changed.

| Check | Outcome |
| --- | --- |
| `python apps/kinelab-motion/serve.py 4173` | Served the app and lesson from loopback (HTTP 200). Deliberately terminated for fallback (SIGTERM, no numeric exit status). After stop, native curl exit 7/HTTP 000; this is intentional failure evidence. |
| `curl -fsS -o /dev/null http://localhost:4173/` | This Windows native curl returned **23** for writing to `/dev/null`. The equivalent `curl -fsS http://localhost:4173/ > /dev/null` exited **0**; `curl -fsS -o NUL -w 'HTTP %{http_code}\n' http://localhost:4173/` exited **0**, HTTP **200**. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit **0**; **399 passed**, 0 failed, cancelled or skipped. |
| `test -s apps/kinelab-motion/docs/clearcam-upgrade/CLASSROOM_DEMO_PLAN.md` | Exit **0**. |
| Targeted fallback check | Without its bundled stills the browser check exited **1** with four images at zero natural size; with the actual synthetic stills included, the same fast browser rehearsal exited **0**. This was a packaging check, not a production behavior change. |

No application behavior, experimental defaults, dependencies, or licenses changed. The four WebP files are screenshots of the project’s own synthetic displays, with no participant media. PT 29 should use the fresh-profile harness (`--paced` optional) and verify the selected T-only claims before release.

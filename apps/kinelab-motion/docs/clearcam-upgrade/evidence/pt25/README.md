# PT 25 · Local time/phase alignment

The original comparison zipped finite samples by index; it could compare different moments after a gap or a speed change. `compareSessions` now gives both paused replay panes one shared axis. Its `at(position)` returns each recording’s elapsed time, verified video presentation time (or `null`), and interior angle (or `null`). The aligned charts and `TimelinePlayer.seekTime()` use that same contract. Normal session replay, storage, export and deletion do not require alignment metadata or a migration.

## Matching contract

- Optional `session.alignment` v1 metadata: `measurement: { side, view, source, convention, config, joint }`, plus `time`, `phase`, and optional `videoAnchors`. `exerciseId` and all measurement fields must match; only the explicitly qualified joint and `interior` convention are accepted. `config` should identify the actual recording configuration and `source` the actual measurement source, not an `auto` preference. Metadata must be authored from a trusted fixture or verified source; these structural checks do not authenticate it. Existing live capture does not record the measurement provenance, clock checks, or phase annotations needed to opt a session into this preview automatically.
- **Verified time:** `time: { clockId, anchors: [[sessionMs, sharedMs], …] }`. Both streams must name the same clock. First/last markers determine offset or affine drift (use a single averaged offset when offset change is within 10 ms). At least one interior check marker is required; all markers must agree within 20 ms. Seek positions are milliseconds into the intersection, which must cover at least 90% of the shorter anchored window. Nothing is aligned from motion peaks, frame indices, or silently guessed after a refusal.
- **Annotated phase:** `phase: { source: 'independent-annotation', cycle, anchors: { start, turn, end } }`, all in session ms. The same named cycle needs independently annotated, observable start/turn/end in both sessions. Map those to 0/50/100% and stretch the two halves separately. This can conceal tempo differences; no angle-delta or timing score is reported in phase mode.
- **Gaps:** nearby valid adjacent samples can be linearly interpolated only at separation ≤50 ms. Explicit missing/invalid samples and longer intervals break the trace; no extrapolation. Both curves must be available for at least 90% of the common time or normalized cycle. Time-mode mean absolute difference is weighted by supported duration; maximum absolute difference is over those same intervals. These offline comparisons are descriptive; the coverage denominator is aligned-axis length, not the PT 08 expected-frame ledger or clinical validation.
- **Video:** `videoAnchors: [[sessionMs, videoPtsMs], …]` undergo the independent clock check separately for each clip. Where the mapping or playable clip is unavailable the chart remains usable and the pane explains the missing preview. The shared scrubber seeks paused previews; ordinary replay retains Play and Delete.
- **Rollout:** off by default. `http://127.0.0.1:4173/?PT_ALIGNED_COMPARE=1` enables the preview only on loopback. No upload, installed app dependency, model change, or release. No participant media or claims of clinical validation.

## Reproduction

Run from the repository root. These FFmpeg commands generate original colored time-coded sources; only scripts and synthetic telemetry are in Git. On Windows use a native-path scratch directory, not an MSYS `/tmp` argument. Use the shell for FFmpeg: direct Node `spawnSync` of the available Windows executable returned `EPERM`. FFmpeg is only a verification tool.

```bash
scratch="$LOCALAPPDATA/hermes/cache/scratch"
fixtures="$scratch/pt25-fixtures-$RANDOM"
mkdir "$fixtures"
ffmpeg -nostdin -hide_banner -loglevel error \
  -f lavfi -i 'color=c=red:s=160x96:r=40:d=0.5' \
  -f lavfi -i 'color=c=green:s=160x96:r=40:d=1.2' \
  -filter_complex '[0:v][1:v]concat=n=2:v=1:a=0[out]' \
  -map '[out]' -an -c:v libvpx -threads 1 -pix_fmt yuv420p "$fixtures/a.webm"
ffmpeg -nostdin -hide_banner -loglevel error \
  -f lavfi -i 'color=c=blue:s=160x96:r=25:d=0.8' \
  -f lavfi -i 'color=c=yellow:s=160x96:r=25:d=1.2' \
  -filter_complex '[0:v][1:v]concat=n=2:v=1:a=0[out]' \
  -map '[out]' -an -c:v libvpx -threads 1 -pix_fmt yuv420p "$fixtures/b.webm"
node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt25/browser-smoke.mjs \
  "$scratch" "$fixtures/a.webm" "$fixtures/b.webm"
```

The harness starts `python apps/kinelab-motion/serve.py 4173`, checks HTTP, seeds only the disposable Chrome profile's real localStorage/IndexedDB, exercises the browser with local keyboard/seek inputs, and closes both listeners. It writes `results.json` and `phase-desktop.png` outside Git. SHA-256 for the actual VP8 fixture A (40 fps, 68 frames, 1.700 s): `2e373408fb70f2bc2648fe02ecb3128e4c029b22eba6639c2dbe70dcd60d7a29`; B (25 fps, 50 frames, 2.000 s): `081931d1c4d0d6c24902988a348a9810cf4eea305e9d30612965482c6f224da6`. Encodings regenerated by another FFmpeg build need not hash identically.

## Observed results

| Check | Outcome |
| --- | --- |
| `node --test --test-reporter=dot apps/kinelab-motion/tests/session-alignment.test.mjs apps/kinelab-motion/tests/timeline-player-sync.test.mjs apps/kinelab-motion/tests/gap-closure.test.mjs` | Red exit 1: no alignment result/clock, timestamp seek, or provenance refusal; after implementation the same three files passed 22/22 (exit 0, spec reporter). |
| `node --test apps/kinelab-motion/tests/timeline-player-sync.test.mjs apps/kinelab-motion/tests/paired-clip.test.mjs apps/kinelab-motion/tests/sessions.test.mjs` | Exit 0: 39 passed, no failures or skips. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit 0: 386 passed, no failures or skips. The intentionally injected `NotSupportedError` verifies that video-play failure falls back to the telemetry clock. |
| Loopback browser smoke | Red exit 1 on missing flag-off UI; second red exit 1 on mismatched chart rows for a mixed clip/telemetry pair; final exit 0 on Chrome 158.0.8127.108. No browser errors or non-loopback resource origin. |

At **240 ms of shared time**, the two videos seeked to **0.340 s / 0.540 s**, with chart cursors at **174 / 174 px**. The missing measurement in B had no trace pixel at the cursor (A had one); both videos still decoded their expected colors. Paired coverage was **90%**. At **75% of annotated movement phase**, video positions were **0.700 s / 1.120 s**, chart cursors **378 / 378 px**, and the displayed interior angles **120.0° / 126.0°**. The phase view reported **93.3%** paired coverage and warned about tempo. With **60%** paired coverage the view refused the match and released the previews. The keyboard's Home and End keys sought both clips. Charts stacked at 375 px and aligned on the same desktop row even with one telemetry-only pane. The legacy clip and telemetry-only session played and deleted via the normal UI; deleting a currently compared clip also cleared the preview and removed it from the selector.

Limits: browser-driven synthetic fixture exercise, not a human-session or physical camera test; no cross-browser run, screen-reader session, clinical reference, or hosted rollout. Screen-reader evidence is limited to the browser accessibility tree and keyboard controls. New recordings lacking the metadata still permit individual replay but not aligned comparison.

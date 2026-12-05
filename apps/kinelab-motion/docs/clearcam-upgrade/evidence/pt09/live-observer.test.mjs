import assert from 'node:assert/strict';
import test from 'node:test';
import { summarizeLive } from './live-observer.mjs';

const window = {
  elapsedMs: 2500,
  inference: [41, 11, 21, 31],
  render: [1, 2, 3, 4, 5],
  drops: [0, 4, 0, 2],
  landmarks: [[20, 'presentation'], [9, 'callback'], [10, 'presentation']],
  overlay: [[38, 'presentation'], [25, 'presentation']],
};

test('uses elapsed wall time and nearest rank, and does not combine frame clocks', () => {
  const summary = summarizeLive(window);
  assert.deepEqual(summary, {
    inferenceMs: { n: 4, p50: 21, p95: 41 }, inferenceFps: 1.6, renderFps: 2,
    frameCallbackGaps: 6,
    landmarksMs: { presentation: { n: 2, p50: 10, p95: 20 }, callback: { n: 1, p50: 9, p95: 9 } },
    overlayMs: { presentation: { n: 2, p50: 25, p95: 38 } },
  });
});

test('reports absent landmark and overlay timings as unsampled, not zero latency', () => {
  const summary = summarizeLive({ ...window, inference: [], landmarks: [], overlay: [] });
  assert.deepEqual(summary.inferenceMs, { n: 0, p50: null, p95: null });
  assert.deepEqual(summary.landmarksMs, {});
  assert.deepEqual(summary.overlayMs, {});
});

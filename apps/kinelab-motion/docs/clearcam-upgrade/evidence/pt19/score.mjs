// Evaluates only the frozen engineering screen, never a clinical or release gate.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

const A = 'direct', B = 'balanced';
const orders = [[A, B], [B, A], [A, B], [B, A]];
const sizes = { [A]: '640x480', [B]: '480x360' };
const mean = (xs) => xs.length ? xs.reduce((sum, x) => sum + x, 0) / xs.length : null;
const median = (xs) => mean(xs.toSorted((a, b) => a - b).slice((xs.length - 1) >> 1, (xs.length >> 1) + 1));
const quantile = (xs, p) => xs.length ? xs.toSorted((a, b) => a - b)[Math.ceil(xs.length * p) - 1] : null;
function timing(xs) {
  assert.ok(xs.length && xs.every((x) => Number.isFinite(x) && x >= 0), 'Missing or invalid timing samples');
  return { n: xs.length, p50: quantile(xs, 0.5), p95: quantile(xs, 0.95) };
}
function ratio(b, a) {
  assert.ok(Number.isFinite(a) && a > 0 && Number.isFinite(b) && b >= 0, 'Invalid ratio denominator or numerator');
  return b / a;
}
function angles(a, b, col) {
  const paired = [];
  let aOnly = 0, bOnly = 0, neither = 0;
  for (const [i, row] of a.entries()) {
    const x = row[col], y = b[i][col];
    if (x !== null && y !== null) paired.push(Math.abs(y - x));
    else if (x !== null) aOnly++;
    else if (y !== null) bOnly++;
    else neither++;
  }
  return { matched: paired.length, aOnly, bOnly, neither, mae: mean(paired), p95: quantile(paired, 0.95) };
}
function stageSize(staged, arm) {
  assert.deepEqual(Object.keys(staged), [sizes[arm]], 'Nonmatching staging size or mixed sizes');
  return staged[sizes[arm]];
}
function clipPair(pair, order, n) {
  assert.deepEqual(pair.map((r) => r.preset), order, 'CPU pairs must alternate A/B order');
  const arms = {};
  for (const { preset, model, delegate, frames, staged } of pair) {
    assert.deepEqual([model, delegate, frames.length, stageSize(staged, preset)], ['full', 'CPU', n, n], 'Invalid clip runtime or denominator');
    frames.forEach(([id, time, , , pose, left, right], i) => {
      assert.ok(id === i && time === i / 30, 'Invalid clip frame schedule');
      assert.ok(typeof pose === 'boolean' && [left, right].every((x) => x === null ||
        (Number.isFinite(x) && x >= 0 && x <= 180)), 'Invalid clip quality data');
    });
    const keep = frames.slice(3);
    arms[preset] = { inference: timing(keep.map((f) => f[2])), analysis: timing(keep.map((f) => f[3])),
      pose: frames.filter((f) => f[4]).length, finite: [5, 6].map((k) => frames.filter((f) => f[k] !== null).length) };
  }
  const a = pair.find((r) => r.preset === A).frames, b = pair.find((r) => r.preset === B).frames;
  return { order, arms, inferenceRatio: ratio(arms[B].inference.p95, arms[A].inference.p95),
    angles: { left: angles(a, b, 5), right: angles(a, b, 6) } };
}
function liveArm(row) {
  const { preset, model, delegate } = row.runtime;
  assert.deepEqual([model, delegate, row.elapsedMs, row.hidden], ['full', 'GPU', 10000, false], 'Invalid live runtime/window');
  const { width, height, frameRate, videoWidth, videoHeight } = row.source;
  assert.deepEqual([width, height, frameRate, videoWidth, videoHeight], [640, 480, 30, 640, 480], 'Invalid live source');
  const n = row.inference.length;
  assert.ok(Math.abs(stageSize(row.staged, preset) - n) <= 1 && row.render.length > 0, 'Invalid live sample counts');
  const clocks = new Set([...row.landmarks, ...row.overlay].map(([, clock]) => clock));
  const [clock] = clocks;
  assert.ok(clocks.size === 1 && ['capture', 'presentation', 'callback'].includes(clock), 'Missing or mixed live clock');
  assert.ok(Number.isInteger(row.detected) && row.detected >= 0 && row.detected <= n &&
    row.drops.every((x) => Number.isInteger(x) && x > 0) && Number.isInteger(row.playback.droppedFrames) &&
    row.playback.droppedFrames >= 0 && row.playback.totalFrames > 0, 'Invalid live pose/drop counters');
  return { clock, inference: timing(row.inference), landmarks: timing(row.landmarks.map(([ms]) => ms)),
    overlay: timing(row.overlay.map(([ms]) => ms)), fps: n / 10, renderFps: row.render.length / 10,
    pose: row.detected, yield: row.detected / n, callbackGaps: row.drops.reduce((acc, n) => acc + n, 0),
    playback: row.playback, teardown: row.teardown === true };
}
function livePair(rows, order) {
  assert.deepEqual(rows.map((r) => r.runtime.preset), order, 'GPU pairs must alternate A/B order');
  assert.deepEqual(rows[0].viewport, rows[1].viewport, 'Viewport mismatch');
  const arms = Object.fromEntries(rows.map((r) => [r.runtime.preset, liveArm(r)]));
  const a = arms[A], b = arms[B];
  assert.equal(a.clock, b.clock, 'A/B live clock mismatch');
  return { order, arms, inferenceRatio: ratio(b.inference.p95, a.inference.p95), overlayRatio: ratio(b.overlay.p95, a.overlay.p95),
    fpsRatio: ratio(b.fps, a.fps) };
}

export function score({ clip, negative, live }) {
  assert.equal(clip.length, 4, 'Four complete CPU pairs required');
  assert.equal(live.length, 8, 'Four complete GPU pairs required');
  const clips = orders.map((order, i) => clipPair(clip[i], order, 180));
  const blank = clipPair(negative, orders[0], 60);
  const livePairs = orders.map((order, i) => livePair(live.slice(2 * i, 2 * i + 2), order));
  assert.equal(new Set(livePairs.map((p) => p.arms[A].clock)).size, 1, 'Live clock changed across pairs');
  const stats = {
    cpuP95Ratio: median(clips.map((p) => p.inferenceRatio)),
    gpuP95Ratio: median(livePairs.map((p) => p.inferenceRatio)),
    gpuOverlayP95Ratio: median(livePairs.map((p) => p.overlayRatio)),
    gpuFpsRatio: median(livePairs.map((p) => p.fpsRatio)),
  };
  const failures = [];
  if (stats.cpuP95Ratio > 0.90) failures.push('primary-cpu-p95');
  if ([A, B].some((p) => blank.arms[p].pose || blank.arms[p].finite.some(Boolean))) failures.push('negative-control');
  for (const [i, p] of clips.entries()) {
    const a = p.arms[A], b = p.arms[B], label = `clip-${i + 1}`;
    if (p.inferenceRatio > 1.50 || Math.max(a.analysis.p95, b.analysis.p95) > 0.5) failures.push(`${label}-runtime`);
    if (b.pose < a.pose) failures.push(`${label}-pose-yield`);
    for (const [side, { matched, aOnly, bOnly, mae, p95 }] of Object.entries(p.angles)) {
      if (matched < 162 || (aOnly - bOnly) / 180 > 0.02 || mae > 1 || p95 > 5) failures.push(`${label}-${side}-quality`);
    }
  }
  if (stats.gpuP95Ratio > 1.10 || stats.gpuOverlayP95Ratio > 1.10 || stats.gpuFpsRatio < 0.95) failures.push('gpu-runtime');
  for (const [i, p] of livePairs.entries()) {
    const a = p.arms[A], b = p.arms[B], label = `live-${i + 1}`;
    if (p.inferenceRatio > 1.50 || p.overlayRatio > 1.50) failures.push(`${label}-tail-regression`);
    if (b.callbackGaps > a.callbackGaps || b.playback.droppedFrames > a.playback.droppedFrames || b.yield < a.yield) failures.push(`${label}-yield`);
    if (!a.teardown || !b.teardown) failures.push(`${label}-teardown`);
  }
  return { status: failures.length ? 'retain' : 'engineering-screen-pass-only', failures, stats,
    clip: clips, negative: blank, live: livePairs };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [cpuFile, gpuFile] = process.argv.slice(2);
  assert.ok(cpuFile && gpuFile, 'Usage: node score.mjs CPU_RAW_JSON GPU_RAW_JSON');
  const [cpu, gpu] = await Promise.all([cpuFile, gpuFile].map(async (path) => JSON.parse(await readFile(path))));
  assert.equal(cpu.version, gpu.version, 'Chrome version mismatch');
  console.log(JSON.stringify(score({ clip: cpu.cases, negative: cpu.negative, live: gpu.cases }), null, 2));
}

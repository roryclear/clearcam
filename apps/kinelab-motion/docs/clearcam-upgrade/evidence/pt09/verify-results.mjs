// Check baseline evidence and print the numbers used in the baseline tables.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { summarizeLive } from './live-observer.mjs';

const dir = process.argv[2];
if (!dir) throw new Error('Usage: node verify-results.mjs RESULT_DIR');
const read = async (name) => JSON.parse(await readFile(join(dir, name + '.json'), 'utf8'));
const [clip, clipHost, live, liveHost, legacy] = await Promise.all(
  ['clip-baseline', 'clip-host', 'live-baseline', 'live-host', 'legacy-live'].map(read),
);
const fmt = (x, digits = 1) => x == null ? 'n/a' : x.toFixed(digits);
const stats = (xs) => {
  assert(xs.every((x) => Number.isFinite(x) && x >= 0));
  const sorted = xs.toSorted((a, b) => a - b);
  const n = xs.length;
  return { n, p50: sorted[Math.ceil(n * .5) - 1] ?? null, p95: sorted[Math.ceil(n * .95) - 1] ?? null };
};
const pair = (d) => `${fmt(d.p50)} / ${fmt(d.p95)}`;
const range = (rows, field) => {
  const xs = rows.map((r) => r[field]).filter(Number.isFinite);
  return xs.length ? `${fmt(xs.reduce((a, b) => a + b) / xs.length)} / ${fmt(Math.max(...xs))} (n=${xs.length})` : 'n/a';
};
function resources(id, host, start, end) {
  const rows = host.samples.filter((r) => r.startUtcMs >= start && r.endUtcMs <= end);
  const gpu = rows.filter((r) => r.nvidiaReadUtcMs >= start && r.nvidiaReadUtcMs <= end);
  assert(rows.length > 0, `${id} missing host samples`);
  console.log(`| ${id} | ${range(rows, 'browserCpuPct')} | ${range(rows, 'browserRssMiB')} | ${range(gpu, 'nvidiaGpuPct')} | ${range(gpu, 'nvidiaUsedMiB')} |`);
}

assert.equal(clip.engine, 'chromium');
assert.equal(clip.mode, 'clip');
assert.equal(clip.cases.length, 4);
const all = { adaptive: [], direct: [] };
for (const [i, entry] of clip.cases.entries()) {
  assert.equal(entry.case, `avatar-${i + 1}`);
  assert.equal(entry.sha256, '1d8b0db0c415b096fab1829b270205a7270989376e9b0ab2f50d5963e5938b7c');
  assert(!entry.error, entry.error);
  const d = entry.data;
  assert.deepEqual(d.runtime, { model: 'full', delegate: 'CPU', matched: true });
  assert.deepEqual(d.source, { width: 640, height: 480, durationSec: 6 });
  assert.equal(d.schedule.sampleFps, 30);
  assert.equal(d.schedule.frames.length, 180);
  const order = i % 2 ? ['direct', 'adaptive'] : ['adaptive', 'direct'];
  assert.deepEqual(d.passes.map((p) => p.preset), order);
  for (const p of d.passes) {
    assert.equal(p.observedFrames, 180);
    assert.equal(p.detectedFrames, 180);
    assert.equal(p.timing.samples.length, 180);
    const samples = p.timing.samples.slice(3);
    const [inference, analysis] = [0, 1].map((col) => stats(samples.map((r) => r[col])));
    assert.deepEqual(inference, { n: p.timing.inferenceIncludingStagingMs.count,
      p50: p.timing.inferenceIncludingStagingMs.p50, p95: p.timing.inferenceIncludingStagingMs.p95 });
    assert.deepEqual(analysis, { n: p.timing.analysisMs.count, p50: p.timing.analysisMs.p50, p95: p.timing.analysisMs.p95 });
    all[p.preset].push(...samples);
    console.log(`| ${entry.case} | ${p.preset} | ${analysis.n} | ${pair(inference)} | ${pair(analysis)} |`);
  }
}
for (const [preset, samples] of Object.entries(all)) {
  console.log(`| Pooled | ${preset} | ${samples.length} | ${pair(stats(samples.map((r) => r[0])))} | ${pair(stats(samples.map((r) => r[1])))} |`);
}

assert.equal(legacy.mode, 'live');
assert.equal(legacy.cases.length, 1);
assert.match(legacy.cases[0].error, /Missing live timing API/);
assert(!legacy.cases[0].data);
assert.deepEqual(live.input, { kind: 'Chromium fake camera', sha256: 'aa09643b36b8a41128c752c0b2cfcefdae5d9e043746d01c389f769fef43b635' });
assert.equal(live.cases.length, 4);
assert.equal(live.browser.product, 'Chrome/158.0.8127.108');
console.log('Browser:', live.browser);
for (const [i, row] of live.cases.entries()) {
  const preset = ['adaptive', 'direct', 'direct', 'adaptive'][i];
  assert.equal(row.id, `${i + 1}-${preset}`);
  assert.deepEqual(row.runtime, { model: 'full', delegate: live.expectedDelegate, preset });
  assert.deepEqual(row.source, { width: 640, height: 480, frameRate: 30, videoWidth: 640, videoHeight: 480 });
  assert.equal(row.warmupMs, 4000);
  assert.equal(row.elapsedMs, 10000);
  assert.equal(row.endUtcMs - row.startUtcMs, row.elapsedMs);
  assert.equal(row.hidden, false);
  const s = summarizeLive(row);
  assert.deepEqual(s, row.summary);
  assert(row.detected > 0 && row.detected <= s.inferenceMs.n && s.renderFps > 0);
  assert(Object.values(s.landmarksMs).some((v) => v.n > 0));
  assert(Object.values(s.overlayMs).some((v) => v.n > 0));
  const split = (d) => Object.entries(d).map(([k, v]) => `${k}: ${pair(v)} (n=${v.n})`).join('; ');
  console.log(`| ${row.id} | ${row.detected}/${s.inferenceMs.n} | ${pair(s.inferenceMs)} | ${split(s.landmarksMs)} | ${split(s.overlayMs)} | ${fmt(s.inferenceFps)} / ${fmt(s.renderFps)} | ${s.frameCallbackGaps} | ${row.playback.droppedFrames}/${row.playback.totalFrames} |`);
  console.log('staged', row.id, JSON.stringify(row.staged), 'viewport', row.viewport);
}
console.log('Host resource mean / peak (count):');
assert.equal(clipHost.commandExit, 0);
assert.equal(liveHost.commandExit, 0);
resources('Clip, whole invocation', clipHost, clipHost.commandStartUtcMs, clipHost.commandEndUtcMs);
for (const row of live.cases) resources(row.id, liveHost, row.startUtcMs, row.endUtcMs);

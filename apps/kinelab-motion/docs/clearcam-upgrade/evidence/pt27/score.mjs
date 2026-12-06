// Recompute PT 27 summaries from raw numeric evidence, without requiring Chrome.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const read = (path) => JSON.parse(readFileSync(path, 'utf8'));
const finite = Number.isFinite;
const sum = (values) => values.reduce((a, b) => a + b, 0);
const presets = ['adaptive', 'direct'];
const pairs = [1, 2, 3, 4];
const arms = ['pin', 'post'];
const webm = '1d8b0db0c415b096fab1829b270205a7270989376e9b0ab2f50d5963e5938b7c';
const y4m = 'aa09643b36b8a41128c752c0b2cfcefdae5d9e043746d01c389f769fef43b635';
const ratio = (a, b) => finite(a) && finite(b) && b > 0 ? a / b : null;
const cmp = (checks) => checks.includes('fail') ? 'fail' : checks.every(s => s === 'pass') ? 'pass' : 'not measured';
const check = (ok) => ok ? 'pass' : 'fail';

export function stats(values) {
  assert.ok(values.every(v => finite(v) && v >= 0));
  const sorted = values.toSorted((a, b) => a - b);
  const n = sorted.length;
  return { n, p50: n ? sorted[Math.ceil(n * 0.50) - 1] : null, p95: n ? sorted[Math.ceil(n * 0.95) - 1] : null };
}

export function clocks(values) {
  return Object.fromEntries(Object.entries(Object.groupBy(values, ([, clock]) => clock))
    .map(([clock, rows]) => [clock, stats(rows.map(([ms]) => ms))]));
}

export function pairedGate(ratios, limit, minimum = false) {
  if (ratios.length !== 4 || !ratios.every(finite)) return { ratios, median: null, status: 'not measured' };
  const sorted = ratios.toSorted((a, b) => a - b);
  const median = (sorted[1] + sorted[2]) / 2;
  const status = check(minimum ? median >= limit : median <= limit && sorted.at(-1) <= 1.50);
  return { ratios, median, status };
}

function inside(samples, from, to) {
  return samples.filter(s => s.startUtcMs >= from && s.endUtcMs <= to);
}

function hostStats(samples) {
  function summarize(field, timeChecked = false) {
    const values = samples.filter(s => !timeChecked || s.gpuReadInWindow).map(s => s[field]).filter(finite);
    return { n: values.length, mean: values.length ? sum(values) / values.length : null, peak: values.length ? Math.max(...values) : null };
  }
  return { cpu: summarize('browserCpuPct'), rss: summarize('browserRssMiB'), gpu: summarize('nvidiaGpuPct', true), vram: summarize('nvidiaUsedMiB', true) };
}

function hostWindow(samples, from, to) {
  return inside(samples, from, to).map(s => ({ ...s, gpuReadInWindow: s.nvidiaReadUtcMs >= from && s.nvidiaReadUtcMs <= to }));
}

export function resources(samples, from, to) {
  return hostStats(hostWindow(samples, from, to));
}

export function verifyOverlayWork(work, validDraws) {
  return work?.drawWithoutOffer === 0 && work.drawn === validDraws &&
    Number(work.carryIn) + work.offered === work.superseded + work.cleared + work.drawn + Number(work.carryOut);
}

function memoryGate(pin, post, pairRows) {
  const mean = ratio(post.rss.mean, pin.rss.mean);
  const peak = ratio(post.rss.peak, pin.rss.peak);
  const pairRatios = pairRows.map(([a, b]) => [ratio(b.host.rss.mean, a.host.rss.mean), ratio(b.host.rss.peak, a.host.rss.peak)]);
  const status = ![mean, peak].every(finite) ? 'not measured' : check(mean <= 1.10 && peak <= 1.20);
  return { mean, peak, pairRatios, status };
}

export function score(raw) {
  const { cpu, gpu } = raw;
  assert.equal(cpu.length, 8);
  assert.equal(gpu.live.cases.length, 16);
  assert.equal(gpu.live.input.sha256, y4m);
  assert.ok(gpu.live.focusEmulation);
  assert.equal(gpu.live.browser.product, 'Chrome/158.0.8127.108');
  const output = { cpu: {}, gpu: {} };
  for (const preset of presets) {
    const readClip = (pair, arm) => {
      const matches = cpu.filter(r => r.pair === pair && r.arm === arm);
      assert.equal(matches.length, 1);
      const { clip, host } = matches[0];
      assert.equal(host.commandExit, 0);
      assert.equal(clip.mode, 'clip');
      assert.equal(clip.engine, 'chromium');
      assert.equal(clip.cases.length, 1);
      const [{ case: id, sha256, data }] = clip.cases;
      assert.equal(id, `avatar-${pair}`);
      assert.equal(sha256, webm);
      assert.match(data.browser, /HeadlessChrome\/158\./u);
      assert.deepEqual(data.runtime, { model: 'full', delegate: 'CPU', matched: true });
      assert.deepEqual(data.source, { width: 640, height: 480, durationSec: 6 });
      const expectedOrder = pair % 2 ? presets : presets.toReversed();
      assert.deepEqual(data.order.actual, expectedOrder);
      assert.equal(data.schedule.sampleFps, 30);
      assert.equal(data.schedule.durationSec, 6);
      assert.equal(data.schedule.frames.length, 180);
      for (const [i, frame] of data.schedule.frames.entries()) {
        assert.equal(frame.id, i);
        assert.ok(Math.abs(frame.mediaTimeSec - i / 30) < 1e-8);
      }
      assert.equal(data.passes.length, 2);
      const pass = data.passes.find(p => p.preset === preset);
      assert.equal(pass.observedFrames, pass.timing.samples.length);
      const samples = pass.timing.samples.slice(3);
      const sampleHost = hostWindow(host.samples, host.commandStartUtcMs, host.commandEndUtcMs);
      return { samples, sampleHost, inference: stats(samples.map(r => r[0])), analysis: stats(samples.map(r => r[1])),
        observed: pass.observedFrames, detected: pass.detectedFrames, validKnee: [pass.left.validAngles, pass.right.validAngles],
        reps: pass.reps, host: hostStats(sampleHost) };
    };
    const clipRows = pairs.map(i => arms.map(a => readClip(i, a)));
    const cpuArms = arms.map((_, i) => {
      const rows = clipRows.map(p => p[i]);
      const samples = rows.flatMap(r => r.samples);
      return { inference: stats(samples.map(r => r[0])), analysis: stats(samples.map(r => r[1])),
        observed: sum(rows.map(r => r.observed)), detected: sum(rows.map(r => r.detected)),
        host: hostStats(rows.flatMap(r => r.sampleHost)) };
    });
    const cpuRows = clipRows.map(pair => pair.map(({ samples, sampleHost, ...row }) => row));
    const cpuLatency = pairedGate(cpuRows.map(([a, b]) => ratio(b.inference.p95, a.inference.p95)), 1.10);
    const cpuAnalysis = check(cpuRows.every(([, b]) => finite(b.analysis.p95) && b.analysis.p95 <= 0.5));
    const schedule = check(cpuRows.every(pair => pair.every(r => r.observed === 180 && r.inference.n === 177)));
    output.cpu[preset] = { arms: cpuArms, rows: cpuRows, inference: cpuLatency, analysis: cpuAnalysis, schedule,
      status: cmp([cpuLatency.status, cpuAnalysis, schedule]) };

    const readLive = (pair, arm) => {
      const rows = gpu.live.cases.filter(r => r.pair === pair && r.preset === preset && r.arm === arm);
      assert.equal(rows.length, 1);
      const [row] = rows;
      assert.ok(!row.error, row.error);
      assert.deepEqual(row.runtime, { model: 'full', delegate: 'GPU', preset });
      assert.deepEqual(row.source, { width: 640, height: 480, frameRate: 30, videoWidth: 640, videoHeight: 480 });
      assert.ok(!row.hidden && row.elapsedMs === 10000 && row.warmupMs === 4000);
      assert.equal(row.endUtcMs - row.startUtcMs, row.elapsedMs);
      const samples = hostWindow(gpu.host.samples, row.startUtcMs, row.endUtcMs);
      const n = row.inference.length;
      assert.ok(n && row.detected <= n);
      const v = verifyOverlayWork(row.overlayWork, row.overlay.length);
      return { raw: row, samples, inference: stats(row.inference), landmarks: clocks(row.landmarks), overlay: clocks(row.overlay),
        inferenceFps: n / (row.elapsedMs / 1000), renderFps: row.render.length / (row.elapsedMs / 1000),
        gaps: sum(row.drops), playback: row.playback, detected: row.detected, yield: row.detected / n,
        overlayWork: row.overlayWork, overlayLedgerValid: v, teardown: row.teardown,
        staged: row.staged, viewport: row.viewport, host: hostStats(samples) };
    };
    const liveRows = pairs.map(i => arms.map(a => readLive(i, a)));
    const gpuArms = arms.map((_, i) => {
      const rows = liveRows.map(pair => pair[i]);
      return { inference: stats(rows.flatMap(r => r.raw.inference)), landmarks: clocks(rows.flatMap(r => r.raw.landmarks)),
        overlay: clocks(rows.flatMap(r => r.raw.overlay)), host: hostStats(rows.flatMap(r => r.samples)) };
    });
    const gpuRows = liveRows.map(pair => pair.map(({ raw: r, samples, ...row }) => row));
    const matched = gpuRows.every(([a, b]) => a.viewport.every((v, i) => v === b.viewport[i]) &&
      // Staging and inference-end taps straddle the window boundary on one frame.
      [a, b].every(r => Object.keys(r.staged).join() === '640x480' && Math.abs(r.staged['640x480'] - r.inference.n) <= 1));
    const captureOnly = gpuRows.every(pair => pair.every(r => Object.keys(r.overlay).join() === 'capture' && r.overlayLedgerValid));
    const inference = pairedGate(gpuRows.map(([a, b]) => matched ? ratio(b.inference.p95, a.inference.p95) : null), 1.10);
    const overlay = pairedGate(gpuRows.map(([a, b]) => matched && captureOnly ? ratio(b.overlay.capture.p95, a.overlay.capture.p95) : null), 1.10);
    const fps = pairedGate(gpuRows.map(([a, b]) => matched ? ratio(b.inferenceFps, a.inferenceFps) : null), 0.95, true);
    const frameDrops = gpuRows.map(([a, b]) => ({ gaps: b.gaps - a.gaps, playback: b.playback.droppedFrames - a.playback.droppedFrames,
      yield: b.yield - a.yield, detections: b.detected - a.detected }));
    const drops = matched ? check(frameDrops.every(d => d.gaps <= 0 && d.playback <= 0 && d.yield >= 0)) : 'not measured';
    const memory = memoryGate(...gpuArms.map(r => r.host), gpuRows);
    output.gpu[preset] = { arms: gpuArms, rows: gpuRows, matched, captureOnly, inference, overlay, fps, frameDrops, drops,
      memory, status: cmp([inference.status, overlay.status, fps.status, drops, memory.status]) };
  }
  return output;
}

export function collect(cpu, gpu) {
  const readAt = (dir, name) => read(resolve(dir, name));
  assert.equal(readAt(cpu, 'run.json').exit, 0);
  assert.equal(readAt(gpu, 'run.json').exit, 0);
  const gpuHost = readAt(gpu, 'live-host.json');
  assert.equal(gpuHost.commandExit, 0);
  return {
    cpu: pairs.flatMap(pair => arms.map(arm => ({ pair, arm, clip: readAt(cpu, `${pair}-${arm}.json`), host: readAt(cpu, `${pair}-${arm}-host.json`) }))),
    gpu: { live: readAt(gpu, 'live.json'), host: gpuHost },
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [a, b, mode] = process.argv.slice(2);
  assert.ok(a, 'Usage: node score.mjs RAW_JSON | CPU_DIR GPU_DIR [--raw]');
  const raw = b ? collect(a, b) : read(a);
  const summary = score(raw);
  if (mode === '--raw') {
    console.log('{"cpu":[' + raw.cpu.map(r => '\n' + JSON.stringify(r)).join(',') +
      '\n],"gpu":{"host":' + JSON.stringify(raw.gpu.host) + ',"live":' +
      JSON.stringify({ ...raw.gpu.live, cases: undefined }).slice(0, -1) + ',"cases":[' +
      raw.gpu.live.cases.map(r => '\n' + JSON.stringify(r)).join(',') + '\n]}}}');
  } else {
    console.log(JSON.stringify(summary, null, 2));
  }
}

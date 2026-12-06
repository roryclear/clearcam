// Evidence-only CDP observer for the existing PerformanceMonitor. No app edits.
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { isAbsolute } from 'node:path';
import { pathToFileURL } from 'node:url';

const debug = 'http://127.0.0.1:4732';
const origin = 'http://127.0.0.1:4731';
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const avatarY4m = 'aa09643b36b8a41128c752c0b2cfcefdae5d9e043746d01c389f769fef43b635';

function stats(values) {
  const sorted = values.toSorted((a, b) => a - b);
  const n = sorted.length;
  const rank = (p) => n ? sorted[Math.ceil(n * p) - 1] : null;
  return { n, p50: rank(0.5), p95: rank(0.95) };
}

export function summarizeLive(record) {
  const split = (values) => Object.fromEntries(
    Object.entries(Object.groupBy(values, ([, clock]) => clock))
      .map(([clock, rows]) => [clock, stats(rows.map(([ms]) => ms))]),
  );
  const seconds = record.elapsedMs / 1000;
  return {
    inferenceMs: stats(record.inference), inferenceFps: record.inference.length / seconds,
    renderFps: record.render.length / seconds, frameCallbackGaps: record.drops.reduce((a, b) => a + b, 0),
    landmarksMs: split(record.landmarks), overlayMs: split(record.overlay),
  };
}

async function browserJson(path, method = 'GET') {
  const response = await fetch(debug + path, { method });
  if (!response.ok) throw new Error(`CDP ${method} ${path}: ${response.status}`);
  return response.json();
}

export async function openSocket(url) {
  if (new URL(url).origin !== 'ws://127.0.0.1:4732') throw new Error('Loopback CDP only');
  const socket = new WebSocket(url);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', reject, { once: true });
  });
  let seq = 0;
  const pending = new Map();
  socket.addEventListener('message', ({ data }) => {
    const { id, result, error } = JSON.parse(data);
    const callbacks = pending.get(id);
    if (!callbacks) return;
    pending.delete(id);
    clearTimeout(callbacks.timer);
    if (error) callbacks.reject(new Error(error.message));
    else callbacks.resolve(result);
  });
  return {
    send(method, params = {}) {
      const id = ++seq;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`CDP ${method} timed out`));
        }, 60000);
        pending.set(id, { resolve, reject, timer });
        socket.send(JSON.stringify({ id, method, params }));
      });
    },
    close: () => socket.close(),
  };
}

export async function observe(warmupMs, observeMs, verifyStop = false, trackOverlay = false) {
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const id = (name) => document.getElementById(name);
  for (let attempt = 0; attempt < 100 && document.readyState !== 'complete'; attempt++) await wait(50);
  const { PerformanceMonitor } = await import('/src/tracking/performance-monitor.mjs');
  const { MediaPipeRunner } = await import('/src/tracking/mediapipe-runner.mjs');
  const video = id('camera-video');
  const start = id('start-button');
  const stop = id('stop-button');
  const modelChoice = id('model-choice');
  const fallback = id('cfg-track-autofallback');
  const record = { inference: [], render: [], drops: [], landmarks: [], overlay: [], detected: 0, staged: {} };
  let pending = false;
  if (trackOverlay) record.overlayWork = { offered: 0, superseded: 0, cleared: 0, drawn: 0, carryIn: false, carryOut: false, drawWithoutOffer: 0 };
  const runtime = [];
  const methods = [];
  let t0, deadline;
  const inWindow = (t) => t >= t0 && t < deadline;
  let inferred = 0;
  let activeRunner;
  let lostFocus = false;
  const checkFocus = () => {
    if (inWindow(performance.now()) && (document.hidden || !document.hasFocus())) lostFocus = true;
  };
  if (verifyStop) {
    document.addEventListener('visibilitychange', checkFocus);
    window.addEventListener('blur', checkFocus);
  }
  function after(proto, key, tap) {
    const original = proto[key];
    methods.push(() => { proto[key] = original; });
    proto[key] = function (...args) {
      const value = original.apply(this, args);
      tap(this, args, value);
      return value;
    };
  }
  const perf = PerformanceMonitor.prototype;
  after(perf, 'endInference', (p) => {
    if (verifyStop) inferred++;
    if (inWindow(performance.now())) record.inference.push(p.lastLatencyMs);
  });
  after(perf, 'recordRenderFrame', () => {
    const t = performance.now();
    if (inWindow(t)) record.render.push(t - t0);
  });
  after(perf, 'recordDroppedFrame', (_, [n]) => {
    if (n > 0 && inWindow(performance.now())) record.drops.push(n);
  });
  after(perf, 'recordPipelineLatency', (_, [stage, ms, clock]) => {
    const retained = inWindow(performance.now());
    if (trackOverlay && stage === 'overlay') {
      if (retained) {
        record.overlayWork.drawn++;
        if (!pending) record.overlayWork.drawWithoutOffer++;
        record.overlayWork.carryOut = false;
      }
      pending = false;
    }
    if (record[stage] && Number.isFinite(ms) && ms >= 0 && retained) {
      record[stage].push([ms, clock]);
    }
  });
  if (trackOverlay) {
    const { PoseInterpolator } = await import('/src/filters/pose-interpolator.mjs');
    const markTarget = (next) => {
      if (inWindow(performance.now())) {
        if (next) record.overlayWork.offered++;
        if (pending) record.overlayWork[next ? 'superseded' : 'cleared']++;
        record.overlayWork.carryOut = next;
      }
      pending = next;
    };
    after(PoseInterpolator.prototype, 'setTarget', (_, [landmarks]) => markTarget(Boolean(landmarks)));
    after(PoseInterpolator.prototype, 'reset', () => markTarget(false));
  }
  const runner = MediaPipeRunner.prototype;
  after(runner, 'initialize', (r, _, promise) => {
    if (verifyStop) activeRunner = r;
    promise.then(({ model, delegate, success }) => {
      if (success) runtime.push({ model, delegate, preset: r.inferencePreset });
    }, () => {});
  });
  after(runner, 'detectForVideo', (_, __, result) => {
    if (result.landmarks && inWindow(performance.now())) record.detected++;
  });
  after(runner, '_getScaledSource', (_, [video], result) => {
    if (!inWindow(performance.now())) return;
    const w = result === video ? video.videoWidth : result.width;
    const h = result === video ? video.videoHeight : result.height;
    const key = `${w}x${h}`;
    record.staged[key] = (record.staged[key] || 0) + 1;
  });

  try {
    if (!video || !start || !stop || !modelChoice || !fallback || !document.hasFocus()) {
      throw new Error('App controls missing or benchmark tab not focused');
    }
    fallback.checked = false;
    fallback.dispatchEvent(new Event('change'));
    modelChoice.value = 'full';
    modelChoice.dispatchEvent(new Event('change'));
    start.click();
    for (let i = 0; i < 300 && id('record-button').disabled; i++) await wait(100);
    if (id('record-button').disabled) throw new Error('Live camera not ready: ' + id('app-message')?.textContent);
    const [track] = video.srcObject.getVideoTracks();
    const { width, height, frameRate } = track.getSettings(); // deliberately omit label/device and group IDs
    const source = { width, height, frameRate, videoWidth: video.videoWidth, videoHeight: video.videoHeight };
    if (source.videoWidth !== 640 || source.videoHeight !== 480 || frameRate !== 30 || !video.requestVideoFrameCallback) {
      throw new Error('Unexpected media settings: ' + JSON.stringify(source));
    }
    await wait(warmupMs);
    if (document.visibilityState !== 'visible' || !document.hasFocus()) throw new Error('Benchmark tab no longer foreground');
    const playbackBefore = video.getVideoPlaybackQuality();
    if (trackOverlay) record.overlayWork.carryIn = record.overlayWork.carryOut = pending;
    const startUtcMs = Date.now();
    t0 = performance.now();
    deadline = t0 + observeMs;
    while (performance.now() < deadline) await wait(Math.max(0, deadline - performance.now()));

    const endUtcMs = startUtcMs + observeMs;
    const playbackAfter = video.getVideoPlaybackQuality();
    const playback = {
      totalFrames: playbackAfter.totalVideoFrames - playbackBefore.totalVideoFrames,
      droppedFrames: playbackAfter.droppedVideoFrames - playbackBefore.droppedVideoFrames,
    };
    const state = { ready: !id('record-button').disabled, visibility: document.visibilityState,
      focused: document.hasFocus(), runtime, inference: record.inference.length, render: record.render.length };
    if (!state.ready || state.visibility !== 'visible' || !state.focused || lostFocus || runtime.length !== 1 ||
        runtime[0].model !== 'full' || !state.inference || !state.render) {
      throw new Error('Invalid live window: ' + JSON.stringify(state));
    }
    const result = { source, runtime: runtime[0], viewport: [innerWidth, innerHeight, devicePixelRatio],
      hidden: document.hidden, warmupMs, startUtcMs, endUtcMs, elapsedMs: observeMs, playback, ...record };
    if (verifyStop) {
      const tracks = video.srcObject.getTracks();
      const before = inferred;
      stop.click();
      await wait(350);
      result.teardown = tracks.length > 0 && tracks.every((t) => t.readyState === 'ended') &&
        video.srcObject === null && inferred === before && activeRunner?.landmarker === null &&
        activeRunner?.offscreenCanvas === null && id('record-button').disabled;
    }
    return result;
  } finally {
    if (stop && !stop.disabled) stop.click();
    if (verifyStop) {
      document.removeEventListener('visibilitychange', checkFocus);
      window.removeEventListener('blur', checkFocus);
    }
    for (const restore of methods.reverse()) restore();
  }
}

async function main(output, expectedDelegate) {
  if (!output || !['GPU', 'CPU'].includes(expectedDelegate)) {
    throw new Error('Usage: node live-observer.mjs OUTPUT_JSON GPU|CPU');
  }
  const version = await browserJson('/json/version');
  const browser = await openSocket(version.webSocketDebuggerUrl);
  let gpu;
  try {
    const { arguments: args } = await browser.send('Browser.getBrowserCommandLine');
    const opt = '--use-file-for-fake-video-capture=';
    const path = args.find((arg) => arg.startsWith(opt))?.slice(opt.length);
    if (!args.includes('--use-fake-device-for-media-stream') || !path || !isAbsolute(path) ||
        createHash('sha256').update(await readFile(path)).digest('hex') !== avatarY4m) {
      throw new Error('Refusing to start camera: requires the pinned Chromium fake-camera Y4M');
    }
    ({ gpu } = await browser.send('SystemInfo.getInfo'));
  } finally {
    browser.close();
  }
  const report = {
    clock: 'performance.now(); stages preserve app clock labels',
    browser: { product: version.Browser, v8: version['V8-Version'], webkit: version['WebKit-Version'],
      userAgent: version['User-Agent'], glRenderer: gpu.auxAttributes?.glRenderer ?? null,
      gpuCompositing: gpu.featureStatus?.gpu_compositing ?? null },
    expectedDelegate, focusEmulation: true, input: { kind: 'Chromium fake camera', sha256: avatarY4m }, cases: [],
  };
  for (const [index, preset] of ['adaptive', 'direct', 'direct', 'adaptive'].entries()) {
    const target = await browserJson('/json/new?about:blank', 'PUT');
    const socket = await openSocket(target.webSocketDebuggerUrl);
    try {
      await socket.send('Page.bringToFront');
      await socket.send('Emulation.setFocusEmulationEnabled', { enabled: true });
      const { errorText } = await socket.send('Page.navigate', { url: `${origin}/?input=${preset}` });
      if (errorText) throw new Error(errorText);
      await wait(800);
      const r = await socket.send('Runtime.evaluate', {
        expression: `(${observe})(4000, 10000)`, awaitPromise: true, returnByValue: true,
      });
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
      const row = r.result.value;
      if (row.runtime.delegate !== expectedDelegate || row.runtime.preset !== preset) {
        throw new Error('Unexpected delegate or input preset: ' + JSON.stringify(row.runtime));
      }
      report.cases.push({ id: `${index + 1}-${preset}`, ...row, summary: summarizeLive(row) });
      await writeFile(output, JSON.stringify(report, null, 2) + '\n');
      console.log(`${index + 1}-${preset}`, JSON.stringify(report.cases.at(-1).summary));
    } finally {
      try { await fetch(`${debug}/json/close/${target.id}`); } finally { socket.close(); }
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main(...process.argv.slice(2));
}

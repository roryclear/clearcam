import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setImmediate as flush } from 'node:timers/promises';
import { MediaPipeRunner } from '../src/tracking/mediapipe-runner.mjs';
import { TimelinePlayer } from '../src/sessions/timeline-player.mjs';

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function vision(createFromOptions) {
  return { FilesetResolver: { forVisionTasks: async () => ({}) }, PoseLandmarker: { createFromOptions } };
}

function landmarker() {
  return {
    closed: 0,
    close() { this.closed++; },
    detectForVideo() { return { landmarks: [], worldLandmarks: [] }; },
  };
}

// Import the real app and runner; stub only browser IO and the remote MediaPipe SDK.
class Element extends EventTarget {
  style = {};
  dataset = {};
  lastChild = {};
  lastElementChild = {};
  children = [];
  classList = new Set();
  srcObject = null;
  videoWidth = 640;
  videoHeight = 480;
  callbacks = new Map();
  callbackId = 0;
  ctx = {
    painted: false, clearRect() { this.painted = false; },
    save() {}, restore() {}, beginPath() {}, arc() {},
    fill() { this.painted = true; }, stroke() { this.painted = true; },
  };

  constructor() {
    super();
    this.classList.toggle = (name, on) => on ? this.classList.add(name) : this.classList.delete(name);
    this.classList.remove = name => this.classList.delete(name);
  }

  append(...children) {
    for (const child of children) child.parentElement = this;
    this.children.push(...children);
  }
  replaceChildren(...children) { this.children = children; }
  setAttribute() {}
  getContext() { return this.ctx; }
  click() { if (!this.disabled) this.dispatchEvent(new Event('click')); }
  async play() { this.paused = false; }
  pause() { this.paused = true; }
  requestVideoFrameCallback(callback) { this.callbacks.set(++this.callbackId, callback); return this.callbackId; }
  cancelVideoFrameCallback(id) { this.callbacks.delete(id); }
}

function syntheticStream() {
  const track = Object.assign(new EventTarget(), {
    kind: 'video', readyState: 'live', stops: 0,
    stop() { this.stops++; this.readyState = 'ended'; },
    disconnect() { this.readyState = 'ended'; this.dispatchEvent(new Event('ended')); },
  });
  return { track, getVideoTracks: () => [track], getTracks: () => [track] };
}

let appId = 0;
async function openApp(t, { getUserMedia, loadVision }) {
  const elements = new Map();
  const el = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const browser = new EventTarget();
  const raf = new Map();
  let rafId = 0;
  Object.assign(browser, {
    isSecureContext: true,
    requestAnimationFrame(callback) { raf.set(++rafId, callback); return rafId; },
    cancelAnimationFrame(id) { raf.delete(id); },
  });
  const globals = {
    window: browser,
    document: { getElementById: el, createElement: () => new Element(), querySelectorAll: () => [] },
    navigator: { mediaDevices: { getUserMedia }, userAgent: 'Node camera test' },
    Option: class { constructor(text, value) { Object.assign(this, { text, value }); } },
  };
  for (const [key, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { value, configurable: true });
    t.after(() => {
      if (previous) Object.defineProperty(globalThis, key, previous);
      else delete globalThis[key];
    });
  }
  const initialize = MediaPipeRunner.prototype.initialize;
  t.mock.method(MediaPipeRunner.prototype, 'initialize', function (...args) {
    this.loadVision = loadVision;
    return initialize.apply(this, args);
  });
  await import(`../src/app.mjs?camera-test=${++appId}`);
  const video = el('camera-video');
  const canvas = el('pose-canvas');
  const start = el('start-button');
  const stop = el('stop-button');
  const flip = el('switch-button');
  const record = el('record-button');
  const badge = el('capture-label').lastElementChild;
  const message = el('app-message');
  function assertOffline() {
    assert.equal(badge.textContent, 'OFFLINE');
    assert.equal(video.srcObject, null);
    assert.equal(start.disabled, false);
    assert.equal(stop.disabled, true);
    assert.equal(flip.disabled, true);
    assert.equal(record.disabled, true);
    assert.equal(el('model-choice').disabled, false);
    assert.equal(raf.size, 0);
    assert.equal(video.callbacks.size, 0);
    assert.equal(canvas.ctx.painted, false);
  }
  return { video, canvas, replay: el('replay-canvas'), start, stop, flip, record, badge, message, assertOffline };
}

test('stopping during SDK import cannot start a model or publish stale progress', async () => {
  const sdk = deferred();
  const statuses = [];
  const model = landmarker();
  let filesetRequests = 0;
  let modelRequests = 0;
  const runner = new MediaPipeRunner({ loadVision: () => sdk.promise });
  const pending = runner.initialize('lite', status => statuses.push(status));
  const statusesAtStop = [...statuses];
  runner.close();
  const api = vision(async () => { modelRequests++; return model; });
  api.FilesetResolver.forVisionTasks = async () => { filesetRequests++; return {}; };
  sdk.resolve(api);

  assert.equal((await pending).stale, true);
  assert.equal(filesetRequests, 0);
  assert.equal(modelRequests, 0);
  assert.deepEqual(statuses, statusesAtStop);
  assert.equal(runner.isInitializing, false);
});

test('a rejected model from a stopped generation does not launch fallback work during retry', async () => {
  const oldLoading = deferred();
  const retryLoading = deferred();
  const oldEntered = deferred();
  const retryEntered = deferred();
  const attempts = [];
  const runner = new MediaPipeRunner({ loadVision: async () => vision((_fileset, { baseOptions }) => {
    attempts.push(baseOptions.delegate);
    if (attempts.length === 1) {
      oldEntered.resolve();
      return oldLoading.promise;
    }
    if (attempts.length === 2) {
      retryEntered.resolve();
      return retryLoading.promise;
    }
    return landmarker();
  }) });
  const old = runner.initialize('full');
  await oldEntered.promise;
  runner.close();
  const retry = runner.initialize('full');
  await retryEntered.promise;
  oldLoading.reject(new Error('aborted first model'));

  assert.equal((await old).stale, true);
  assert.deepEqual(attempts, ['GPU', 'GPU']);
  assert.equal(runner.isInitializing, true);
  const model = landmarker();
  retryLoading.resolve(model);
  assert.equal((await retry).success, true);
  assert.equal(runner.landmarker, model);
  runner.close();
  assert.equal(model.closed, 1);
});

test('stopping during WASM resolution cannot create a landmarker', async () => {
  const resolving = deferred();
  const entered = deferred();
  let modelRequests = 0;
  const api = vision(async () => { modelRequests++; return landmarker(); });
  api.FilesetResolver.forVisionTasks = () => {
    entered.resolve();
    return resolving.promise;
  };
  const runner = new MediaPipeRunner({ loadVision: async () => api });
  const pending = runner.initialize('lite');
  await entered.promise;
  runner.close();
  resolving.resolve({});

  assert.equal((await pending).stale, true);
  assert.equal(modelRequests, 0);
});

test('a disconnected camera goes offline through the same teardown as Stop', async t => {
  const stream = syntheticStream();
  const model = landmarker();
  const app = await openApp(t, { getUserMedia: async () => stream, loadVision: async () => vision(async () => model) });
  app.start.click();
  await flush();
  assert.equal(app.badge.textContent, 'LIVE');
  app.canvas.ctx.painted = true;
  stream.track.disconnect();

  app.assertOffline();
  assert.equal(model.closed, 1);
  assert.match(app.message.textContent, /camera disconnected.*start camera/i);
});

test('model load failure releases the camera with model-specific retry guidance', async t => {
  const streams = [];
  let loads = 0;
  const model = landmarker();
  const app = await openApp(t, {
    getUserMedia: async () => {
      const stream = syntheticStream();
      streams.push(stream);
      return stream;
    },
    loadVision: async () => {
      if (++loads === 1) throw new DOMException('simulated model asset failure', 'NotAllowedError');
      return vision(async () => model);
    },
  });
  const errors = t.mock.method(console, 'error', () => {});
  app.start.click();
  await flush();

  app.assertOffline();
  assert.equal(errors.mock.callCount(), 1);
  assert.equal(streams[0].track.readyState, 'ended');
  assert.match(app.message.textContent, /pose model.*network.*start camera/i);
  assert.equal(app.message.classList.has('is-error'), true);

  app.start.click();
  await flush();
  assert.equal(app.video.srcObject, streams[1]);
  assert.equal(app.badge.textContent, 'LIVE');
  assert.equal(app.message.classList.has('is-error'), false);
  app.stop.click();
  app.assertOffline();
  assert.equal(model.closed, 1);
});

test('permission denial remains retryable without starting the tracker', async t => {
  const stream = syntheticStream();
  let requests = 0;
  let loads = 0;
  const app = await openApp(t, {
    getUserMedia: async () => {
      if (++requests === 1) throw new DOMException('denied', 'NotAllowedError');
      return stream;
    },
    loadVision: async () => { loads++; return vision(async () => landmarker()); },
  });
  t.mock.method(console, 'error', () => {});
  app.start.click();
  await flush();
  app.assertOffline();
  assert.match(app.message.textContent, /permission denied.*settings.*retry/i);
  assert.equal(app.message.classList.has('is-error'), true);
  assert.equal(loads, 0);

  app.start.click();
  await flush();
  assert.equal(app.video.srcObject, stream);
  assert.equal(app.badge.textContent, 'LIVE');
  app.stop.click();
  app.assertOffline();
});

test('a late permission grant does not replace the active retry stream', async t => {
  const permission = deferred();
  const late = syntheticStream();
  const current = syntheticStream();
  let requests = 0;
  let loads = 0;
  const app = await openApp(t, {
    getUserMedia: () => ++requests === 1 ? permission.promise : Promise.resolve(current),
    loadVision: async () => { loads++; return vision(async () => landmarker()); },
  });
  app.start.click();
  app.start.click();
  assert.equal(requests, 1);
  assert.equal(app.stop.disabled, false);
  app.stop.click();
  app.assertOffline();

  app.start.click();
  await flush();
  permission.resolve(late);
  await flush();
  assert.equal(late.track.stops, 1);
  assert.equal(current.track.readyState, 'live');
  assert.equal(app.video.srcObject, current);
  assert.equal(loads, 1);
  app.stop.click();
  app.assertOffline();
});

test('Stop releases a preview during pending model creation and closes its late result', async t => {
  const loading = deferred();
  const entered = deferred();
  const old = syntheticStream();
  const current = syntheticStream();
  const staleModel = landmarker();
  const currentModel = landmarker();
  let requests = 0;
  let attempts = 0;
  const app = await openApp(t, {
    getUserMedia: async () => ++requests === 1 ? old : current,
    loadVision: async () => vision(() => {
      if (++attempts !== 1) return currentModel;
      entered.resolve();
      return loading.promise;
    }),
  });
  app.start.click();
  await entered.promise;
  assert.equal(app.video.srcObject, old);
  assert.equal(app.badge.textContent, 'STARTING');
  app.stop.click();
  app.assertOffline();
  assert.equal(old.track.stops, 1);

  app.start.click();
  await flush();
  const readyMessage = app.message.textContent;
  loading.resolve(staleModel);
  await flush();
  assert.equal(staleModel.closed, 1);
  assert.equal(currentModel.closed, 0);
  assert.equal(app.video.srcObject, current);
  assert.equal(app.badge.textContent, 'LIVE');
  assert.equal(app.message.textContent, readyMessage);
  app.stop.click();
  app.assertOffline();
  assert.equal(current.track.stops, 1);
  assert.equal(currentModel.closed, 1);
});

test('repeated start, flip and Stop each release their own preview, callbacks and overlay', async t => {
  const streams = [];
  const models = [];
  const requests = [];
  const app = await openApp(t, {
    getUserMedia: async constraints => {
      requests.push(constraints);
      const stream = syntheticStream();
      streams.push(stream);
      return stream;
    },
    loadVision: async () => vision(async () => {
      const model = landmarker();
      models.push(model);
      return model;
    }),
  });
  for (let i = 0; i < 2; i++) {
    app.start.click();
    await flush();
    assert.equal(app.badge.textContent, 'LIVE');
    assert.equal(app.record.disabled, false);
    app.flip.click();
    await flush();
    const before = i * 2;
    assert.equal(app.video.srcObject, streams[before + 1]);
    assert.equal(streams[before].track.stops, 1);
    assert.equal(models[before].closed, 1);
    assert.notEqual(requests[before].video.facingMode.ideal, requests[before + 1].video.facingMode.ideal);
    streams[before].track.disconnect(); // an old source cannot end the new one
    assert.equal(app.badge.textContent, 'LIVE');
    assert.equal(app.video.callbacks.size, 1);
    app.canvas.ctx.painted = true;
    app.stop.click();
    app.stop.click();
    app.assertOffline();
  }
  assert.deepEqual(requests.map(c => c.audio), [false, false, false, false]);
  assert.deepEqual(streams.map(s => s.track.stops), [1, 1, 1, 1]);
  assert.deepEqual(models.map(m => m.closed), [1, 1, 1, 1]);
});

test('loading a completed recording after camera Stop paints only the replay canvas', async t => {
  let player;
  const subscribe = TimelinePlayer.prototype.subscribe;
  t.mock.method(TimelinePlayer.prototype, 'subscribe', function (listener) {
    player = this;
    return subscribe.call(this, listener);
  });
  const stream = syntheticStream();
  const app = await openApp(t, {
    getUserMedia: async () => stream,
    loadVision: async () => vision(async () => landmarker()),
  });
  app.start.click();
  await flush();
  assert.equal(app.badge.textContent, 'LIVE');
  app.stop.click();
  app.assertOffline();

  const landmarks = Array(12).fill(null);
  landmarks[11] = [0.5, 0.5, 0, 1];
  player.loadSession({ frames: [{ timeMs: 0, landmarks }] });
  assert.equal(app.replay.ctx.painted, true);
  assert.equal(app.canvas.ctx.painted, false);
});

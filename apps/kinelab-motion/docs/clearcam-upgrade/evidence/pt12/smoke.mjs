// Synthetic loopback QA only. Requires an isolated Chrome started with the fake device flag.
import assert from 'node:assert/strict';

const debug = 'http://127.0.0.1:4742';
const origin = 'http://localhost:4173';
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

async function debuggerJson(path, method = 'GET') {
  const response = await fetch(debug + path, { method, signal: AbortSignal.timeout(5000) });
  assert.equal(response.ok, true, `debugger ${method} ${path}: ${response.status}`);
  return response.json();
}

async function connect(url) {
  assert.equal(new URL(url).origin, 'ws://127.0.0.1:4742');
  const socket = new WebSocket(url);
  const pending = new Map();
  let seq = 0;
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', reject, { once: true });
  });
  socket.addEventListener('message', ({ data }) => {
    const { id, error, result } = JSON.parse(data);
    const call = pending.get(id);
    if (!call) return;
    pending.delete(id);
    clearTimeout(call.timer);
    if (error) call.reject(new Error(error.message));
    else call.resolve(result);
  });
  return {
    send(method, params = {}) {
      return new Promise((resolve, reject) => {
        const id = ++seq;
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`${method} timed out`));
        }, 25000);
        pending.set(id, { resolve, reject, timer });
        socket.send(JSON.stringify({ id, method, params }));
      });
    },
    close: () => socket.close(),
  };
}

async function configureSmoke() {
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const el = id => document.getElementById(id);
  const video = el('camera-video');
  const canvas = el('pose-canvas');
  const record = el('record-button');
  const start = el('start-button');
  const stop = el('stop-button');
  const message = () => el('app-message').textContent;
  const state = () => el('capture-label').lastElementChild.textContent;
  const check = (ok, why) => { if (!ok) throw new Error(`${why}; state=${state()}, status=${message()}`); };
  async function until(condition, why) {
    const end = performance.now() + 7000;
    while (!(await condition())) {
      check(performance.now() < end, why);
      await wait(40);
    }
  }
  function painted() {
    const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    return pixels.some((value, index) => index % 4 === 3 && value !== 0);
  }
  const observations = [];
  const requests = [];
  const media = navigator.mediaDevices;
  const originalCamera = media.getUserMedia.bind(media);
  media.getUserMedia = async constraints => {
    const request = { audio: constraints.audio, facing: constraints.video.facingMode.ideal };
    requests.push(request);
    try {
      request.stream = await originalCamera(constraints); // Chromium's synthetic test-pattern source
      return request.stream;
    } catch (err) {
      request.error = err.name;
      throw err;
    }
  };
  const { MediaPipeRunner } = await import('/src/tracking/mediapipe-runner.mjs');
  const initialize = MediaPipeRunner.prototype.initialize;
  const models = [];
  let attempts = 0;
  let failNext = true;
  const landmarks = Array.from({ length: 33 }, (_, i) => ({ x: 0.35 + (i % 2) * 0.3, y: 0.15 + i * 0.02, z: 0, visibility: 1 }));
  MediaPipeRunner.prototype.initialize = function (...args) {
    this.loadVision = async () => {
      attempts++;
      if (failNext) {
        failNext = false;
        throw new Error('pt12 simulated SDK/model download failure');
      }
      return {
        FilesetResolver: { forVisionTasks: async () => ({}) },
        PoseLandmarker: {
          createFromOptions: async () => {
            const model = { calls: 0, closes: 0 };
            models.push(model);
            return {
              close() { model.closes++; },
              detectForVideo() { model.calls++; return { landmarks: [landmarks], worldLandmarks: [] }; },
            };
          },
        },
      };
    };
    return initialize.apply(this, args);
  };
  const { defaultSessionStorage: storage } = await import('/src/sessions/session-storage.mjs');
  const { defaultVideoStore: store } = await import('/src/sessions/video-store.mjs');

  async function assertOffline(stream, model) {
    check(state() === 'OFFLINE' && video.srcObject === null && video.paused, 'preview not released');
    check(!start.disabled && stop.disabled && record.disabled, 'offline controls incorrect');
    check(!painted(), 'stale overlay pixels');
    if (stream) check(stream.getTracks().every(t => t.readyState === 'ended'), 'stale media track');
    if (model) {
      const calls = model.calls;
      check(model.closes === 1, 'model not closed exactly once');
      await wait(150);
      check(model.calls === calls, 'inference continued after Stop');
      check(!painted(), 'camera canvas repainted after Stop');
    }
  }
  async function awaitLive(count) {
    await until(() => state() === 'LIVE' && requests.length === count && painted(), 'live overlay did not paint');
    check(!record.disabled && !video.paused && video.srcObject.getAudioTracks().length === 0, 'capture constraints or controls changed');
  }
  window.pt12 = {
    async deny() {
      start.click();
      await until(() => /permission denied/i.test(message()), 'permission denial not reported');
      await assertOffline();
      check(requests[0].error === 'NotAllowedError' && attempts === 0, 'wrong denied path');
      observations.push({ case: 'browser-denied', error: requests[0].error, state: state(), modelAttempts: attempts, status: message() });
    },
    async exercise() {
      start.click();
      await until(() => /pose model could not load/i.test(message()), 'model failure not reported');
      check(attempts === 1 && requests[1].stream, 'no real preview stream acquired before failure');
      await assertOffline(requests[1].stream);
      observations.push({ case: 'injected-model-failure', state: state(), track: requests[1].stream.getVideoTracks()[0].readyState, status: message() });

      start.click();
      await awaitLive(3);
      const size = [video.videoWidth, video.videoHeight];
      check(storage.getIndex().length === 0, 'startup unexpectedly recorded');
      el('switch-button').click();
      await awaitLive(4);
      check(requests[2].facing !== requests[3].facing && requests[2].stream.getTracks().every(t => t.readyState === 'ended'), 'flip did not release original stream or switch facing preference');
      check(models[0].closes === 1 && requests.every(r => r.audio === false), 'flip left a model or changed audio request');
      observations.push({ case: 'retry-and-flip', state: state(), size, facing: requests.slice(2, 4).map(r => r.facing), oldTrack: 'ended', oldModelCloseCount: models[0].closes, overlayPainted: painted() });

      const beforeRecord = models[1].calls;
      // PT 13 made raw-video authorization separate from the Record action.
      el('include-video')?.click();
      record.click();
      await until(() => models[1].calls >= beforeRecord + 12, 'recording did not receive inference frames');
      stop.click(); // finalize active recording using the normal camera Stop path
      await assertOffline(requests[3].stream, models[1]);
      await until(() => storage.getIndex().length === 1, 'recorded telemetry did not save');
      const session = storage.getIndex()[0];
      let blob;
      await until(async () => Boolean(blob = await store.getVideo(session.id)), 'recorded video did not save');
      check(session.frameCount > 0 && blob.size > 0 && video.srcObject === null, 'recording is empty or camera remained active');
      observations.push({ case: 'record-then-camera-stop', state: state(), track: requests[3].stream.getVideoTracks()[0].readyState, modelCloseCount: models[1].closes, overlayPainted: painted(), telemetryFrames: session.frameCount, blobBytes: blob.size, mime: blob.type });

      start.click();
      await awaitLive(5);
      stop.click();
      await assertOffline(requests[4].stream, models[2]);
      observations.push({ case: 'second-start-stop', state: state(), track: requests[4].stream.getVideoTracks()[0].readyState, modelCloseCount: models[2].closes, overlayPainted: painted() });
      check(window.pt12Errors.uncaught.length === 0, 'unexpected page exception');
      check(window.pt12Errors.console.length === 2 && window.pt12Errors.console.every(s => s.startsWith('Camera startup failed:')), 'unexpected console errors');
      return { observations, errors: window.pt12Errors };
    },
  };
}

const version = await debuggerJson('/json/version');
const browser = await connect(version.webSocketDebuggerUrl);
let page, browserContextId;
try {
  const { arguments: args } = await browser.send('Browser.getBrowserCommandLine');
  assert(args.includes('--use-fake-device-for-media-stream'), 'fake device is mandatory');
  assert(args.includes('--remote-debugging-address=127.0.0.1'), 'loopback debugger is mandatory');
  assert(!args.includes('--use-fake-ui-for-media-stream'), 'permission override must not be bypassed');
  ({ browserContextId } = await browser.send('Target.createBrowserContext'));
  const { targetId } = await browser.send('Target.createTarget', { url: 'about:blank', browserContextId });
  const tab = (await debuggerJson('/json/list')).find(target => target.id === targetId);
  assert(tab, 'isolated QA tab not visible to debugger');
  page = await connect(tab.webSocketDebuggerUrl);
  await page.send('Page.enable');
  await page.send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.pt12Errors = { console: [], uncaught: [] };
    const originalError = console.error;
    console.error = (...a) => { pt12Errors.console.push(a.map(String).join(' ')); originalError(...a); };
    addEventListener('error', e => { if (e.message) pt12Errors.uncaught.push(e.message); });
    addEventListener('unhandledrejection', e => pt12Errors.uncaught.push(String(e.reason)));
  ` });
  await page.send('Page.navigate', { url: origin });
  async function evaluate(expression) {
    const result = await page.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  }
  for (let i = 0; i < 150 && !(await evaluate('location.origin === "http://localhost:4173" && document.readyState === "complete"')); i++) await wait(50);
  assert.equal(await evaluate('location.origin === "http://localhost:4173" && document.readyState === "complete"'), true);
  assert.equal(await evaluate('Boolean(window.pt12Errors)'), true, 'page error hook did not run');
  await evaluate(`(${configureSmoke})()`);
  const permission = setting => browser.send('Browser.setPermission', { permission: { name: 'camera' }, setting, origin, browserContextId });
  await permission('denied');
  await evaluate('pt12.deny()');
  await permission('granted');
  const result = await evaluate('pt12.exercise()');
  const { targetInfos } = await browser.send('Target.getTargets');
  const workers = targetInfos.filter(t => /worker/.test(t.type) &&
    (t.browserContextId === browserContextId || t.openerId === targetId) &&
    !t.url.startsWith('chrome-extension://'));
  assert.deepEqual(workers.map(t => [t.type, t.url.split(':')[0]]), [], 'page workers remain in the smoke context');
  console.log(JSON.stringify({ browser: version.Browser, source: 'Chromium fake device', sdk: 'simulated', workersAfterStop: workers.length, ...result }, null, 2));
} finally {
  page?.close();
  try {
    if (browserContextId) await browser.send('Target.disposeBrowserContext', { browserContextId });
  } finally {
    browser.close();
  }
}

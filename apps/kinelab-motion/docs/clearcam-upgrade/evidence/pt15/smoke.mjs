// Loopback only; disposable Chrome, fake camera, synthetic SDK landmarks.
import assert from 'node:assert/strict';

const debug = 'http://127.0.0.1:4742';
const request = (path, method = 'GET') => fetch(debug + path, { method, signal: AbortSignal.timeout(5000) });
const version = await (await request('/json/version')).json();
const tab = await (await request('/json/new?about:blank', 'PUT')).json();
assert.equal(new URL(tab.webSocketDebuggerUrl).origin, 'ws://127.0.0.1:4742');
const ws = new WebSocket(tab.webSocketDebuggerUrl);
let serial = 0;
let loaded;
const pending = new Map();
const errors = [];
ws.addEventListener('message', ({ data }) => {
  const msg = JSON.parse(data);
  if (msg.method === 'Page.loadEventFired') loaded();
  if (msg.method === 'Runtime.exceptionThrown' || (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error')) errors.push(msg.params);
  pending.get(msg.id)?.(msg);
});
function send(method, params = {}) {
  const id = ++serial;
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => { pending.delete(id); reject(new Error(`Timeout: ${method}`)); }, 25000);
    pending.set(id, msg => {
      pending.delete(id);
      clearTimeout(timeout);
      if (msg.error) reject(new Error(msg.error.message)); else resolve(msg.result);
    });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

async function scenario() {
  const $ = id => document.getElementById(id);
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const check = (valid, message) => { if (!valid) throw new Error(message); };
  const { MediaPipeRunner } = await import('/src/tracking/mediapipe-runner.mjs');
  const { PoseInterpolator } = await import('/src/filters/pose-interpolator.mjs');
  const { defaultSessionStorage: storage } = await import('/src/sessions/session-storage.mjs');
  const initialSessions = new Set(storage.getIndex().map(item => item.id));
  const saved = () => storage.getIndex().filter(item => !initialSessions.has(item.id));
  const video = $('camera-video');
  const canvas = $('pose-canvas');
  const ctx = canvas.getContext('2d');
  let overlayText = [];
  const clearRect = ctx.clearRect.bind(ctx);
  const fillText = ctx.fillText.bind(ctx);
  ctx.clearRect = (...args) => { overlayText = []; clearRect(...args); };
  ctx.fillText = (text, x, y, ...args) => { overlayText.push({ text, x, y }); fillText(text, x, y, ...args); };
  // Exaggerate the render-only offset so a mistaken measurement/label input is visible.
  const step = PoseInterpolator.prototype.step;
  PoseInterpolator.prototype.step = function (...args) {
    return step.apply(this, args)?.map((p, i) => i === 25 && p ? { ...p, x: 0.8 } : p) ?? null;
  };
  let callback;
  let frame = 0;
  let lastCapture;
  let pose = 'stand';
  let occluded = false;
  video.requestVideoFrameCallback = cb => { callback = cb; return frame + 1; };
  video.cancelVideoFrameCallback = () => { callback = null; };
  const initialize = MediaPipeRunner.prototype.initialize;
  MediaPipeRunner.prototype.initialize = function (...args) {
    this.loadVision = async () => ({
      FilesetResolver: { forVisionTasks: async () => ({}) },
      PoseLandmarker: { createFromOptions: async () => ({
        close() {},
        detectForVideo() {
          if (pose === 'lost') return { landmarks: [], worldLandmarks: [] };
          const points = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.14, z: 0, visibility: 1, presence: 1 }));
          for (const [side, x] of [[0, 0.35], [1, 0.65]]) {
            for (const [id, px, y] of [[11, x, 0.26], [13, x, 0.4], [15, x, 0.49],
              [23, x, pose === 'down' ? 0.60 : 0.48], [25, x, 0.71],
              [27, pose === 'down' ? x + 0.12 : x, pose === 'down' ? 0.71 : 0.84]]) {
              points[id + side] = { x: px, y, z: 0, visibility: 1, presence: occluded && id === 27 && side === 0 ? 0.1 : 1 };
            }
          }
          return { landmarks: [points], worldLandmarks: [] };
        },
      }) },
    });
    return initialize.apply(this, args);
  };
  const row = side => [...$('angle-list').children].find(el => el.querySelector('.angle-label').textContent.startsWith(`${side} KNEE`));
  const read = side => row(side).querySelector('.angle-value').textContent;
  const reason = side => row(side).querySelector('.angle-space').textContent;
  const reps = () => $('rep-count').textContent;
  async function samples(n, duplicate = false) {
    for (let i = 0; i < n; i++) {
      await wait(40);
      const now = performance.now();
      callback(now, { captureTime: duplicate ? lastCapture : now, mediaTime: ++frame / 25, presentedFrames: frame });
      if (!duplicate) lastCapture = now;
    }
  }
  function setting(id, value) {
    const input = $(id);
    if (typeof value === 'boolean') input.checked = value; else input.value = value;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }
  setting('cfg-track-angledim', '2d');
  setting('cfg-overlay-convention', 'clinical');
  setting('cfg-camera-mirror', 'off');
  setting('cfg-overlay-predict', true);
  const leftKneeLabel = () => overlayText.some(({ text, x, y }) =>
    text === '0°' && x < canvas.width / 2 && Math.abs(y - 0.71 * canvas.height) < 16);
  $('analysis-mode').value = 'squat';
  $('analysis-mode').dispatchEvent(new Event('change', { bubbles: true }));
  $('start-button').click();
  for (let i = 0; !callback && i < 80; i++) await wait(50);
  check(callback, `Camera did not start: ${$('app-message').textContent}`);
  $('record-button').click();
  await samples(5);
  await wait(40);
  check(read('LEFT') === '0°' && read('RIGHT') === '0°', 'A straight knee should be numeric zero flexion');
  check(leftKneeLabel(), 'Degree label did not stay with the real measurement when render landmarks moved');
  occluded = true;
  await samples(4);
  await wait(40);
  check(read('LEFT') === '—' && read('RIGHT') === '0°', 'Occlusion should withhold only the affected angle');
  check(!leftKneeLabel(), 'Overlay drew an occluded knee label');
  const occlusion = reason('LEFT');
  check(/confidence|occlu/i.test(occlusion), `Occlusion reason not visible in the row: ${occlusion}`);
  occluded = false;
  await samples(1);
  const recovery = reason('LEFT');
  check(read('LEFT') === '—' && /recover/i.test(recovery), 'First good observation restored the angle too early');
  await samples(1);
  check(read('LEFT') === '—', 'Second good observation restored the angle too early');
  await samples(3);
  check(read('LEFT') === '0°', 'Knee did not recover after consecutive good observations');
  await samples(1, true);
  const invalidClock = $('tracking-pill').innerText;
  check(read('LEFT') === '—' && /tim/i.test(invalidClock), 'Duplicate capture time looked current');
  await samples(5);
  for (const gap of ['partial occlusion', 'duplicate time', 'complete loss']) {
    pose = 'down';
    await samples(14);
    check(parseFloat(read('LEFT')) > 70 && reps() === '00', 'Expected to reach depth without a completed squat');
    if (gap === 'partial occlusion') { occluded = true; await samples(2); occluded = false; }
    if (gap === 'duplicate time') await samples(1, true);
    if (gap === 'complete loss') {
      pose = 'lost';
      await samples(2);
      check(read('LEFT') === '—' && /no.*pose|no.*body/i.test($('tracking-pill').innerText), 'Complete loss did not clear the HUD');
    }
    pose = 'down'; // recovery at depth must not arm a rep
    await samples(14);
    pose = 'stand';
    await samples(15);
    check(reps() === '00', `Rep completed across ${gap}: ${reps()}`);
  }
  pose = 'down';
  await samples(14);
  pose = 'stand';
  await samples(15);
  check(reps() === '01', `Fresh squat did not count after reacquisition: ${reps()}`);
  await wait(575); // no callback: never leave the last measurement displayed indefinitely
  const stale = $('tracking-pill').innerText;
  check(read('LEFT') === '—' && /stale|no new|tim/i.test(stale), 'A stalled camera left a trusted number on screen');
  $('stop-button').click();
  for (let i = 0; saved().length === 0 && i < 40; i++) await wait(50);
  const items = saved();
  check(items.length === 1, `Expected one new synthetic telemetry session: ${$('app-message').textContent}`);
  const session = storage.getSession(items[0].id);
  check(!session.hasVideo && session.finalReps === 1, `Unexpected saved video or rep count: ${JSON.stringify(items[0])}`);
  check(session.frames.some(f => f.angles.leftKnee === null && f.angles.rightKnee === 180 && f.rawAngles?.leftKnee === null), 'Recording did not preserve the occluded joint as missing');
  check(session.frames.some(f => f.angles.leftKnee === null && f.angles.rightKnee === null && f.status === 'tracking-lost'), 'Recording did not preserve the tracking gap');
  check(session.frames.some(f => f.angles.leftShoulder === 0), 'True zero was lost in the recording');
  return { occlusion, recovery, invalidClock, stale, predictedSkeletonSeparated: true,
    interruptedAttemptsCounted: 0, reps: session.finalReps, recordedFrames: session.frames.length };
}

try {
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
  });
  await send('Page.enable');
  await send('Runtime.enable');
  const page = new Promise(resolve => { loaded = resolve; });
  const navigation = await send('Page.navigate', { url: 'http://127.0.0.1:4173' });
  assert.ok(!navigation.errorText, navigation.errorText);
  await Promise.race([page, new Promise((_, reject) => setTimeout(() => reject(new Error('Page load timeout')), 8000).unref())]);
  const result = await send('Runtime.evaluate', { expression: `(${scenario})()`, awaitPromise: true, returnByValue: true });
  assert.ok(!result.exceptionDetails, result.exceptionDetails?.exception?.description);
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ browser: version.Browser, ...result.result.value, consoleErrors: errors }, null, 2));
} finally {
  ws.close();
  assert.ok((await request(`/json/close/${tab.id}`)).ok);
}

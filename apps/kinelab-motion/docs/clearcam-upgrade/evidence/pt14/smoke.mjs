// Loopback only: use a disposable Chrome with fake-camera flags and a fresh profile.
import assert from 'node:assert/strict';

const debuggerOrigin = 'http://127.0.0.1:4742';
const origin = 'http://127.0.0.1:4173';
const request = (path, method = 'GET') => fetch(debuggerOrigin + path, { method, signal: AbortSignal.timeout(5000) });
const version = await (await request('/json/version')).json();
const target = await (await request('/json/new?about:blank', 'PUT')).json();
assert.equal(new URL(target.webSocketDebuggerUrl).origin, 'ws://127.0.0.1:4742');
const ws = new WebSocket(target.webSocketDebuggerUrl);
const pending = new Map();
const consoleErrors = [];
let serial = 0;
let pageLoaded;
ws.addEventListener('message', ({ data }) => {
  const message = JSON.parse(data);
  if (message.method === 'Page.loadEventFired') pageLoaded?.();
  if (message.method === 'Runtime.exceptionThrown') consoleErrors.push(message.params.exceptionDetails);
  if (message.method === 'Runtime.consoleAPICalled' && message.params.type === 'error') {
    consoleErrors.push(message.params.args.map(arg => arg.value ?? arg.description));
  }
  pending.get(message.id)?.(message);
});
function command(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++serial;
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error(`CDP timeout: ${method}`));
    }, 25000);
    pending.set(id, msg => {
      clearTimeout(timer);
      pending.delete(id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    });
    ws.send(JSON.stringify({ id, method, params }));
  });
}
async function evaluate(fn) {
  const { result, exceptionDetails } = await command('Runtime.evaluate', {
    expression: `(${fn})()`, awaitPromise: true, returnByValue: true,
  });
  assert.ok(!exceptionDetails, exceptionDetails?.exception?.description ?? exceptionDetails?.text);
  return result.value;
}
async function checkAngles() {
  const $ = id => document.getElementById(id);
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const check = (ok, why) => { if (!ok) throw new Error(`${why}. UI: ${$('app-message').textContent}`); };
  async function until(predicate, why) {
    const end = performance.now() + 4000;
    while (!predicate() && performance.now() < end) await wait(40);
    check(predicate(), why);
  }
  const { MediaPipeRunner } = await import('/src/tracking/mediapipe-runner.mjs');
  const { defaultSessionStorage: storage } = await import('/src/sessions/session-storage.mjs');
  const previouslySaved = new Set(storage.getIndex().map(item => item.id));
  const video = $('camera-video');
  const toggle = $('angle-dim-toggle');
  const stop = $('stop-button');
  const start = $('start-button');
  const point = (x, y, z = 0) => ({ x, y, z, visibility: 1, presence: 1 });
  const image = { 11: [0.3, 0.2], 12: [0.65, 0.2], 23: [0.3, 0.35], 24: [0.65, 0.35],
    25: [0.3, 0.5], 26: [0.65, 0.5], 27: [0.3, 0.65], 28: [0.65, 0.65] };
  // Shoulder/hip line has equal X and Z offsets (45° yaw). Left knee is 90°
  // in 3D; the right ankle has no depth, so that knee can only come from 2D.
  const world = { 11: point(0, 0.6, 0), 12: point(0.2, 0.6, 0.2), 23: point(0, 0, 0),
    24: point(0.2, 0, 0.2), 25: point(0, 0.3, 0), 26: point(0.2, 0.3, 0.2),
    27: point(0, 0.3, 0.3), 28: { x: 0.2, y: 0.6, visibility: 1, presence: 1 } };
  const originalInitialize = MediaPipeRunner.prototype.initialize;
  let frames = 0;
  MediaPipeRunner.prototype.initialize = function (...args) {
    this.loadVision = async () => ({
      FilesetResolver: { forVisionTasks: async () => ({}) },
      PoseLandmarker: { createFromOptions: async () => ({
        close() {},
        detectForVideo() {
          frames++;
          const dx = 0.15 * video.videoHeight / video.videoWidth; // left ankle: 45° to image vertical
          const landmarks = Array.from({ length: 33 }, (_, i) => image[i]
            ? point(image[i][0] + (i === 27 ? dx : 0), image[i][1]) : point(0.5, 0.5));
          return { landmarks: [landmarks], worldLandmarks: [Array.from({ length: 33 }, (_, i) => world[i] ?? point(0, 0))] };
        },
      }) },
    });
    return originalInitialize.apply(this, args);
  };
  const row = side => [...$('angle-list').children].find(el => el.querySelector('.angle-label').textContent.startsWith(`${side} KNEE`));
  const reading = side => row(side).querySelector('.angle-value').textContent;
  const describes = (side, pattern) => pattern.test(row(side).innerText);
  const pair = () => [row('LEFT').innerText.replaceAll('\n', ' · '), row('RIGHT').innerText.replaceAll('\n', ' · ')];
  function changeSetting(id, value) {
    $('open-settings').click();
    const control = $(id);
    control.value = value;
    control.dispatchEvent(new Event('change', { bubbles: true }));
    $('close-settings').click();
  }
  changeSetting('cfg-camera-mirror', 'off');
  changeSetting('cfg-overlay-convention', 'clinical');
  changeSetting('cfg-track-angledim', 'auto');
  toggle.click();
  check($('cfg-track-angledim').value === '3d', '3D preference not selected');
  start.click();
  await until(() => reading('LEFT') === '90°' && reading('RIGHT') === '0°', '3D preference did not show known knee values');
  check(describes('LEFT', /model-estimated 3d/i), `3D knee has no actual source label: ${pair()}`);
  check(describes('RIGHT', /projected 2d/i), `2D fallback mislabeled: ${pair()}`);
  const preferred3D = pair();

  toggle.click();
  await until(() => reading('LEFT') === '45°', 'projected mode did not use unadjusted source pixels');
  check(reading('RIGHT') === '0°' && describes('LEFT', /projected 2d/i) && describes('RIGHT', /projected 2d/i), 'projected labels or anatomical sides incorrect');
  check(/flexion.*0°.*straight/i.test($('angle-list').parentElement.innerText), 'flexion-from-straight convention is not visible');
  check(video.style.transform !== 'scaleX(-1)', 'preview was unexpectedly mirrored');
  const projected = pair();

  toggle.click();
  await until(() => describes('LEFT', /blend/i) && describes('RIGHT', /yaw-adjusted 2d/i), `Auto did not disclose blend and yaw-adjusted fallback: ${pair()}`);
  const automatic = pair();
  stop.click();
  changeSetting('cfg-track-angledim', '2d');
  changeSetting('cfg-camera-mirror', 'on');
  start.click();
  await until(() => video.style.transform === 'scaleX(-1)' && reading('LEFT') === '45°', 'mirrored preview did not show projection');
  check(pair().join('|') === projected.join('|'), 'preview mirroring changed the L/R values or labels');
  const mirrored = pair();
  const size = [video.videoWidth, video.videoHeight];
  const prior = frames;
  $('record-button').click();
  await until(() => frames >= prior + 16, 'no synthetic frames captured');
  stop.click(); // also saves and opens the telemetry-only replay
  await until(() => !$('analytics-drawer').hidden && /source not recorded/i.test(row('LEFT').innerText), 'replay was incorrectly assigned a live coordinate space');
  check(reading('LEFT') === '45°' && reading('RIGHT') === '0°', 'replay did not use clinical display convention');
  const replayClinical = pair();
  const saved = storage.getIndex().filter(item => !previouslySaved.has(item.id));
  check(saved.length === 1, 'expected exactly one new session');
  const session = storage.getSession(saved[0].id);
  check(!session.hasVideo && session.frames.length > 0, 'expected only telemetry');
  check(session.frames.every(f => f.angles.leftKnee === 135 && f.angles.rightKnee === 180 &&
    f.rawAngles.leftKnee === 135 && f.rawAngles.rightKnee === 180), 'live or raw replay payload changed interior convention');
  changeSetting('cfg-overlay-convention', 'interior');
  await until(() => reading('LEFT') === '135°' && reading('RIGHT') === '180°', 'interior replay display did not refresh');
  check(/interior.*180°.*straight/i.test($('angle-list').parentElement.innerText), 'interior convention is not visible');
  return { size, preferred3D, projected, automatic, mirrored, replayClinical, replayInterior: pair(),
    recordedFrames: session.frames.length };
}

try {
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
  });
  await command('Page.enable');
  await command('Runtime.enable');
  await command('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  const loaded = Promise.race([new Promise(resolve => { pageLoaded = resolve; }),
    new Promise((_, reject) => setTimeout(() => reject(new Error('Page load timeout')), 8000).unref())]);
  const navigation = await command('Page.navigate', { url: origin });
  assert.ok(!navigation.errorText, navigation.errorText);
  await loaded;
  const observations = await evaluate(checkAngles);
  const viewports = {};
  for (const width of [1440, 768, 375]) {
    await command('Emulation.setDeviceMetricsOverride', { width, height: 900, deviceScaleFactor: 1, mobile: false });
    viewports[width] = await evaluate(() => Array.from(document.querySelectorAll('#angle-list .angle-row')).every(row => {
      const bounds = row.getBoundingClientRect();
      return bounds.left >= 0 && bounds.right <= innerWidth && row.scrollWidth <= row.clientWidth + 1;
    }));
    assert.equal(viewports[width], true, `Angle rows overflow at ${width}px`);
  }
  assert.deepEqual(consoleErrors, []);
  console.log(JSON.stringify({ browser: version.Browser, ...observations, viewports, consoleErrors }, null, 2));
} finally {
  ws.close();
  const closed = await request(`/json/close/${target.id}`);
  assert.ok(closed.ok, 'Could not close smoke-test tab');
}

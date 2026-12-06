// Real loopback Chrome and app; only the camera input and MediaPipe SDK observations are synthetic.
import assert from 'node:assert/strict';

const origin = 'http://127.0.0.1:4742';
const request = (path, method = 'GET') => fetch(origin + path, { method, signal: AbortSignal.timeout(5000) });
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
  const result = {};
  const status = $('camera-setup-status');
  check(status?.getAttribute('role') === 'status', 'Camera setup readiness is not present as text in a status region');
  check(!$('cfg-track-tiltfix').checked, 'Beta roll correction must be off by default');
  check(/out of plane.*perspective|perspective.*out of plane/i.test($('camera-setup-limits').textContent), 'Projection limits not shown');
  const { MediaPipeRunner } = await import('/src/tracking/mediapipe-runner.mjs');
  const video = $('camera-video');
  let callback, frame = 0;
  let sample = 'front', cropped = false;
  video.requestVideoFrameCallback = cb => { callback = cb; return frame + 1; };
  video.cancelVideoFrameCallback = () => { callback = null; };
  const initialize = MediaPipeRunner.prototype.initialize;
  MediaPipeRunner.prototype.initialize = function (...args) {
    this.loadVision = async () => ({
      FilesetResolver: { forVisionTasks: async () => ({}) },
      PoseLandmarker: { createFromOptions: async () => ({
        close() {},
        detectForVideo() {
          const p = (x, y, z = 0) => ({ x, y, z, visibility: 1, presence: 1 });
          const points = Array.from({ length: 33 }, () => p(0.5, 0.12));
          for (const [offset, x] of [[0, 0.43], [1, 0.57]]) {
            for (const [id, y] of [[11, 0.24], [13, 0.39], [15, 0.52], [23, 0.49], [25, 0.67], [27, 0.86], [29, 0.87], [31, 0.88]]) {
              points[id + offset] = p(x, y);
            }
          }
          if (cropped) points[15] = p(-0.05, 0.52);
          const world = Array(33).fill(null);
          for (const [left, y] of [[11, 0.24], [23, 0.49]]) {
            const [dx, dz] = sample === 'front' ? [0.3, 0] : sample === 'oblique' ? [0.15, 0.26] : [0, 0.3];
            world[left] = p(0, y, 0);
            world[left + 1] = p(dx, y, sample === 'twisted' && left === 23 ? -dz : dz);
          }
          return { landmarks: [points], worldLandmarks: sample === 'no-depth' ? [] : [world] };
        },
      }) },
    });
    return initialize.apply(this, args);
  };
  function pick(id, value) {
    $(id).value = value;
    $(id).dispatchEvent(new Event('change', { bubbles: true }));
  }
  async function frames(n) {
    for (let i = 0; i < n; i++) {
      await wait(35);
      const now = performance.now();
      callback(now, { captureTime: now, mediaTime: ++frame / 30, presentedFrames: frame });
    }
  }
  function expect(key, state, text) {
    check(status.dataset.state === state && text.test(status.textContent), `${key}: ${status.dataset.state} ${status.textContent}`);
    result[key] = status.textContent;
  }
  const confirm = () => $('camera-setup-confirm').click();
  pick('analysis-mode', 'shoulder_abduction');
  $('start-button').click();
  for (let i = 0; !callback && i < 100; i++) await wait(50);
  check(callback, `Camera did not start: ${$('app-message').textContent}`);
  await frames(3);
  expect('noConfirmation', 'unavailable', /select.*side/i);
  pick('camera-setup-side', 'left');
  confirm();
  await frames(2);
  expect('initialRecovery', 'checking', /checking/i);
  await frames(1);
  expect('front', 'ready', /front.*anatomical left.*model view agrees.*level checked manually/i);
  check($('camera-setup-side').labels.length === 1 && $('camera-setup-confirm').labels.length === 1, 'Missing native setup input label');
  sample = 'oblique';
  await frames(1);
  expect('oblique', 'adjust', /oblique.*face the lens/i);
  sample = 'front';
  check(!$('camera-setup-confirm').checked, 'An incompatible view must revoke confirmation');
  confirm();
  await frames(3);
  cropped = true;
  await frames(1);
  expect('clipping', 'adjust', /edge.*step back/i);
  cropped = false;
  await frames(2);
  expect('recoverAfterClipping', 'checking', /checking/i);
  await frames(1);
  expect('frontRecovered', 'ready', /front/i);
  pick('analysis-mode', 'shoulder_flexion');
  check(!$('camera-setup-confirm').checked && $('camera-setup-side').value === '', 'Changing motion reused confirmation');
  await frames(1);
  expect('wrongView', 'adjust', /wrong view.*side-on/i);
  sample = 'side';
  pick('camera-setup-side', 'right');
  confirm();
  await frames(1);
  expect('wrongSide', 'adjust', /conflicts with your selection/i);
  pick('camera-setup-side', 'left');
  confirm();
  await frames(3);
  expect('side', 'ready', /side.*anatomical left.*model side agrees/i);
  sample = 'twisted';
  await frames(1);
  expect('sideUncertain', 'unavailable', /side limb uncertain/i);
  sample = 'no-depth';
  await frames(4);
  expect('missingDepthNoConfirmation', 'unavailable', /confirm.*by eye/i);
  confirm();
  await frames(3);
  expect('manual', 'ready', /view checked manually.*side checked manually.*level checked manually/i);
  window.dispatchEvent(new DeviceMotionEvent('devicemotion', { accelerationIncludingGravity: { x: 0, y: 8, z: 6 } }));
  await frames(1);
  expect('pitch', 'adjust', /aim.*straight ahead/i);
  await wait(500);
  expect('stalled', 'unavailable', /no new camera frame/i);
  $('stop-button').click();
  expect('stopped', 'unavailable', /start the camera/i);
  check(!$('camera-setup-confirm').checked, 'Stopping did not clear setup confirmation');
  pick('analysis-mode', 'lunge');
  expect('unsupported', 'unsupported', /no setup check/i);
  pick('analysis-mode', 'shoulder_abduction'); // Fit check must include the visible controls.
  return result;
}

try {
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
  });
  await send('Page.enable');
  await send('Runtime.enable');
  const page = new Promise(resolve => { loaded = resolve; });
  const nav = await send('Page.navigate', { url: 'http://127.0.0.1:4173' });
  assert.ok(!nav.errorText, nav.errorText);
  await Promise.race([page, new Promise((_, reject) => setTimeout(() => reject(new Error('Page load timeout')), 8000).unref())]);
  const run = expression => send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  const result = await run(`(${scenario})()`);
  assert.ok(!result.exceptionDetails, result.exceptionDetails?.exception?.description);
  const fittedWidths = [];
  for (const width of [375, 768, 1440]) {
    await send('Emulation.setDeviceMetricsOverride', { width, height: 900, deviceScaleFactor: 1, mobile: false });
    const fit = await run(`(() => {
      const el = document.getElementById('camera-setup');
      const r = el.getBoundingClientRect();
      const side = document.getElementById('camera-setup-side').getBoundingClientRect();
      const confirm = document.getElementById('camera-setup-confirm').labels[0].getBoundingClientRect();
      return r.width > 0 && r.right <= innerWidth && el.scrollWidth <= el.clientWidth &&
        side.width > 0 && side.right <= r.right && confirm.width > 0 && confirm.right <= r.right;
    })()`);
    assert.equal(fit.result?.value, true, `Setup panel overflow at ${width}px`);
    fittedWidths.push(width);
  }
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ browser: version.Browser, ...result.result.value, fittedWidths, consoleErrors: errors }, null, 2));
} finally {
  ws.close();
  assert.ok((await request(`/json/close/${tab.id}`)).ok);
}

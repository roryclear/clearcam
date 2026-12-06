// Synthetic-only matched runner. No camera access without a verified Chromium fake-device launch.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile, writeFile, mkdtemp } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket, observe } from '../pt09/live-observer.mjs';

const app = 'http://127.0.0.1:4731';
const debug = 'http://127.0.0.1:4732';
const chromeVersion = 'Chrome/158.0.8127.108';
const hashes = {
  avatar: '1d8b0db0c415b096fab1829b270205a7270989376e9b0ab2f50d5963e5938b7c',
  camera: 'aa09643b36b8a41128c752c0b2cfcefdae5d9e043746d01c389f769fef43b635',
  negative: 'd7aa2fdb2bdd31a10eb7576dd3c1009051623b94e12ce1efa44bb040cc37fffb',
};
const [mode, fixtures, negativeFile, root, chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'] = process.argv.slice(2);
assert.ok(['cpu', 'gpu'].includes(mode) && fixtures && root && negativeFile,
  'Usage: node run.mjs cpu|gpu PT09_FIXTURE_DIR NEGATIVE_WEBM OUTPUT_ROOT [CHROME]');
const output = await mkdtemp(join(resolve(root), `${mode}-`));
console.log('Output:', output);
const camera = resolve(fixtures, 'avatar.y4m');

async function checked(path, hash) {
  const data = await readFile(path);
  assert.equal(createHash('sha256').update(data).digest('hex'), hash, `Fixture mismatch: ${path}`);
  return data;
}
async function json(path, method = 'GET') {
  const r = await fetch(debug + path, { method });
  assert.ok(r.ok, `CDP ${path}: ${r.status}`);
  return r.json();
}
const fetchLocal = (url) => fetch(url, { signal: AbortSignal.timeout(1200) });
async function ready(url, child) {
  for (let i = 0; i < 100 && child.exitCode === null; i++) {
    try { if ((await fetchLocal(url)).ok) return; } catch { /* still starting */ }
    await wait(150);
  }
  throw new Error(`Local listener failed to become ready: ${url}`);
}
async function stop(child) {
  if (child.exitCode !== null || child.signalCode !== null) return;
  const exited = new Promise((done) => child.once('exit', done));
  child.kill();
  await Promise.race([exited, wait(5000, undefined, { ref: false }).then(() => { throw new Error('Child failed to stop'); })]);
}
function start(command, args) {
  const child = spawn(command, args, { stdio: 'ignore', windowsHide: true });
  child.on('error', (error) => console.error(error.message));
  return child;
}
async function isolatedTab(url, expression, headed) {
  const target = await json('/json/new?about:blank', 'PUT');
  const socket = await openSocket(target.webSocketDebuggerUrl);
  try {
    if (headed) {
      await socket.send('Page.bringToFront');
      await socket.send('Emulation.setFocusEmulationEnabled', { enabled: true });
    }
    const nav = await socket.send('Page.navigate', { url });
    assert.ok(!nav.errorText, nav.errorText);
    await wait(800);
    const r = await socket.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
    return r.result.value;
  } finally {
    try { await fetchLocal(`${debug}/json/close/${target.id}`); } finally { socket.close(); }
  }
}

async function pairedClip(base64, durationSec, reverseOrder) {
  const { runTrial } = await import('/bench/clip-runner.mjs');
  const { CDN_BASE, MediaPipeRunner } = await import('/src/tracking/mediapipe-runner.mjs');
  const { computeFrameAngles } = await import('/src/biomechanics/frame-angles.mjs');
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const media = document.createElement('video');
  media.muted = true;
  media.preload = 'auto';
  document.body.append(media);
  const url = URL.createObjectURL(new Blob([bytes], { type: 'video/webm' }));
  const staged = { direct: {}, balanced: {} };
  const realPreset = (preset) => preset === 'adaptive' ? 'balanced' : preset;
  // Match the stock PT 09 clip harness: --disable-gpu alone can still select the GPU delegate.
  const loadCpu = async () => {
    const sdk = await import(`${CDN_BASE}/+esm`);
    return { ...sdk, PoseLandmarker: { createFromOptions(files, options) {
      if (options.baseOptions.delegate !== 'CPU') throw new Error('Benchmark pins CPU');
      return sdk.PoseLandmarker.createFromOptions(files, options);
    } } };
  };
  class BenchmarkRunner extends MediaPipeRunner {
    setInferencePreset(preset) { super.setInferencePreset(realPreset(preset)); }
    _getScaledSource(video) {
      const source = super._getScaledSource(video);
      const key = source === video ? `${video.videoWidth}x${video.videoHeight}` : `${source.width}x${source.height}`;
      const counts = staged[this.inferencePreset];
      counts[key] = (counts[key] || 0) + 1;
      return source;
    }
  }
  try {
    await new Promise((done, reject) => {
      media.addEventListener('loadeddata', done, { once: true });
      media.addEventListener('error', () => reject(new Error('Cannot decode fixture')), { once: true });
      media.src = url;
    });
    const width = media.videoWidth, height = media.videoHeight;
    if (width !== 640 || height !== 480 || media.duration !== durationSec) throw new Error('Unexpected clip metadata');
    const { exportData } = await runTrial({ video: media, source: { width, height }, durationSec, sampleFps: 30,
      exerciseId: 'squat', reverseOrder, syncOffsetSec: 0, syncConvention: 'identical source PTS',
      makeRunner: () => new BenchmarkRunner({ preferredModel: 'full', loadVision: loadCpu }) });
    return exportData.passes.map(({ preset: label, model, delegate, frames }) => {
      const preset = realPreset(label);
      return { preset, model, delegate, staged: staged[preset], frames: frames.map((f) => {
        const result = computeFrameAngles({ landmarks: f.landmarks, width, height, threshold: 0.55, mode: 'projected_2d' });
        return [f.id, f.mediaTimeSec, f.inferenceMs, f.analysisMs, Boolean(f.rawLandmarks?.some(Boolean)),
          result.angles.leftKnee ?? null, result.angles.rightKnee ?? null];
      }) };
    });
  } finally {
    media.removeAttribute('src');
    media.load();
    media.remove();
    URL.revokeObjectURL(url);
  }
}

const [avatar, blank] = mode === 'cpu' ? await Promise.all([
  checked(join(fixtures, 'avatar.webm'), hashes.avatar), checked(negativeFile, hashes.negative),
]) : [];
if (mode === 'gpu') await checked(camera, hashes.camera);
await Promise.all([app, debug].map(async (url) => {
  const response = await fetchLocal(url).catch(() => null);
  assert.equal(response, null, `Refusing to use already occupied ${url}`);
}));
const server = start('python', ['-u', 'apps/kinelab-motion/serve.py', '4731']);
let browserProcess;
let browser;
try {
  await ready(app + '/bench/clip-runner.html', server);
  console.log('Loopback clip HTTP:', (await fetchLocal(app + '/bench/clip-runner.html')).status);
  const flags = [
    '--enable-automation', '--disable-extensions', '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
    '--autoplay-policy=no-user-gesture-required', '--window-size=1440,900', '--remote-debugging-address=127.0.0.1',
    '--remote-debugging-port=4732', `--user-data-dir=${join(output, 'profile')}`,
    ...(mode === 'cpu' ? ['--headless=new', '--disable-gpu'] : [
      '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-background-timer-throttling',
      '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${camera}`,
    ]),
  ];
  browserProcess = start(chrome, [...flags, app + '/bench/clip-runner.html']);
  await ready(debug + '/json/version', browserProcess);
  const version = await json('/json/version');
  assert.equal(version.Browser, chromeVersion);
  assert.equal(version['User-Agent'].includes('HeadlessChrome'), mode === 'cpu');
  browser = await openSocket(version.webSocketDebuggerUrl);
  const { arguments: args } = await browser.send('Browser.getBrowserCommandLine');
  // Cleanup ownership, even if the port was claimed concurrently by another process.
  if (!args.includes(flags.find((f) => f.startsWith('--user-data-dir=')))) {
    browser.close();
    browser = null;
    throw new Error('CDP instance not owned by this run');
  }
  if (mode === 'gpu') {
    for (const flag of flags.slice(-3)) assert.ok(args.includes(flag), 'Fake-camera launch not confirmed');
    await checked(camera, hashes.camera);
  } else {
    assert.ok(args.includes('--disable-gpu'));
  }
  const { gpu } = await browser.send('SystemInfo.getInfo');
  const evidence = { version: version.Browser, v8: version['V8-Version'], glRenderer: gpu.auxAttributes?.glRenderer ?? null,
    input: mode === 'cpu' ? { avatar: hashes.avatar, negative: hashes.negative } : { camera: hashes.camera }, cases: [] };
  const save = () => writeFile(join(output, 'raw.json'), JSON.stringify(evidence) + '\n');
  if (mode === 'cpu') {
    const pair = (bytes, duration, aFirst) => isolatedTab(app + '/bench/clip-runner.html',
      `(${pairedClip})(${JSON.stringify(bytes.toString('base64'))}, ${duration}, ${aFirst})`, false);
    const warmup = await pair(avatar, 6, true);
    assert.deepEqual(warmup.map(({ preset, model, delegate, frames }) => [preset, model, delegate, frames.length]),
      [['direct', 'full', 'CPU', 180], ['balanced', 'full', 'CPU', 180]]);
    console.log('CPU warmup complete');
    for (const [i, aFirst] of [true, false, true, false].entries()) {
      evidence.cases.push(await pair(avatar, 6, aFirst));
      await save();
      console.log(`CPU pair ${i + 1} complete`);
    }
    evidence.negative = await pair(blank, 2, true);
    await save();
    console.log('CPU negative pair complete');
  } else {
    for (const [i, preset] of ['direct', 'balanced', 'balanced', 'direct', 'direct', 'balanced', 'balanced', 'direct'].entries()) {
      const row = await isolatedTab(`${app}/?input=${preset}`, `(${observe})(4000, 10000, true)`, true);
      assert.deepEqual(row.runtime, { model: 'full', delegate: 'GPU', preset });
      evidence.cases.push(row);
      await save();
      console.log(`GPU window ${i + 1}: ${preset} (${row.inference.length} calls; stop verified = ${row.teardown})`);
    }
  }
} finally {
  try {
    if (browser) {
      try { await browser.send('Browser.close'); } finally { browser.close(); }
    }
  } finally {
    try { if (browserProcess) await stop(browserProcess); } finally { await stop(server); }
  }
}
for (const url of [app, debug]) {
  const response = await fetchLocal(url).catch(() => null);
  assert.equal(response, null, 'Loopback listener still open after teardown');
}
console.log('Both loopback listeners closed.');

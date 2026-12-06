// PT 28 evidence only. Run from repo root; requires Node, Python, curl and installed Chrome.
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket } from '../pt09/live-observer.mjs';
import { summarySessions } from '../../../../tests/fixtures/session-summaries.mjs';

const [scratch, ...flags] = process.argv.slice(2);
assert.ok(scratch && (await stat(scratch)).isDirectory(), 'Pass an existing native scratch directory outside Git');
assert.ok(flags.every(flag => flag === '--paced'), 'Only optional flag: --paced');
const paced = flags.includes('--paced');
const out = await mkdtemp(join(scratch, 'pt28-rehearsal-'));
const profile = join(out, 'profile');
const folder = fileURLToPath(new URL('.', import.meta.url));
const origin = 'http://localhost:4173';
const debug = 'http://127.0.0.1:4732';
const chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const images = ['success.webp', 'withheld.webp', 'summary.webp', 'gap.webp'];
const viewport = { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false };
const egressBlock = ['https://*', 'wss://*', 'ws://*'];
const steps = [];
const revision = spawnSync('C:/Program Files/Git/cmd/git.exe', ['rev-parse', 'HEAD'], { encoding: 'utf8' });
assert.equal(revision.status, 0, String(revision.error ?? revision.stderr));
const run = { startedUTC: new Date().toISOString(), appCommit: revision.stdout.trim(),
  origin, browserMode: 'headed; disposable unsigned-in profile', viewport, paced, steps, pageChecks: {} };
let server, browser, socket, start;
let running = false;
const up = url => fetch(url, { signal: AbortSignal.timeout(750) }).then(async response => {
  await response.arrayBuffer();
  return response.ok;
}, () => false);
const until = async (fn, name) => {
  for (let i = 0; i < 60; i++) { if (await fn()) return; await wait(100); }
  throw new Error(`Timed out: ${name}`);
};
const curl = () => spawnSync(join(process.env.SystemRoot, 'System32', 'curl.exe'),
  ['-fsS', '-o', 'NUL', '-w', '%{http_code}', `${origin}/`], { encoding: 'utf8', timeout: 5000 });
function open(bin, args, options) {
  const child = spawn(bin, args, options);
  child.on('error', error => { console.error(error.message); });
  return child;
}
const send = (method, params = {}) => socket.send(method, params);
async function evaluate(expression) {
  const response = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (response.exceptionDetails) throw new Error(response.exceptionDetails.exception?.description ?? response.exceptionDetails.text);
  return response.result.value;
}
const ready = url => until(() => evaluate(`document.readyState === 'complete' && location.href === ${JSON.stringify(url)}`), url);
const click = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
const text = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).innerText.trim()`);
const change = (selector, value, event = 'change') => evaluate(`(() => {
  const target = document.querySelector(${JSON.stringify(selector)});
  target.value = ${JSON.stringify(value)};
  target.dispatchEvent(new Event(${JSON.stringify(event)}, { bubbles: true }));
})()`);
const screenshot = async (name, selector) => {
  await evaluate(`document.querySelector(${JSON.stringify(selector)}).scrollIntoView({ block: 'start', behavior: 'instant' })`);
  await wait(120);
  const { data } = await send('Page.captureScreenshot', { format: 'webp', quality: 85, captureBeyondViewport: false });
  await writeFile(join(out, name), Buffer.from(data, 'base64'));
};
const sinceStart = () => Math.round(performance.now() - start);
async function beat(name, targetSec, doStep) {
  if (paced) await wait(Math.max(0, targetSec * 1000 - sinceStart()));
  const elapsedStartMs = sinceStart();
  const result = await doStep();
  steps.push({ name, targetSec, elapsedStartMs, elapsedEndMs: sinceStart(), ...result });
  console.log(`${name}: ${elapsedStartMs}–${sinceStart()} ms`);
}
async function stopServer() {
  if (server?.exitCode === null && server.signalCode === null) server.kill();
  if (running) {
    await until(async () => !(await up(`${origin}/`)), 'loopback server stopped');
    await until(async () => server.exitCode !== null || server.signalCode !== null, 'server child exited');
    run.server.stop = { exitCode: server.exitCode, signal: server.signalCode };
  }
  running = false;
}
async function inspectPage() {
  return evaluate(`({ cameraCalls: window.pt28.cameraCalls, errors: window.pt28.errors,
    externalResources: performance.getEntriesByType('resource').map(e => new URL(e.name))
      .filter(u => /^(https?|wss?):$/.test(u.protocol) && u.origin !== location.origin).map(u => u.origin) })`);
}
async function recordClean(name) {
  run.pageChecks[name] = await inspectPage();
  assert.deepEqual(run.pageChecks[name], { cameraCalls: 0, errors: [], externalResources: [] });
}

try {
  assert.equal(await up(`${origin}/`), false, 'Port 4173 already serving');
  assert.equal(await up(`${debug}/json/version`), false, 'CDP port 4732 already serving');
  assert.equal(await up('http://127.0.0.1:1/'), false, 'Deny proxy must be a closed port');
  server = open('python', ['apps/kinelab-motion/serve.py', '4173'], { stdio: 'ignore', windowsHide: true });
  await until(() => up(`${origin}/`), 'Python serve.py 4173');
  running = true;
  const online = curl();
  assert.equal(online.status, 0, online.stderr);
  assert.equal(online.stdout, '200');
  run.server = { command: 'python apps/kinelab-motion/serve.py 4173', curlExit: online.status, http: online.stdout };
  browser = open(chrome, ['--no-first-run', '--disable-background-networking', '--disable-sync',
    '--proxy-server=http://127.0.0.1:1', '--proxy-bypass-list=localhost:4173',
    '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1',
    '--remote-debugging-port=4732', `--user-data-dir=${profile}`, '--window-size=1460,1040', 'about:blank'], { stdio: 'ignore' });
  await until(() => up(`${debug}/json/version`), 'Chrome CDP');
  run.browser = (await (await fetch(`${debug}/json/version`)).json()).Browser;
  const [page] = await (await fetch(`${debug}/json/list`)).json();
  socket = await openSocket(page.webSocketDebuggerUrl);
  for (const name of ['camera', 'microphone']) {
    await send('Browser.setPermission', { permission: { name }, setting: 'denied', origin });
  }
  await send('Emulation.setDeviceMetricsOverride', viewport);
  await send('Network.enable');
  await send('Network.setBlockedURLs', { urls: egressBlock });
  await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.pt28 = { cameraCalls: 0, errors: [], chartRuns: [] };
    addEventListener('error', e => { if (e.message) pt28.errors.push(e.message); });
    addEventListener('unhandledrejection', e => pt28.errors.push(String(e.reason)));
    if (navigator.mediaDevices) navigator.mediaDevices.getUserMedia = () => {
      pt28.cameraCalls++; return Promise.reject(new DOMException('No rehearsal camera', 'NotAllowedError'));
    };
    const ctx = CanvasRenderingContext2D.prototype;
    const { beginPath, moveTo, lineTo, stroke } = ctx;
    ctx.beginPath = function (...args) { this.pt28Points = []; return beginPath.apply(this, args); };
    ctx.moveTo = function (...args) { this.pt28Points?.push(['start', args[0]]); return moveTo.apply(this, args); };
    ctx.lineTo = function (...args) { this.pt28Points?.push(['line', args[0]]); return lineTo.apply(this, args); };
    ctx.stroke = function (...args) {
      if (this.canvas.id === 'analytics-chart' && this.strokeStyle === '#81fbe0') pt28.chartRuns = this.pt28Points;
      return stroke.apply(this, args);
    };
  ` });
  await send('Page.navigate', { url: `${origin}/` });
  await ready(`${origin}/`);
  run.permissions = await evaluate(`Promise.all(['camera', 'microphone'].map(async name => [name, (await navigator.permissions.query({ name })).state]))`);
  assert.deepEqual(run.permissions, [['camera', 'denied'], ['microphone', 'denied']]);
  assert.equal(await evaluate(`!document.querySelector('#camera-video').srcObject && document.querySelector('#stop-button').disabled`), true);
  await recordClean('studioBeforeProbe');
  run.egressProbe = await evaluate(`(async () => {
    const url = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/pt28-egress-probe';
    try { await fetch(url, { mode: 'no-cors', cache: 'no-store' }); return 'unexpected response'; }
    catch (error) { return error.name; }
  })()`);
  assert.equal(run.egressProbe, 'TypeError');
  assert.equal(await evaluate(`(navigator.mediaDevices !== undefined)`), true);
  const fixture = summarySessions().partial;
  const { videoBlob, privateNote, ...telemetry } = fixture;
  assert.equal(await evaluate(`(async () => {
    const { defaultSessionStorage: store } = await import('/src/sessions/session-storage.mjs');
    if (store.getIndex().length) throw new Error('Expected empty demo profile');
    return store.saveSession(${JSON.stringify(telemetry)});
  })()`), true);

  start = performance.now();
  await beat('Open the camera-free shoulder lesson', 0, async () => {
    await click('#open-shoulder-rom');
    await ready(`${origin}/teaching/shoulder-rom.html`);
    await until(() => evaluate(`document.querySelector('#rom-result').innerText.includes('95°')`), 'shoulder lesson ready');
    return { heading: await text('h1'), setup: await text('#setup-heading') };
  });
  await beat('Observe rest, peak and return', 45, async () => {
    const phases = [];
    for (const [index, phase] of [[0, 'Rest'], [4, 'Peak'], [9, 'Return'], [4, 'Peak']]) {
      await change('#rom-frame', index, 'input');
      const caption = await text('#rom-frame-label');
      assert.ok(caption.startsWith(phase));
      phases.push(caption);
    }
    await click('#rom-mirror');
    assert.match(await text('#rom-result'), /Anatomical left/);
    await click('#rom-mirror');
    const result = await text('#rom-result');
    assert.match(result, /Rest elevation\s+10°\s+Peak elevation\s+105°\s+Rest-to-peak excursion\s+95°/);
    await screenshot('success.webp', '#replay-heading');
    return { phases, result };
  });
  await beat('Withhold the cropped peak', 105, async () => {
    await change('#rom-example', 'crop');
    const gap = await text('#rom-frame-label');
    const result = await text('#rom-result');
    assert.match(gap, /Gap: elbow out of frame/);
    assert.match(result, /ROM withheld.*out of frame/);
    assert.doesNotMatch(result, /\d+°/);
    assert.match(await text('#rom-comparison'), /Comparison withheld/);
    await screenshot('withheld.webp', '#replay-heading');
    await change('#rom-frame', 5, 'input');
    assert.match(await text('#rom-result'), /ROM withheld/);
    await change('#rom-example', 'side');
    const unsupported = await text('#rom-result');
    assert.match(unsupported, /side view does not qualify/);
    await recordClean('shoulderLesson');
    return { gap, result, unsupported };
  });
  await beat('Replay separate authored squat telemetry', 155, async () => {
    await click('a[href="../"]');
    await ready(`${origin}/`);
    await click('#open-recordings');
    await change('#session-select-top', fixture.id);
    await until(() => evaluate(`!document.querySelector('#replay-no-video').hidden`), 'telemetry replay');
    assert.equal(await evaluate(`document.querySelector('#session-comparison').hidden && !document.querySelector('#replay-video').getAttribute('src')`), true);
    await click('#play-pause-btn');
    await until(() => evaluate(`Number(document.querySelector('#timeline-scrubber').value) >= 2`), 'playback advances');
    await click('#play-pause-btn');
    await change('#timeline-scrubber', 26, 'input');
    const timeline = await text('#timeline-time');
    assert.equal(timeline, '2.6s / 4.1s [f:26]');
    const chartRuns = await evaluate(`pt28.chartRuns`);
    const expected = [0, 2700].map(ms => 39 + ms / fixture.durationMs * (900 - 28 - 39));
    const starts = chartRuns.filter(([kind]) => kind === 'start').map(([, x]) => x);
    assert.deepEqual(starts, expected);
    assert.ok(!chartRuns.some(([, x]) => x === 39 + 2600 / fixture.durationMs * (900 - 28 - 39)));
    await screenshot('gap.webp', '.timeline-controls');
    await click('#session-summary-limits-toggle');
    assert.equal(await evaluate(`document.querySelector('#session-summary-limits').open`), true);
    const summary = await text('#session-summary');
    for (const item of [/41 of 42/, /1 of 2 recorded counter steps/, /1\.400 s/, /75\.0°/, /not a diagnosis/, /not time covered or an accuracy score/]) assert.match(summary, item);
    await screenshot('summary.webp', '#session-summary');
    await recordClean('studioReplay');
    return { timeline, separateChartRuns: starts.length, skippedAngleAtMs: 2600, summary };
  });
  await beat('Delete the synthetic session and reload', 225, async () => {
    await click('#delete-session-btn');
    await until(() => evaluate(`document.querySelector('#session-summary').hidden && document.querySelector('#export-json-btn').disabled && document.querySelector('#session-select-top').length === 1`), 'delete clears replay');
    await send('Page.reload', { ignoreCache: true });
    await ready(`${origin}/`);
    await click('#open-recordings');
    const remaining = await evaluate(`(async () => {
      const { defaultSessionStorage: store } = await import('/src/sessions/session-storage.mjs');
      return { indexCount: store.getIndex().length, fixturePresent: store.getSession(${JSON.stringify(fixture.id)}) !== null,
        selectorOptions: document.querySelector('#session-select-top').length,
        summaryHidden: document.querySelector('#session-summary').hidden };
    })()`);
    assert.deepEqual(remaining, { indexCount: 0, fixturePresent: false, selectorOptions: 1, summaryHidden: true });
    await recordClean('studioAfterDeletionReload');
    return remaining;
  });
  await beat('Switch to static fallback with server stopped', 250, async () => {
    await stopServer();
    const down = curl();
    assert.equal(down.status, 7, down.stderr);
    assert.equal(down.stdout, '000');
    await send('Network.emulateNetworkConditions', { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 });
    const fallback = pathToFileURL(join(folder, 'offline', 'index.html')).href;
    await send('Page.navigate', { url: fallback });
    await ready(fallback);
    assert.equal(await text('h1'), 'ClearCam PT · Camera-free backup');
    await until(() => evaluate(`Array.from(document.images).every(img => img.complete)`), 'static images settled');
    const visuals = await evaluate(`Array.from(document.images, i => ({ file: i.getAttribute('src'), width: i.naturalWidth, height: i.naturalHeight }))`);
    assert.deepEqual(visuals.map(v => v.file).sort(), images.toSorted());
    assert.ok(visuals.every(v => v.width === 1440 && v.height === 900), JSON.stringify(visuals));
    assert.equal(await evaluate('navigator.onLine'), false);
    assert.equal(await evaluate('document.scripts.length'), 0);
    for (const [id, word] of [['movement', '95°'], ['uncertainty', 'ROM withheld'], ['replay', '41 of 42'], ['cleanup', 'does not delete']]) {
      await click(`nav a[href="#${id}"]`);
      assert.equal(await evaluate('location.hash'), `#${id}`);
      assert.ok((await text(`#${id}`)).includes(word));
    }
    await recordClean('standaloneBackup');
    const imageSha256 = {};
    for (const image of images) imageSha256[image] = createHash('sha256').update(await readFile(join(folder, 'offline', image))).digest('hex');
    return { curlExit: down.status, http: down.stdout, origin: 'file://', navigatorOnline: false, visuals, imageSha256, cameraCalls: 0, externalResources: [] };
  });
  await beat('End on the observability question', 300, async () => ({ display: 'offline backup', cameraUsed: false }));
  run.outcome = 'passed';
} catch (error) {
  run.outcome = 'failed';
  run.error = error.message;
  throw error;
} finally {
  try {
    await stopServer();
    if (socket && browser?.exitCode === null) await send('Browser.close').catch(() => {});
    socket?.close();
    if (browser?.exitCode === null) await until(async () => browser.exitCode !== null || browser.signalCode !== null, 'Chrome closed');
    if (browser) await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
    run.profileRemoved = Boolean(browser);
    assert.equal(await up(`${debug}/json/version`), false, 'CDP listener closed');
    run.cdpListenerClosed = true;
  } catch (error) {
    run.outcome = 'failed';
    run.teardownError = error.message;
    throw error;
  } finally {
    if (browser?.exitCode === null) browser.kill();
    await writeFile(join(out, 'rehearsal.json'), `${JSON.stringify(run, null, 2)}\n`);
    console.log(join(out, 'rehearsal.json'));
  }
}

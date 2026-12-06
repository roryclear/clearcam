// Local, camera-free Chrome smoke test. Run from repo root with a real scratch path.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { join, resolve } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket } from '../pt09/live-observer.mjs';

const [scratch, chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'] = process.argv.slice(2);
assert.ok(scratch, 'Pass an existing scratch directory as the first argument.');
const output = await mkdtemp(join(resolve(scratch), 'pt20-browser-'));
const app = 'http://127.0.0.1:4731';
const debug = 'http://127.0.0.1:4732';
const request = url => new Promise((resolveRequest, reject) => {
  const req = get(url, response => {
    let body = '';
    response.setEncoding('utf8');
    response.on('data', chunk => { body += chunk; });
    response.on('error', reject);
    response.on('end', () => resolveRequest({ status: response.statusCode, body }));
  });
  req.on('error', reject);
  req.setTimeout(1000, () => req.destroy(new Error('Loopback request timed out')));
});
async function reachable(url) {
  try { return (await request(url)).status === 200; } catch { return false; }
}
async function start(command, args, url) {
  const child = spawn(command, args, { stdio: 'ignore', windowsHide: true });
  children.push(child);
  let failure;
  child.on('error', error => { failure = error; });
  for (let i = 0; i < 80 && !failure && child.exitCode === null; i++) {
    if (await reachable(url)) return child;
    await wait(100);
  }
  throw failure ?? new Error(`Local listener not ready: ${url}`);
}
async function stop(child) {
  if (!child.pid || child.exitCode !== null || child.signalCode !== null) return;
  const exited = new Promise(done => child.once('exit', done));
  child.kill();
  await Promise.race([exited, wait(5000, null, { ref: false }).then(() => { throw new Error('Child did not stop'); })]);
}

assert.equal(await reachable(app), false, 'Port 4731 already in use');
assert.equal(await reachable(debug), false, 'Port 4732 already in use');
const children = [];
let socket;
try {
  await start('python', ['-u', 'apps/kinelab-motion/serve.py', '4731'], app);
  await start(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking', '--disable-sync',
    '--remote-debugging-port=4732', `--user-data-dir=${join(output, 'profile')}`, 'about:blank'], debug + '/json/version');
  const version = JSON.parse((await request(debug + '/json/version')).body);
  const [page] = JSON.parse((await request(debug + '/json/list')).body);
  socket = await openSocket(page.webSocketDebuggerUrl);
  const evaluate = async expression => {
    const result = await socket.send('Runtime.evaluate', { expression, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  };
  const until = async expression => {
    for (let i = 0; i < 80; i++) {
      if (await evaluate(expression)) return;
      await wait(100);
    }
    throw new Error(`Browser condition not met: ${expression}`);
  };
  const $ = selector => `document.querySelector(${JSON.stringify(selector)})`;
  const text = selector => evaluate(`${$(selector)}.innerText`);
  await socket.send('Page.enable');
  await socket.send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.smoke = {cameraRequests: 0, errors: []};
    if (navigator.mediaDevices) navigator.mediaDevices.getUserMedia = () => {
      window.smoke.cameraRequests++; throw new Error('Camera is forbidden in this test');
    };
    window.addEventListener('error', e => window.smoke.errors.push(e.message || e.target.src));
    window.addEventListener('unhandledrejection', e => window.smoke.errors.push(String(e.reason)));
  ` });
  await socket.send('Emulation.setDeviceMetricsOverride', { width: 1150, height: 840, deviceScaleFactor: 1, mobile: false });
  await socket.send('Page.navigate', { url: app });
  await until(`location.origin === ${JSON.stringify(app)} && document.readyState === 'complete'`);
  assert.equal(await evaluate(`Boolean(${$('#open-shoulder-rom')})`), true, 'Studio has a camera-free teaching link');
  await evaluate(`${$('#open-shoulder-rom')}.click()`);
  await until(`location.pathname.endsWith('/teaching/shoulder-rom.html') && document.readyState === 'complete'`);
  assert.match(await text('h1'), /Shoulder abduction/);
  assert.match(await text('#rom-result'), /10°.*105°.*95°/s);
  assert.match(await text('#rom-comparison'), /Left.*95°.*Right.*70°/s);
  const frame = () => text('#rom-frame-label');
  assert.match(await frame(), /Peak/);
  const x = await evaluate(`${$('#rom-rays line')}.getAttribute('x2')`);
  await evaluate(`${$('#rom-mirror')}.click()`);
  assert.notEqual(await evaluate(`${$('#rom-rays line')}.getAttribute('x2')`), x);
  assert.match(await text('#rom-result'), /Anatomical left.*95°/s);
  const set = (id, value, event) => evaluate(`{
    const control = ${$(id)};
    control.value = ${JSON.stringify(value)};
    control.dispatchEvent(new Event(${JSON.stringify(event)}, { bubbles: true }));
  }`);
  await set('#rom-frame', '0', 'input');
  assert.match(await frame(), /Rest/);
  await set('#rom-frame', '9', 'input');
  assert.match(await frame(), /Return/);

  for (const [example, reason] of [
    ['crop', /elbow.*out of frame/i], ['truncated', /return.*not observed/i],
    ['plane', /moved out of the frontal plane/i], ['side', /frontal view.*not verified/i],
    ['seated', /seated.*unverified/i], ['supine', /supine.*deferred/i],
  ]) {
    await set('#rom-example', example, 'change');
    assert.match(await text('#rom-result'), reason);
    assert.doesNotMatch(await text('#rom-result'), /°/);
    assert.doesNotMatch(await text('#rom-comparison'), /°/);
    assert.equal(await evaluate(`${$('#rom-rays')}.childElementCount`), 0);
    if (example === 'crop') {
      assert.match(await frame(), /Gap/);
      await set('#rom-frame', '5', 'input');
      assert.doesNotMatch(await text('#rom-result'), /°/, 'later frame cannot retroactively fill a gap');
    }
  }
  await set('#rom-example', 'trunk', 'change');
  assert.match(await text('#rom-trunk'), /trunk tilt changed/i);
  assert.doesNotMatch(await text('#rom-comparison'), /°/);
  await set('#rom-example', 'right', 'change');
  assert.match(await text('#rom-result'), /Anatomical right.*70°/s);

  await socket.send('Emulation.setDeviceMetricsOverride', { width: 375, height: 740, deviceScaleFactor: 1, mobile: true });
  assert.equal(await evaluate('document.documentElement.scrollWidth <= innerWidth && innerWidth === 375'), true);
  assert.deepEqual(await evaluate('window.smoke'), { cameraRequests: 0, errors: [] });
  const origins = await evaluate('Array.from(new Set(performance.getEntriesByType("resource").map(e => new URL(e.name).origin)))');
  assert.deepEqual(origins, [app]);
  await socket.send('Emulation.setDeviceMetricsOverride', { width: 1150, height: 840, deviceScaleFactor: 1, mobile: false });
  const shot = await socket.send('Page.captureScreenshot', { format: 'png' });
  await writeFile(join(output, 'shoulder-rom.png'), Buffer.from(shot.data, 'base64'));
  console.log(JSON.stringify({ browser: version.Browser, scope: 'synthetic only', origins, cameraRequests: 0,
    checked: ['studio link', 'pair', 'mirror', 'rest', 'return', 'crop gap', 'truncation', 'plane', 'side view',
      'seated', 'supine', 'separate trunk cue', 'right side', '375px layout'], output }, null, 2));
} finally {
  socket?.close();
  for (const child of children.reverse()) await stop(child);
  assert.equal(await reachable(app), false);
  assert.equal(await reachable(debug), false);
  console.log('Both loopback listeners closed.');
}

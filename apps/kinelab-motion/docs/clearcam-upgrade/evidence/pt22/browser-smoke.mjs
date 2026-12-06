// Real loopback Chrome smoke; no camera, third-party dependency or participant data.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, stat, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket } from '../pt09/live-observer.mjs';

const [scratch, chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'] = process.argv.slice(2);
assert.ok(scratch && (await stat(scratch)).isDirectory(), 'Pass an existing local scratch directory');
const out = await mkdtemp(join(scratch, 'pt22-browser-'));
const app = 'http://127.0.0.1:4741';
const tools = 'http://127.0.0.1:4732'; // PT 09's CDP client pins this loopback origin.
const request = url => new Promise((resolve, reject) => {
  const req = get(url, response => {
    let body = '';
    response.setEncoding('utf8');
    response.on('data', chunk => { body += chunk; });
    response.on('error', reject);
    response.on('end', () => resolve({ ok: response.statusCode === 200, json: () => JSON.parse(body) }));
  });
  req.on('error', reject);
  req.setTimeout(1000, () => req.destroy(new Error('Loopback request timed out')));
});
const reachable = url => request(url).then(res => res.ok, () => false);
const children = [];
async function start(command, args, url) {
  assert.equal(await reachable(url), false, `Already listening: ${url}`);
  const child = spawn(command, args, { stdio: 'ignore', windowsHide: true });
  children.push(child);
  let error;
  child.on('error', e => { error = e; });
  for (let i = 0; i < 80 && !error && child.exitCode === null; i++) {
    if (await reachable(url)) return;
    await wait(100);
  }
  throw error ?? new Error(`Not ready: ${url}`);
}
let socket;
try {
  await start('python', ['-u', 'apps/kinelab-motion/serve.py', '4741'], app);
  await start(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking', '--disable-sync',
    '--remote-debugging-port=4732', `--user-data-dir=${join(out, 'profile')}`, 'about:blank'], `${tools}/json/version`);
  const { Browser: browser } = await (await request(`${tools}/json/version`)).json();
  const [page] = await (await request(`${tools}/json/list`)).json();
  socket = await openSocket(page.webSocketDebuggerUrl);
  const evaluate = async expression => {
    const res = await socket.send('Runtime.evaluate', { expression, returnByValue: true });
    if (res.exceptionDetails) throw new Error(res.exceptionDetails.exception?.description ?? res.exceptionDetails.text);
    return res.result.value;
  };
  const until = async expression => {
    for (let i = 0; i < 80; i++) {
      if (await evaluate(expression)) return;
      await wait(100);
    }
    throw new Error(`Browser condition not met: ${expression}`);
  };
  const $ = id => `document.getElementById(${JSON.stringify(id)})`;
  const text = id => evaluate(`${$(id)}.innerText`);
  const set = (id, value, event) => evaluate(`{ ${$(id)}.value = ${JSON.stringify(String(value))};
    ${$(id)}.dispatchEvent(new Event(${JSON.stringify(event)}, {bubbles: true})); }`);
  const pick = value => set('balance-example', value, 'change');
  const scrub = value => set('balance-frame', value, 'input');
  const size = (width, height) => socket.send('Emulation.setDeviceMetricsOverride', {
    width, height, deviceScaleFactor: 1, mobile: width < 768,
  });
  await socket.send('Page.enable');
  await socket.send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.smoke = { cameraRequests: 0, errors: [] };
    navigator.mediaDevices.getUserMedia = () => { window.smoke.cameraRequests++; throw new Error('Camera forbidden'); };
    window.addEventListener('error', e => window.smoke.errors.push(e.message || e.target.src), true);
    window.addEventListener('unhandledrejection', e => window.smoke.errors.push(String(e.reason)));
  ` });
  await size(1440, 880);
  await socket.send('Page.navigate', { url: `${app}/` });
  await until(`location.origin === ${JSON.stringify(app)} && document.readyState === 'complete'`);
  await set('analysis-mode', 'single_leg_balance', 'change');
  assert.equal(await text('rep-count'), '—', 'No live hold time on exercise selection');
  assert.match(await text('squat-feedback'), /live.*timing.*unavailable/i);
  await evaluate(`${$('reset-reps')}.click()`);
  assert.equal(await text('rep-count'), '—');
  assert.equal(await text('dynamic-telemetry'), '');
  assert.deepEqual(await evaluate('window.smoke'), { cameraRequests: 0, errors: [] });
  assert.ok(await evaluate(`Boolean(${$('open-balance')})`), 'Studio links to the stance lesson');
  await evaluate(`${$('open-balance')}.click()`);
  await until(`location.pathname === '/teaching/balance.html' && document.readyState === 'complete'`);
  assert.match(await text('balance-setup'), /fixed.*level.*front.*feet.*floor.*hands.*support/is);
  await evaluate(`${$('balance-frame')}.focus()`);
  await socket.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39 });
  await socket.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39 });
  assert.match(await text('balance-status'), /lift.*right/i);
  await scrub(32);
  assert.match(await text('balance-status'), /foot return.*ends/is);
  for (const [trace, pattern] of [['occlusion', /obscured/], ['hidden-support', /cannot be seen/],
    ['support-touch', /touch/], ['tilt', /tilt/], ['wrong-view', /front view/], ['reset', /reset/]]) {
    await pick(trace);
    await scrub(3);
    assert.match(await text('balance-status'), pattern);
    assert.match(await text('balance-interval'), /no.*interval/i);
    await scrub(4);
    assert.match(await text('balance-status'), /new two-foot start/i);
    await scrub(7);
    assert.match(await text('balance-interval'), /extends/i);
  }
  assert.match(await text('balance-limits'), /not.*contact.*balance score.*fall risk.*safety/is);
  for (const [width, height] of [[375, 740], [768, 820], [1440, 880]]) {
    await size(width, height);
    assert.equal(await evaluate(`innerWidth === ${width} && document.documentElement.scrollWidth <= innerWidth`), true);
  }
  assert.deepEqual(await evaluate('window.smoke'), { cameraRequests: 0, errors: [] });
  const origins = await evaluate('Array.from(new Set(performance.getEntriesByType("resource").map(e => new URL(e.name).origin)))');
  assert.deepEqual(origins, [app]);
  await pick('occlusion');
  await scrub(3);
  const shot = await socket.send('Page.captureScreenshot', { format: 'png' });
  await writeFile(join(out, 'balance.png'), Buffer.from(shot.data, 'base64'));
  console.log(JSON.stringify({ browser, out, origins, cameraRequests: 0, pageErrors: 0,
    checked: ['live timing hidden on switch/reset', 'studio link', 'keyboard scrub', 'visible return', 'occlusion',
      'hidden/visible support', 'tilt', 'wrong view', 'reset', 'fresh start', '375/768/1440px reflow'] }, null, 2));
} finally {
  socket?.close();
  for (const child of children.reverse()) {
    if (!child.pid || child.exitCode !== null || child.signalCode !== null) continue;
    const exited = new Promise(resolve => child.once('exit', resolve));
    child.kill();
    await Promise.race([exited, wait(5000, null, { ref: false }).then(() => { throw new Error('Child did not stop'); })]);
  }
  assert.equal(await reachable(app), false);
  assert.equal(await reachable(`${tools}/json/version`), false);
  console.log('Both loopback listeners closed.');
}

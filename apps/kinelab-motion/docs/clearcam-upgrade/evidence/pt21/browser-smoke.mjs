// Local Chrome; no camera, human media or third-party dependencies.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, stat, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket } from '../pt09/live-observer.mjs';

const [scratch, chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'] = process.argv.slice(2);
assert.ok(scratch && (await stat(scratch)).isDirectory(), 'Pass the existing Hermes scratch directory.');
const output = await mkdtemp(join(scratch, 'pt21-browser-'));
const app = 'http://127.0.0.1:4731';
const devtools = 'http://127.0.0.1:4732';
const versionUrl = `${devtools}/json/version`;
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
assert.equal(await reachable(app), false);
assert.equal(await reachable(versionUrl), false);
const children = [];
async function start(command, args, url) {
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
  await start('python', ['-u', 'apps/kinelab-motion/serve.py', new URL(app).port], app);
  await start(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking', '--disable-sync',
    `--remote-debugging-port=${new URL(devtools).port}`, `--user-data-dir=${join(output, 'profile')}`, 'about:blank'], versionUrl);
  const { Browser: browser } = await (await request(versionUrl)).json();
  const [page] = await (await request(`${devtools}/json/list`)).json();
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
  const pick = value => set('chair-example', value, 'change');
  const scrub = value => set('chair-frame', value, 'input');
  const size = (width, height) => socket.send('Emulation.setDeviceMetricsOverride', {
    width, height, deviceScaleFactor: 1, mobile: width < 768,
  });
  await socket.send('Page.enable');
  await socket.send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.smoke = {cameraRequests: 0, errors: []};
    if (navigator.mediaDevices) navigator.mediaDevices.getUserMedia = () => {
      window.smoke.cameraRequests++; throw new Error('Camera forbidden in this test');
    };
    window.addEventListener('error', e => window.smoke.errors.push(e.message || e.target.src), true);
    window.addEventListener('unhandledrejection', e => window.smoke.errors.push(String(e.reason)));
  ` });
  await size(1440, 880);
  await socket.send('Page.navigate', { url: `${app}/` });
  await until(`location.origin === ${JSON.stringify(app)} && document.readyState === 'complete'`);
  assert.equal(await evaluate(`Boolean(${$('open-chair-rise')})`), true, 'Studio links to the camera-free chair-rise lesson');
  await evaluate(`${$('open-chair-rise')}.click()`);
  await until(`location.pathname === '/teaching/sit-to-stand.html' && document.readyState === 'complete'`);
  assert.match(await text('chair-setup'), /armless chair.*fixed.*level.*head.*feet.*seated.*standing/s);
  assert.match(await text('chair-setup'), /anatomical left/i);
  await scrub(3);
  await evaluate(`${$('chair-frame')}.focus()`);
  await socket.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39 });
  await socket.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39 });
  assert.match(await text('chair-frame-label'), /Frame 5 of 30/);
  assert.match(await text('chair-status'), /rising/i);
  for (const [frame, count, phase] of [[3, 0, /seated start confirmed/i], [4, 0, /rising/i], [9, 0, /upright.*confirmed/i],
    [12, 0, /lowering/i], [15, 1, /cycle counted/i], [29, 2, /cycle counted/i]]) {
    await scrub(frame);
    assert.equal(await text('chair-count'), String(count));
    assert.match(await text('chair-status'), phase);
    if (!count) assert.match(await text('chair-timing'), /no completed cycle/i);
  }
  assert.match(await text('chair-timing'), /Rise.*300 ms.*Upright to lowering.*600 ms.*Return.*200 ms/s);
  assert.match(await text('chair-timing'), /2900 ms/);
  await pick('no-rise');
  assert.equal(await text('chair-count'), '0');
  await pick('partial');
  await scrub(6);
  assert.match(await text('chair-status'), /partial rise/i);
  assert.equal(await text('chair-count'), '0');
  await scrub(21);
  assert.equal(await text('chair-count'), '1');
  await pick('occlusion');
  await scrub(10);
  assert.match(await text('chair-status'), /obscured/i);
  assert.match(await text('chair-censor'), /discarded/i);
  await scrub(15);
  assert.equal(await text('chair-count'), '0', 'reacquiring a seated pose cannot complete a discarded cycle');
  await scrub(27);
  assert.equal(await text('chair-count'), '1');
  await pick('reset');
  await scrub(22);
  assert.equal(await text('chair-count'), '1');
  await scrub(23);
  assert.match(await text('chair-status'), /reset/i);
  assert.equal(await text('chair-count'), '0');
  assert.match(await text('chair-timing'), /no completed cycle/i);
  await pick('truncated');
  assert.match(await text('chair-status'), /trace ended.*not confirmed/i);
  assert.equal(await text('chair-count'), '0');
  assert.match(await text('chair-limits'), /not.*seat contact.*force.*stability.*diagnosis/s);
  for (const [width, height] of [[375, 740], [768, 820], [1440, 880]]) {
    await size(width, height);
    assert.equal(await evaluate(`innerWidth === ${width} && document.documentElement.scrollWidth <= innerWidth`), true);
  }
  assert.deepEqual(await evaluate('window.smoke'), { cameraRequests: 0, errors: [] });
  const origins = await evaluate('Array.from(new Set(performance.getEntriesByType("resource").map(e => new URL(e.name).origin)))');
  assert.deepEqual(origins, [app]);
  await pick('full');
  const shot = await socket.send('Page.captureScreenshot', { format: 'png' });
  await writeFile(join(output, 'chair-rise.png'), Buffer.from(shot.data, 'base64'));
  console.log(JSON.stringify({ browser, output, origins, cameraRequests: 0, pageErrors: 0,
    checked: ['studio link', 'visible setup and limitations', 'six phase/count checkpoints', 'completed timing',
      'no rise', 'partial then valid', 'occlusion then reacquisition', 'reset clears timing', 'truncated return',
      'keyboard scrub', '375/768/1440px layouts'] }, null, 2));
} finally {
  socket?.close();
  for (const child of children.reverse()) {
    if (!child.pid || child.exitCode !== null || child.signalCode !== null) continue;
    const exited = new Promise(resolve => child.once('exit', resolve));
    child.kill();
    await Promise.race([exited, wait(5000, null, { ref: false }).then(() => { throw new Error('Child did not stop'); })]);
  }
  assert.equal(await reachable(app), false);
  assert.equal(await reachable(versionUrl), false);
  console.log('Both loopback listeners closed.');
}

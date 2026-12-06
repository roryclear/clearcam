// Run from repo root with an existing native scratch directory outside Git.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket } from '../pt09/live-observer.mjs';
import { summarySessions } from '../../../../tests/fixtures/session-summaries.mjs';

const [scratch, chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'] = process.argv.slice(2);
assert.ok(scratch && (await stat(scratch)).isDirectory(), 'Pass an existing scratch directory outside Git');
const out = await mkdtemp(join(scratch, 'pt26-browser-'));
const origin = 'http://127.0.0.1:4173', debuggerUrl = 'http://127.0.0.1:4732';
const children = [];
const up = url => fetch(url, { signal: AbortSignal.timeout(1000) }).then(async r => {
  await r.arrayBuffer(); return r.ok;
}, () => false);
async function start(bin, args, url) {
  assert.equal(await up(url), false, `Already serving ${url}`);
  const child = spawn(bin, args, { stdio: 'ignore', windowsHide: true });
  children.push(child);
  let error;
  child.on('error', cause => { error = cause; });
  for (let i = 0; i < 80 && !error && child.exitCode === null; i++) {
    if (await up(url)) return;
    await wait(100);
  }
  throw error ?? new Error(`Not ready: ${url}`);
}
let socket;
try {
  await start('python', ['apps/kinelab-motion/serve.py', '4173'], origin);
  await start(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking', '--disable-sync',
    '--remote-debugging-port=4732', `--user-data-dir=${join(out, 'profile')}`, 'about:blank'], `${debuggerUrl}/json/version`);
  const { Browser: browser } = await (await fetch(`${debuggerUrl}/json/version`)).json();
  const [page] = await (await fetch(`${debuggerUrl}/json/list`)).json();
  socket = await openSocket(page.webSocketDebuggerUrl);
  const send = (method, params = {}) => socket.send(method, params);
  const evaluate = async expression => {
    const result = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  };
  const until = async expression => {
    for (let i = 0; i < 40; i++) { if (await evaluate(expression)) return; await wait(100); }
    assert.fail(`Expected browser state: ${expression}`);
  };
  const key = async (key, windowsVirtualKeyCode, text) => {
    const args = { key, code: key === ' ' ? 'Space' : key, windowsVirtualKeyCode };
    await send('Input.dispatchKeyEvent', { type: 'keyDown', ...args, ...(text ? { text } : {}) });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', ...args });
  };
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send('Network.enable');
  await send('Network.setBlockedURLs', { urls: ['https://*'] });
  await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `window.errors = []; addEventListener('error', e => errors.push(String(e.message))); addEventListener('unhandledrejection', e => errors.push(String(e.reason)));` });
  await send('Page.navigate', { url: origin });
  await until(`location.origin === '${origin}' && document.readyState === 'complete'`);
  assert.equal(await evaluate(`(async () => {
    const { defaultSessionStorage } = await import('/src/sessions/session-storage.mjs');
    return ${JSON.stringify(Object.values(summarySessions()))}.every(session => defaultSessionStorage.saveSession(session));
  })()`), true);
  await evaluate(`document.querySelector('#open-recordings').focus()`);
  await key('Enter', 13, '\r');
  await until(`!document.querySelector('#analytics-drawer').hidden`);
  assert.equal(await evaluate(`document.querySelector('#session-comparison').hidden`), true, 'Comparison must remain off');
  const load = id => evaluate(`{
    const select = document.querySelector('#session-select-top');
    select.value = 'pt26-${id}'; select.dispatchEvent(new Event('change', {bubbles:true}));
  }`);
  await load('partial');
  await until(`!document.querySelector('#replay-no-video').hidden`);
  assert.equal(await evaluate(`!!document.querySelector('#session-summary')`), true, 'Saved session must show an observation summary');
  const summary = () => evaluate(`document.querySelector('#session-summary').innerText`);
  const partial = await summary();
  assert.match(partial, /Side view.*41 of 42/is);
  assert.match(partial, /Knee.*41 of 42/is);
  assert.match(partial, /1 of 2 recorded counter steps/i);
  assert.match(partial, /1\.400 s/);
  assert.match(partial, /75\.0°/);
  assert.match(partial, /not a diagnosis/i);
  assert.doesNotMatch(partial, /SYNTHETIC_IDENTIFIER|RAW_MEDIA|2026-01-01|pt26-partial|Asymmetric|Balanced/);
  assert.equal(await evaluate(`document.querySelector('#session-summary video, #session-summary img, #session-summary canvas')`), null);
  await evaluate(`document.querySelector('#close-analytics').focus()`);
  await key('Tab', 9);
  assert.equal(await evaluate(`document.activeElement.id`), 'session-summary-limits-toggle');
  await key('Enter', 13, '\r');
  assert.equal(await evaluate(`document.querySelector('#session-summary-limits').open`), true);
  const { nodes } = await send('Accessibility.getFullAXTree');
  assert.ok(nodes.some(n => !n.ignored && n.role?.value === 'heading' && n.name?.value === 'Session observation summary'));
  assert.ok(nodes.some(n => !n.ignored && n.name?.value === 'What is uncertain?' && n.properties?.some(p => p.name === 'expanded' && p.value.value)));
  for (const text of [/41 of 42/, /1 of 2 recorded counter steps/, /counter step.*without a complete observation/i, /Educational discussion/]) {
    assert.ok(nodes.some(n => !n.ignored && n.role?.value === 'StaticText' && text.test(n.name?.value ?? '')), String(text));
  }
  await key(' ', 32, ' ');
  assert.equal(await evaluate(`document.querySelector('#session-summary-limits').open`), false);
  for (const [width, height] of [[375, 850], [768, 900], [1440, 1000]]) {
    await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
    await evaluate(`document.querySelector('#session-summary').scrollIntoView({behavior:'instant', block:'start'})`);
    assert.equal(await evaluate(`(() => {
      const el = document.querySelector('#session-summary');
      return el.getBoundingClientRect().right <= document.documentElement.clientWidth && el.scrollWidth <= el.clientWidth;
    })()`), true, `Observation section overflowed at ${width}px`);
    const { data } = await send('Page.captureScreenshot', { format: 'png' });
    await writeFile(join(out, `partial-${width}.png`), Buffer.from(data, 'base64'));
  }
  await load('valid');
  const valid = await summary();
  assert.match(valid, /21 of 21/);
  assert.match(valid, /1 of 1 recorded counter step/);
  assert.match(valid, /1\.400 s/);
  await load('empty');
  const empty = await summary();
  assert.match(empty, /View unknown/i);
  assert.match(empty, /Unavailable/i);
  assert.doesNotMatch(empty, /0\.000 s|75\.0°|1 of 1 recorded counter step/);
  await load('legacy');
  const legacy = await summary();
  assert.match(legacy, /View unknown/i);
  assert.doesNotMatch(legacy, /75\.0°|1\.400 s/);
  assert.equal(await evaluate(`document.querySelector('#export-csv-btn').disabled`), false);
  await evaluate(`document.querySelector('#play-pause-btn').click()`);
  await until(`document.querySelector('#play-pause-btn').textContent.includes('Pause')`);
  await evaluate(`document.querySelector('#play-pause-btn').click()`);
  // Accept a delete confirmation if present; this origin contains only authored fixtures.
  await send('Runtime.evaluate', { expression: `window.confirm = () => true; document.querySelector('#delete-session-btn').click()` });
  await until(`document.querySelector('#session-summary').hidden && document.querySelector('#export-csv-btn').disabled`);
  assert.deepEqual(await evaluate('window.errors'), []);
  await writeFile(join(out, 'results.json'), JSON.stringify({ browser, partial, valid, empty, legacy, widths: [375, 768, 1440],
    keyboard: 'Enter selects disclosure; Space collapses it', ax: 'Heading, expanded disclosure, counts, uncertainty and education text verified',
    errors: [], legacyReplay: 'Played then paused; deleting cleared the summary', comparisonOff: true }, null, 2));
  console.log(`${browser}: ${join(out, 'results.json')}`);
} finally {
  socket?.close();
  for (const child of children.reverse()) if (child.exitCode === null) child.kill();
}

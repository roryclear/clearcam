// Loopback Chrome regression. Only the app and synthetic examples are loaded.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, stat, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket } from '../pt09/live-observer.mjs';

const [scratch, chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'] = process.argv.slice(2);
assert.ok(scratch && (await stat(scratch)).isDirectory(), 'Pass an existing local scratch directory');
const out = await mkdtemp(join(scratch, 'pt23-browser-'));
const origin = 'http://127.0.0.1:4173';
const cdp = 'http://127.0.0.1:4732'; // PT 09's CDP client verifies this loopback origin.
const request = url => new Promise((resolve, reject) => {
  const req = get(url, response => {
    let body = '';
    response.setEncoding('utf8');
    response.on('data', chunk => { body += chunk; });
    response.on('error', reject);
    response.on('end', () => resolve(body));
  });
  req.on('error', reject);
  req.setTimeout(1000, () => req.destroy(new Error('Loopback request timed out')));
});
const reachable = url => request(url).then(() => true, () => false);
const children = [];
async function start(command, args, url) {
  assert.equal(await reachable(url), false, `Port is already serving: ${url}`);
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
  await start('python', ['apps/kinelab-motion/serve.py', '4173'], origin);
  await start(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking', '--disable-sync',
    '--remote-debugging-port=4732', `--user-data-dir=${join(out, 'profile')}`, 'about:blank'], `${cdp}/json/version`);
  const { Browser: browser } = JSON.parse(await request(`${cdp}/json/version`));
  const [page] = JSON.parse(await request(`${cdp}/json/list`));
  socket = await openSocket(page.webSocketDebuggerUrl);
  const send = (method, params = {}) => socket.send(method, params);
  const evaluate = async expression => {
    const res = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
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
  const key = async (key, code, vk) => {
    const params = { key, code, windowsVirtualKeyCode: vk };
    const text = key === 'Enter' ? '\r' : key === ' ' ? ' ' : undefined;
    await send('Input.dispatchKeyEvent', { type: 'keyDown', ...params, text });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', ...params });
  };
  const size = (width, height) => send('Emulation.setDeviceMetricsOverride', {
    width, height, deviceScaleFactor: 1, mobile: width <= 768,
  });
  const pick = value => evaluate(`{ const select = document.getElementById('analysis-mode');
    select.value = ${JSON.stringify(value)}; select.dispatchEvent(new Event('change', { bubbles: true })); }`);
  const panel = `document.getElementById('motion-education')`;
  const summary = `${panel}.querySelector('summary')`;
  const text = () => evaluate(`${panel}.innerText`);
  const lessonPath = () => evaluate(`${panel}.querySelector('a[href^="./teaching/"]')?.getAttribute('href') ?? null`);
  const snapshot = async file => {
    const shot = await send('Page.captureScreenshot', { format: 'png' });
    await writeFile(join(out, file), Buffer.from(shot.data, 'base64'));
  };
  await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.smoke = { denials: 0, errors: [] };
    navigator.mediaDevices.getUserMedia = async () => {
      window.smoke.denials++; throw new DOMException('Smoke-test denial', 'NotAllowedError');
    };
    window.addEventListener('error', e => window.smoke.errors.push(e.message || e.target.src), true);
    window.addEventListener('unhandledrejection', e => window.smoke.errors.push(String(e.reason)));
  ` });
  await size(1440, 880);
  await send('Page.navigate', { url: `${origin}/` });
  await until(`location.origin === ${JSON.stringify(origin)} && document.readyState === 'complete'`);
  assert.equal(await evaluate(`Boolean(${panel})`), true, 'Studio has an anatomy and movement panel');
  assert.equal(await evaluate(`${panel}.open`), false);
  assert.deepEqual(await evaluate('window.smoke'), { denials: 0, errors: [] });
  await pick('shoulder_abduction');
  await evaluate(`document.getElementById('analysis-mode').focus()`);
  for (let i = 0; i < 20 && !await evaluate(`document.activeElement === ${summary}`); i++) await key('Tab', 'Tab', 9);
  assert.equal(await evaluate(`document.activeElement === ${summary}`), true, 'Tab finds the disclosure');
  assert.equal(await evaluate(`getComputedStyle(${summary}).outlineStyle`), 'solid', 'Keyboard focus is visible');
  await key('Enter', 'Enter', 13);
  assert.equal(await evaluate(`${panel}.open`), true);
  for (const label of ['Joint', 'Motion', 'Muscles and tissues', 'Plane', 'What you might see', 'Why it matters', 'Camera limitations']) {
    assert.equal(await evaluate(`[...${panel}.querySelectorAll('dt')].some(el => el.textContent === ${JSON.stringify(label)})`), true, label);
  }
  assert.match(await text(), /shoulder abduction.*frontal/is);
  assert.match(await text(), /education only.*does not measure muscle activation/is);
  assert.match(await evaluate(`${panel}.querySelector('img').decode().then(() => ${panel}.querySelector('img').alt)`), /front.*side/i);
  assert.equal(await lessonPath(), './teaching/shoulder-rom.html');
  await evaluate(`${summary}.scrollIntoView({ block: 'start' })`);
  await snapshot('education-desktop.png');
  await key('Tab', 'Tab', 9);
  assert.match(await evaluate('document.activeElement.href'), /^https:\/\//, 'Tab reaches a literature link');
  await evaluate(`document.getElementById('analysis-mode').focus()`);
  await key('ArrowDown', 'ArrowDown', 40);
  assert.equal(await evaluate(`${panel}.open`), true, 'Changing motion leaves the disclosure open');
  assert.match(await text(), /shoulder flexion.*sagittal/is);
  assert.match(await evaluate(`${panel}.querySelector('img').decode().then(() => ${panel}.querySelector('img').alt)`), /side.*forward/i);
  assert.equal(await lessonPath(), null);
  await pick('sit_to_stand');
  assert.match(await text(), /sit-to-stand.*quadriceps/is);
  assert.equal(await lessonPath(), './teaching/sit-to-stand.html');
  const beforeDenial = await text();
  await evaluate(`document.getElementById('start-button').click()`);
  await until(`/permission denied/i.test(document.getElementById('app-message').textContent)`);
  assert.equal(await text(), beforeDenial, 'A change in camera state does not change the lesson');
  await pick('free');
  assert.match(await text(), /no anatomy lesson/i);
  assert.equal(await evaluate(`${panel}.querySelector('dl, img, a')`), null, 'No stale lesson fields, image or links');
  await pick('single_leg_balance');
  assert.match(await text(), /single-leg balance.*no live.*timer.*sway/is);
  assert.equal(await lessonPath(), './teaching/balance.html');
  assert.equal(await evaluate(`document.getElementById('rep-count').innerText`), '—');
  await evaluate(`${summary}.focus()`);
  await key(' ', 'Space', 32);
  assert.equal(await evaluate(`${panel}.open`), false, 'Space closes the native disclosure');
  await send('Emulation.setTouchEmulationEnabled', { enabled: true });
  await size(375, 740);
  const touch = async expression => {
    const hit = await evaluate(`(() => { const el = ${expression}; el.scrollIntoView({ block: 'center' });
      const rect = el.getBoundingClientRect(); return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2, height: rect.height }; })()`);
    assert.ok(hit.height >= 44, `Touch target is only ${hit.height}px tall`);
    await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: hit.x, y: hit.y }] });
    await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
  };
  await touch(summary);
  await until(`${panel}.open`);
  for (const width of [320, 375, 768]) {
    await size(width, 740);
    const layout = await evaluate(`(() => {
      const panel = ${panel};
      const root = document.documentElement;
      const { left, right } = panel.getBoundingClientRect();
      const open = { viewport: root.clientWidth, page: root.scrollWidth,
        panelWidth: panel.clientWidth, panelContent: panel.scrollWidth, left, right };
      panel.hidden = true;
      const baselinePage = root.scrollWidth;
      panel.hidden = false;
      return { ...open, baselinePage };
    })()`);
    assert.ok(layout.viewport === width && layout.panelContent <= layout.panelWidth &&
      layout.left >= 0 && Math.round(layout.right) <= width && layout.page <= layout.baselinePage,
      `Education panel reflows at ${width}px without introducing overflow: ${JSON.stringify(layout)}`);
    if (width >= 375) assert.equal(layout.page, width, 'No page-level overflow at regular phone widths or wider');
    console.log(`${width}px: ${JSON.stringify(layout)}`);
  }
  await size(375, 740);
  await evaluate(`${summary}.scrollIntoView({ block: 'start' })`);
  await snapshot('education-phone.png');
  assert.deepEqual(await evaluate('window.smoke'), { denials: 1, errors: [] });
  assert.deepEqual(await evaluate('Array.from(new Set(performance.getEntriesByType("resource").map(e => new URL(e.name).origin)))'), [origin]);
  await touch(`${panel}.querySelector('a[href^="./teaching/"]')`);
  await until(`location.pathname === '/teaching/balance.html' && document.readyState === 'complete'`);
  assert.match(await evaluate('document.querySelector("h1").innerText'), /single-leg stance/i);
  assert.deepEqual(await evaluate('window.smoke'), { denials: 0, errors: [] });
  console.log(JSON.stringify({ browser, out, checked: ['Tab and visible focus', 'Enter/Space disclosure',
    'keyboard motion selection', 'four lessons and unsupported fallback', 'diagrams and focusable literature',
    'synthetic denial isolates tracking from education', 'no live stance timing', '320/375/768px reflow',
    'touch disclosure and camera-free navigation', 'same-origin resources and no uncaught page errors'] }, null, 2));
} finally {
  socket?.close();
  for (const child of children.reverse()) {
    if (!child.pid || child.exitCode !== null || child.signalCode !== null) continue;
    const exited = new Promise(resolve => child.once('exit', resolve));
    child.kill();
    await Promise.race([exited, wait(5000, null, { ref: false }).then(() => { throw new Error('Child did not stop'); })]);
  }
  assert.equal(await reachable(origin), false);
  assert.equal(await reachable(`${cdp}/json/version`), false);
  console.log('Both loopback listeners closed.');
}

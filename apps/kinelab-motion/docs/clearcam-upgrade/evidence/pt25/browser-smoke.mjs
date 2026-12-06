// Run from the repo root: node <this file> <native scratch dir> <fixture A> <fixture B> [Chrome exe]
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, stat, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket } from '../pt09/live-observer.mjs';
import { alignedSessions } from '../../../../tests/fixtures/aligned-sessions.mjs';

const [scratch, fileA, fileB, chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'] = process.argv.slice(2);
assert.ok(scratch && (await stat(scratch)).isDirectory(), 'Pass Hermes scratch outside Git');
assert.ok(fileA && fileB, 'Pass the two generated WebM fixtures described in README.md');
const out = await mkdtemp(join(scratch, 'pt25-browser-'));
const origin = 'http://127.0.0.1:4173', cdp = 'http://127.0.0.1:4732';
const children = [];
const request = url => new Promise((resolve, reject) => {
  const req = get(url, { agent: false }, res => {
    let body = '';
    res.setEncoding('utf8').on('data', chunk => { body += chunk; });
    res.on('error', reject);
    res.on('end', () => res.statusCode === 200 ? resolve(body) : reject(new Error(`HTTP ${res.statusCode}`)));
  });
  req.on('error', reject);
  req.setTimeout(1000, () => req.destroy(new Error('Loopback request timed out')));
});
const up = url => request(url).then(() => true, () => false);
async function start(command, args, url) {
  assert.equal(await up(url), false, `Port already serving: ${url}`);
  const child = spawn(command, args, { stdio: 'ignore', windowsHide: true });
  children.push(child);
  let error;
  child.on('error', e => { error = e; });
  for (let i = 0; i < 80 && !error && child.exitCode === null; i++) {
    if (await up(url)) return;
    await wait(100);
  }
  throw error ?? new Error(`Not ready: ${url}`);
}

const fixtures = await Promise.all([[fileA, 40], [fileB, 25]].map(async ([file, fps]) =>
  ({ file, fps, bytes: (await readFile(file)).toString('base64') })));

let socket;
try {
  await start('python', ['apps/kinelab-motion/serve.py', '4173'], origin);
  await start(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking', '--disable-sync',
    '--remote-debugging-port=4732', `--user-data-dir=${join(out, 'profile')}`, 'about:blank'], `${cdp}/json/version`);
  const { Browser: browser } = JSON.parse(await request(`${cdp}/json/version`));
  const [page] = JSON.parse(await request(`${cdp}/json/list`));
  socket = await openSocket(page.webSocketDebuggerUrl);
  const send = (method, params = {}) => socket.send(method, params);
  const evalJS = async expression => {
    const result = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  };
  const until = async expression => {
    for (let i = 0; i < 80; i++) {
      if (await evalJS(expression)) return;
      await wait(100);
    }
    assert.fail(`Browser condition not met: ${expression}`);
  };
  const change = (id, value, event = 'change') => evalJS(`{
    const node = document.getElementById(${JSON.stringify(id)});
    node.value = ${JSON.stringify(String(value))}; node.dispatchEvent(new Event('${event}', { bubbles: true }));
  }`);
  const click = id => evalJS(`document.getElementById('${id}').click()`);
  const key = async (key, vk) => {
    const args = { key, code: key, windowsVirtualKeyCode: vk };
    await send('Input.dispatchKeyEvent', { type: 'keyDown', ...args });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', ...args });
  };
  const navigate = async path => {
    await send('Page.navigate', { url: origin + path });
    await until(`location.href === ${JSON.stringify(origin + path)} && !!document.getElementById('open-recordings') && document.readyState === 'complete'`);
    await click('open-recordings');
  };
  const screenshot = async name => {
    const { data } = await send('Page.captureScreenshot', { format: 'png' });
    await writeFile(join(out, name), Buffer.from(data, 'base64'));
  };
  await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `window.errors = []; addEventListener('error', e => errors.push(String(e.message))); addEventListener('unhandledrejection', e => errors.push(String(e.reason)));` });
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1080, deviceScaleFactor: 1, mobile: false });
  await navigate('/');
  const fixturesData = alignedSessions('phase', { missing: [[240, 240]] });
  const [a, b] = fixturesData;
  const low = alignedSessions('phase', { missing: [[120, 360, 'omitted']] })[1];
  low.id = 'pt25-low'; low.hasVideo = false;
  const legacy = { ...a, id: 'pt25-legacy', hasVideo: false, alignment: undefined };
  const legacyClip = { ...a, id: 'pt25-legacy-clip', alignment: undefined };
  const telemetry = { ...b, id: 'pt25-telemetry', hasVideo: false };
  assert.equal(await evalJS(`(async () => {
    const { defaultSessionStorage: storage } = await import('/src/sessions/session-storage.mjs');
    const { defaultVideoStore: videos } = await import('/src/sessions/video-store.mjs');
    const sessions = ${JSON.stringify([a, b, low, legacy, legacyClip, telemetry])};
    const bytes = ${JSON.stringify([fixtures[0].bytes, fixtures[1].bytes, null, null, fixtures[0].bytes, null])};
    for (const [i, s] of sessions.entries()) {
      if (!storage.saveSession(s)) return false;
      if (s.hasVideo && !await videos.saveVideo(s.id, new Blob([Uint8Array.from(atob(bytes[i]), x => x.charCodeAt(0))], { type: 'video/webm' }))) return false;
    }
    return true;
  })()`), true);
  const offByDefault = await evalJS(`document.querySelector('#session-comparison')?.hidden === true`);
  assert.equal(offByDefault, true, 'Experimental comparison must be off by default');
  await navigate('/?PT_ALIGNED_COMPARE=1');
  assert.equal(await evalJS(`document.querySelector('#session-comparison').hidden`), false);
  await change('compare-a', a.id);
  await change('compare-b', b.id);
  await click('compare-btn');
  const measure = async (at, extent, expected, expectedText) => {
    const targetX = 39 + at / extent * (520 - 28 - 39);
    await change('compare-position', at, 'input');
    await until(`['a','b'].every((side, i) => {
      const v = document.querySelector('#compare-video-' + side);
      return !v.hidden && v.readyState >= 2 && !v.seeking && Math.abs(v.currentTime - ${JSON.stringify(expected)}[i]) < .002;
    })`);
    const values = await evalJS(`['a','b'].map(side => {
      const v = document.querySelector('#compare-video-' + side), pic = document.createElement('canvas');
      pic.width = pic.height = 8;
      const p = pic.getContext('2d'); p.drawImage(v, 0, 0, 8, 8);
      const chart = document.querySelector('#compare-chart-' + side);
      const pixels = chart.getContext('2d').getImageData(0, 0, chart.width, chart.height).data;
      const pink = [];
      for (let j = 0; j < pixels.length; j += 4) if (pixels[j] > 140 && pixels[j + 1] > 80 &&
        pixels[j] - pixels[j + 1] > 22 && pixels[j + 2] >= pixels[j + 1]) pink.push(j / 4 % chart.width);
      // Probe the entire y-axis at the selected column for the mint trace.
      const mintAtCursor = Array.from({ length: chart.height }, (_, y) =>
        4 * (y * chart.width + ${Math.round(targetX)})).some(i => pixels[i + 1] > 170 && pixels[i + 1] - pixels[i] > 40);
      return { pts: v.currentTime, rgba: [...p.getImageData(4, 4, 1, 1).data],
        chartX: pink.length ? Math.min(...pink) : -1, mintAtCursor, angle: document.querySelector('#compare-reading-' + side).textContent };
    })`);
    assert.match(values[1].angle, expectedText);

    for (const view of values) assert.ok(Math.abs(view.chartX - targetX) <= 2, JSON.stringify({ view, targetX }));
    return values;
  };
  const timeStatus = await evalJS(`document.getElementById('compare-result').textContent`);
  assert.match(timeStatus, /verified.*time/i);
  const time = await measure(240, 800, [.34, .54], /gap/i);
  assert.ok(time[0].rgba[0] > 200 && time[1].rgba[2] > 200);
  assert.deepEqual(time.map(v => v.mintAtCursor), [true, false]);
  await change('compare-method', 'phase');
  await click('compare-btn');
  const phaseStatus = await evalJS(`document.getElementById('compare-result').textContent`);
  assert.match(phaseStatus, /tempo/i);
  const phase = await measure(75, 100, [.7, 1.12], /126.0°/);
  assert.ok(phase[0].rgba[1] > 100 && phase[1].rgba[0] > 200 && phase[1].rgba[1] > 200);
  await evalJS(`document.getElementById('compare-position').focus()`);
  await key('Home', 36);
  await until(`document.getElementById('compare-position').value === '0' && Math.abs(document.getElementById('compare-video-b').currentTime - .3) < .002`);
  await key('End', 35);
  await until(`document.getElementById('compare-position').value === '100' && Math.abs(document.getElementById('compare-video-b').currentTime - 1.34) < .002`);
  const { nodes } = await send('Accessibility.getFullAXTree');
  assert.ok(nodes.some(n => n.role?.value === 'slider' && n.name?.value === 'Aligned position'));
  await change('compare-position', 75, 'input');
  await evalJS(`document.getElementById('session-comparison').scrollIntoView({ block: 'start', behavior: 'instant' })`);
  await screenshot('phase-desktop.png');
  await send('Emulation.setDeviceMetricsOverride', { width: 375, height: 950, deviceScaleFactor: 1, mobile: true });
  const narrow = await evalJS(`['a','b'].map(s => {
    const r = document.getElementById('compare-chart-' + s).getBoundingClientRect(); return [r.left, r.right, r.top];
  })`);
  assert.ok(narrow.every(([left, right]) => left >= 0 && right <= 375) && narrow[1][2] > narrow[0][2]);
  await change('compare-b', low.id);
  await change('compare-method', 'time');
  await click('compare-btn');
  const refused = await evalJS(`({ text: document.getElementById('compare-result').textContent,
    hidden: document.getElementById('compare-views').hidden, released: !document.getElementById('compare-video-a').hasAttribute('src') })`);
  assert.match(refused.text, /coverage/i);
  assert.ok(refused.hidden && refused.released);
  await change('compare-b', legacy.id);
  await click('compare-btn');
  assert.match(await evalJS(`document.getElementById('compare-result').textContent`), /provenance/i);

  const legacyResults = [];
  for (const s of [legacyClip, legacy]) {
    await change('session-select-top', s.id);
    await until(`!document.getElementById('play-pause-btn').disabled && document.getElementById('replay-video').hidden === ${!s.hasVideo} && document.getElementById('replay-no-video').hidden === ${s.hasVideo}`);
    if (s.hasVideo) await until(`document.getElementById('replay-video').readyState >= 2`);
    await click('play-pause-btn');
    await until(`Number(document.getElementById('timeline-scrubber').value) >= 2`);
    await click('delete-session-btn');
    const exists = `(await import('/src/sessions/session-storage.mjs')).defaultSessionStorage.getSession('${s.id}')`;
    await until(`(async () => !${exists} && !(await (await import('/src/sessions/video-store.mjs')).defaultVideoStore.hasVideo('${s.id}')))()`);
    legacyResults.push({ video: s.hasVideo, played: true, deleted: true });
  }
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1080, deviceScaleFactor: 1, mobile: false });
  await change('compare-a', a.id);
  await change('compare-b', telemetry.id);
  await click('compare-btn');
  await until(`!document.getElementById('compare-video-a').hidden && /telemetry only/i.test(document.getElementById('compare-media-b').textContent)`);
  const row = await evalJS(`['a','b'].map(s => document.getElementById('compare-chart-' + s).getBoundingClientRect().top)`);
  assert.equal(row[0], row[1], 'Aligned charts stay in the same row when one session is telemetry-only');
  await change('session-select-top', a.id);
  await until(`document.getElementById('replay-video').readyState >= 2`);
  await click('delete-session-btn');
  await until(`document.getElementById('compare-views').hidden && !document.getElementById('compare-video-a').hasAttribute('src') &&
    !(Array.from(document.getElementById('compare-a').options).some(option => option.value === '${a.id}'))`);
  assert.deepEqual(await evalJS('errors'), []);
  const origins = await evalJS('Array.from(new Set(performance.getEntriesByType("resource").map(e => new URL(e.name).origin)))');
  assert.deepEqual(origins, [origin]);
  const report = { browser, out, fixtures: fixtures.map(({ file, fps }) => ({ file, fps })), offByDefault,
    time, phase, timeStatus, phaseStatus, refused, narrow, keyboard: 'Home/End moved both previews', legacyResults,
    mixedVideoAndTelemetry: 'Same chart row; deleting the session removed its preview and selection', origins };
  await writeFile(join(out, 'results.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report, null, 2));
} finally {
  socket?.close();
  for (const child of children.reverse()) {
    if (!child.pid || child.exitCode !== null || child.signalCode !== null) continue;
    const exited = new Promise(resolve => child.once('exit', resolve));
    child.kill();
    await Promise.race([exited, wait(5000, null, { ref: false }).then(() => { throw new Error('Child did not stop'); })]);
  }
  assert.equal(await up(origin), false);
  assert.equal(await up(`${cdp}/json/version`), false);
  console.log('Both loopback listeners closed.');
}

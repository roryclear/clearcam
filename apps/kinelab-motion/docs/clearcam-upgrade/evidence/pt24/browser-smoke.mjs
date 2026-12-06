// Real loopback app and Chrome canvas/video. No physical camera or model download.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, stat, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { openSocket } from '../pt09/live-observer.mjs';

const [scratch, chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'] = process.argv.slice(2);
assert.ok(scratch && (await stat(scratch)).isDirectory(), 'Pass an existing scratch directory outside the repo');
const out = await mkdtemp(join(scratch, 'pt24-browser-'));
const origin = 'http://127.0.0.1:4173';
const cdp = 'http://127.0.0.1:4732';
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
const up = url => request(url).then(() => true, () => false);
const children = [];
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

async function installSyntheticSource() {
  const { MediaPipeRunner } = await import('/src/tracking/mediapipe-runner.mjs');
  const fixture = document.createElement('canvas');
  const ctx = fixture.getContext('2d');
  window.smoke = { fixture, missing: false, seen: 0 };
  fixture.width = 1280;
  fixture.height = 720;
  function paint() {
    const { width, height } = fixture;
    ctx.fillStyle = '#182840';
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = '#e5e8ec';
    ctx.fillRect(0, 0, width * .5, height);
    ctx.fillStyle = '#d22283';
    ctx.fillRect(width * .32 - 8, height * .30 - 8, 16, 16);
    ctx.fillStyle = '#172031';
    ctx.font = '24px sans-serif';
    ctx.fillText('SYNTHETIC VIDEO', 36, 70);
  }
  navigator.mediaDevices.getUserMedia = async () => {
    paint();
    const stream = fixture.captureStream(30);
    const track = stream.getVideoTracks()[0];
    const timer = setInterval(() => {
      if (track.readyState !== 'live') clearInterval(timer);
      else if (!window.smoke.frozen) paint();
    }, 33);
    return stream;
  };
  const initialize = MediaPipeRunner.prototype.initialize;
  MediaPipeRunner.prototype.initialize = function (...args) {
    this.loadVision = async () => ({
      FilesetResolver: { forVisionTasks: async () => ({}) },
      PoseLandmarker: { createFromOptions: async () => ({ close() {}, detectForVideo() {
        window.smoke.seen++;
        if (window.smoke.missing) return { landmarks: [], worldLandmarks: [] };
        const p = (x, y) => ({ x, y, z: 0, visibility: .99, presence: .99 });
        const points = Array.from({ length: 33 }, () => p(.43, .18));
        for (const [side, x, direction] of [[0, .32, -1], [1, .54, 1]]) {
          for (const [index, y, delta] of [[11, .30, 0], [13, .38, .055], [15, .50, .08],
            [23, .50, 0], [25, .64, .02], [27, .79, .045], [29, .81, .045], [31, .82, .06]]) {
            const sway = index === 25 ? .035 * (1 + Math.sin(window.smoke.seen / 9)) : 0;
            points[index + side] = p(x + direction * (delta + sway), y);
          }
        }
        return { landmarks: [points], worldLandmarks: [] };
      } }) },
    });
    return initialize.apply(this, args);
  };
}

// The source and painted marker are measured independently and mapped through the actual DOM.
function measureAlignment() {
  const video = document.getElementById('camera-video');
  const canvas = document.getElementById('pose-canvas');
  const copy = document.createElement('canvas');
  copy.width = video.videoWidth;
  copy.height = video.videoHeight;
  const source = copy.getContext('2d');
  source.drawImage(video, 0, 0);
  const videoPixel = [...source.getImageData(Math.round(copy.width * .32), Math.round(copy.height * .3), 1, 1).data];
  const mirrored = getComputedStyle(video).transform.startsWith('matrix(-1,');
  const normalizedX = mirrored ? .68 : .32;
  const over = canvas.getContext('2d');
  const overlayPixel = [...over.getImageData(Math.round(canvas.width * normalizedX), Math.round(canvas.height * .3), 1, 1).data];
  function position(element, width, height) {
    const r = element.getBoundingClientRect();
    const scale = Math.min(r.width / width, r.height / height);
    return [r.x + (r.width - width * scale) / 2 + width * scale * normalizedX,
      r.y + (r.height - height * scale) / 2 + height * scale * .3];
  }
  const a = position(video, copy.width, copy.height), b = position(canvas, canvas.width, canvas.height);
  return { mirrored, errorPx: Math.hypot(a[0] - b[0], a[1] - b[1]), videoPixel, overlayPixel,
    source: [copy.width, copy.height], canvas: [canvas.width, canvas.height] };
}

function measureContrast(focusColor) {
  const rgb = css => css.match(/[\d.]+/g).map(Number);
  const luminance = channels => channels.slice(0, 3).map(value => {
    const s = value / 255;
    return s <= .04045 ? s / 12.92 : ((s + .055) / 1.055) ** 2.4;
  }).reduce((sum, channel, i) => sum + channel * [.2126, .7152, .0722][i], 0);
  const contrast = (a, b) => {
    const [low, high] = [luminance(a), luminance(b)].sort((x, y) => x - y);
    return +((high + .05) / (low + .05)).toFixed(2);
  };
  const css = selector => getComputedStyle(document.querySelector(selector));
  const pair = (fg, bg, property = 'color') => contrast(rgb(css(fg)[property]), rgb(css(bg).backgroundColor));
  const graph = document.getElementById('live-motion-chart');
  // Verify these colors actually occur in the plotted canvas, not just in CSS.
  const pixels = graph.getContext('2d').getImageData(0, 0, graph.width, graph.height).data;
  const paints = [[184, 199, 218], [129, 251, 224]];
  const found = paints.map(wanted => {
    for (let i = 0; i < pixels.length; i += 4) {
      if (pixels[i + 3] === 255 && wanted.every((v, c) => pixels[i + c] === v)) return wanted;
    }
    return null;
  });
  return {
    status: pair('#hud-state', '#tracking-pill'), guidance: pair('#tracking-guidance', '#tracking-pill'),
    graphValue: pair('#live-motion-value', '.live-motion'), graphHelp: pair('#live-motion-help', '.live-motion'),
    joint: pair('#live-motion-joint', '#live-motion-joint'), focus: contrast(rgb(focusColor), rgb(css('.capture-panel').backgroundColor)),
    graphAxes: found[0] && contrast(found[0], rgb(css('#live-motion-chart').backgroundColor)),
    graphTrace: found[1] && contrast(found[1], rgb(css('#live-motion-chart').backgroundColor)),
  };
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
  const evalJS = async expression => {
    const res = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (res.exceptionDetails) throw new Error(res.exceptionDetails.exception?.description ?? res.exceptionDetails.text);
    return res.result.value;
  };
  const until = async expression => {
    for (let i = 0; i < 80; i++) {
      if (await evalJS(expression)) return;
      await wait(100);
    }
    assert.fail(`Browser condition not met: ${expression}`);
  };
  const key = async (key, code, vk) => {
    const params = { key, code, windowsVirtualKeyCode: vk };
    await send('Input.dispatchKeyEvent', { type: 'keyDown', ...params, text: key === 'Enter' ? '\r' : undefined });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', ...params });
  };
  const size = (width, height, deviceScaleFactor = 1) => send('Emulation.setDeviceMetricsOverride', {
    width, height, deviceScaleFactor, mobile: width <= 768,
  });
  const screenshot = async file => {
    const { data } = await send('Page.captureScreenshot', { format: 'png' });
    await writeFile(join(out, file), Buffer.from(data, 'base64'));
  };
  await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.errors = [];
    addEventListener('error', e => errors.push(e.message || e.target.src), true);
    addEventListener('unhandledrejection', e => errors.push(String(e.reason)));
  ` });
  await size(1440, 1040);
  await send('Page.navigate', { url: `${origin}/` });
  await until(`location.origin === ${JSON.stringify(origin)} && document.readyState === 'complete'`);
  assert.ok(await evalJS(`document.getElementById('live-motion-chart')?.getAttribute('role') === 'img'`), 'Live graph has a non-canvas text alternative');
  assert.match(await evalJS(`document.getElementById('live-motion-value').innerText`), /waiting.*camera/i);
  assert.equal(await evalJS(`getComputedStyle(document.getElementById('recording-indicator')).display`), 'none', 'Recording label is hidden when not recording');
  assert.equal(await evalJS(`getComputedStyle(document.getElementById('follow-layer')).transitionDuration`), '0s', 'No decorative auto-framing delay');
  await evalJS(`(${installSyntheticSource})()`);
  await evalJS(`(() => { const s = document.getElementById('analysis-mode'); s.value = 'free'; s.dispatchEvent(new Event('change')); })()`);
  for (let i = 0; i < 10 && await evalJS('document.activeElement.id') !== 'start-button'; i++) await key('Tab', 'Tab', 9);
  assert.equal(await evalJS('document.activeElement.id'), 'start-button');
  const focus = await evalJS(`(() => { const s = getComputedStyle(document.activeElement); return { style: s.outlineStyle, width: s.outlineWidth, offset: s.outlineOffset, color: s.outlineColor }; })()`);
  assert.equal(focus.style, 'solid');
  assert.equal(focus.width, '2px');
  assert.equal(focus.offset, '3px');
  await key('Enter', 'Enter', 13);
  await until(`/\u00b0/.test(document.getElementById('live-motion-value').innerText)`);
  const status = await evalJS(`document.getElementById('tracking-pill').innerText`);
  assert.match(status, /tracking confidence: usable/i);
  assert.equal(await evalJS('document.activeElement.id'), 'stop-button', 'Starting from the keyboard does not lose focus');
  const { nodes: axNodes } = await send('Accessibility.getFullAXTree');
  const chartNode = axNodes.find(node => /live movement graph/i.test(node.name?.value) && /^(img|image)$/.test(node.role?.value));
  assert.ok(chartNode && /gaps mean no usable reading/i.test(chartNode.description?.value),
    `Browser accessibility tree names and describes the chart: ${JSON.stringify(chartNode)}`);
  assert.ok(axNodes.some(node => node.role?.value === 'status' && !node.ignored));
  const alignment = [];
  async function verifyAlignment(mirror, width, height) {
    await until(`(() => { const a = (${measureAlignment})(); return a.overlayPixel[3] > 200 && a.videoPixel[0] > 140 && a.videoPixel[1] < 95; })()`);
    const a = await evalJS(`(${measureAlignment})()`);
    assert.equal(a.mirrored, mirror);
    assert.deepEqual(a.source, [width, height]);
    assert.deepEqual(a.canvas, a.source, 'Canvas uses the current intrinsic video dimensions');
    assert.ok(a.errorPx < .5, JSON.stringify(a));
    alignment.push(a);
  }
  const setMirror = value => evalJS(`(() => { const s = document.getElementById('cfg-camera-mirror'); s.value = ${JSON.stringify(value)}; s.dispatchEvent(new Event('change')); })()`);
  await verifyAlignment(false, 1280, 720);
  await setMirror('on');
  await verifyAlignment(true, 1280, 720);

  for (let i = 0; i < 8 && await evalJS('document.activeElement.id') !== 'live-motion-joint'; i++) await key('Tab', 'Tab', 9);
  assert.equal(await evalJS('document.activeElement.id'), 'live-motion-joint');
  await key('ArrowDown', 'ArrowDown', 40);
  await until(`/RIGHT KNEE.*\u00b0/.test(document.getElementById('live-motion-value').innerText)`);

  await wait(1600); // Collect an appreciable run before the deliberate interruption.
  await evalJS(`window.smoke.missing = true`);
  await until(`/unavailable/i.test(document.getElementById('live-motion-value').innerText) && /no pose/i.test(document.getElementById('tracking-pill').innerText)`);
  await wait(520);
  await evalJS(`window.smoke.missing = false`);
  await until(`/\u00b0/.test(document.getElementById('live-motion-value').innerText)`);
  await wait(600);
  const gap = await evalJS(`(() => {
    const c = document.getElementById('live-motion-chart'); const data = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    const columns = Array.from({length: c.width}, (_, x) => {
      for (let y = 0; y < c.height; y++) { const i = (y * c.width + x) * 4; if (data[i + 1] > 220 && data[i] < 145 && data[i + 3] > 200) return true; }
      return false;
    });
    return columns.reduce((runs, hit, i) => runs + (hit && !columns[i - 1] ? 1 : 0), 0);
  })()`);
  assert.ok(gap >= 2, `Curve must contain separate painted runs, got ${gap}`);
  const contrast = await evalJS(`(${measureContrast})(${JSON.stringify(focus.color)})`);
  for (const [item, ratio] of Object.entries(contrast)) {
    assert.ok(ratio >= (['focus', 'graphTrace'].includes(item) ? 3 : 4.5), `${item} contrast is ${ratio}:1`);
  }
  await evalJS(`document.querySelector('.capture-panel').scrollIntoView()`);
  await screenshot('live-desktop.png');
  await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
  const reduced = await evalJS(`({ matches: matchMedia('(prefers-reduced-motion: reduce)').matches,
    transition: getComputedStyle(document.getElementById('follow-layer')).transitionDuration,
    pulse: getComputedStyle(document.querySelector('.rec-pulse')).animationName })`);
  assert.deepEqual(reduced, { matches: true, transition: '0s', pulse: 'none' });
  const layouts = [];
  for (const width of [768, 375, 320]) {
    const dpr = width < 500 ? 2 : 1;
    await size(width, 740, dpr);
    // ResizeObserver resizes the backing canvas after CSS layout has settled.
    await until(`(() => { const c = document.getElementById('live-motion-chart'); return document.documentElement.clientWidth === ${width}
      && c.width === c.clientWidth * ${dpr}; })()`);
    const layout = await evalJS(`(() => {
      const stage = document.getElementById('video-stage').getBoundingClientRect();
      const graph = document.getElementById('live-motion-chart').getBoundingClientRect();
      const toolbar = document.querySelector('.stage-controls');
      return { width: document.documentElement.clientWidth, page: document.documentElement.scrollWidth,
        stage: Math.round(stage.width), right: Math.round(stage.right), height: Math.round(stage.height),
        graph: Math.round(graph.width), graphHeight: Math.round(graph.height), primary: stage.bottom < graph.top,
        toolbarFits: toolbar.scrollWidth <= toolbar.clientWidth,
        stopHeight: document.getElementById('stop-button').getBoundingClientRect().height,
        graphBackingRatio: document.getElementById('live-motion-chart').width / graph.width };
    })()`);
    assert.ok(layout.width === layout.page && layout.right <= width && layout.stage >= width * .85 &&
      layout.height >= 145 && layout.graph <= layout.stage && layout.graphHeight <= 180 && layout.primary && layout.toolbarFits,
      JSON.stringify(layout));
    if (width < 500) assert.ok(layout.stopHeight >= 44, `Touch stop target: ${layout.stopHeight}px`);
    assert.ok(Math.abs(layout.graphBackingRatio - dpr) < .015, `Graph uses device pixels at ${width}px`);
    layouts.push(layout);
  }
  await verifyAlignment(true, 1280, 720);
  await setMirror('off');
  await verifyAlignment(false, 1280, 720);
  await evalJS(`window.smoke.fixture.width = 640; window.smoke.fixture.height = 480`);
  await until(`document.getElementById('camera-video').videoHeight === 480`);
  await verifyAlignment(false, 640, 480);
  await evalJS(`document.querySelector('.capture-panel').scrollIntoView()`);
  await screenshot('live-phone.png');
  await evalJS(`document.querySelector('.live-motion').scrollIntoView()`);
  await screenshot('live-phone-graph.png');
  await evalJS(`window.smoke.frozen = true`);
  await until(`/no new camera frame/i.test(document.getElementById('tracking-pill').innerText) && /unavailable/i.test(document.getElementById('live-motion-value').innerText)`);
  const stalled = await evalJS(`document.getElementById('tracking-pill').innerText`);
  await evalJS(`document.getElementById('stop-button').focus()`);
  await key('Enter', 'Enter', 13);
  assert.match(await evalJS(`document.getElementById('live-motion-value').innerText`), /waiting.*camera/i);
  assert.equal(await evalJS('document.activeElement.id'), 'start-button', 'Stopping returns focus to Start camera');
  assert.equal(await evalJS(`document.getElementById('camera-video').srcObject`), null);
  assert.deepEqual(await evalJS('errors'), []);
  assert.deepEqual(await evalJS('Array.from(new Set(performance.getEntriesByType("resource").map(e => new URL(e.name).origin)))'), [origin]);
  const report = { browser, out, focus, status, stalled, alignment, gap, contrast, reduced, layouts };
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

// Loopback only. Requires a disposable Chrome with --use-fake-device-for-media-stream.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';

const debuggerOrigin = 'http://127.0.0.1:4742';
const origin = 'http://localhost:4173';
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const get = async path => (await fetch(debuggerOrigin + path, { signal: AbortSignal.timeout(5000) })).json();

async function connect(url) {
  assert.equal(new URL(url).origin, 'ws://127.0.0.1:4742');
  const ws = new WebSocket(url);
  const waiting = new Map();
  const events = new Map();
  let id = 0;
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
  });
  ws.addEventListener('message', ({ data }) => {
    const msg = JSON.parse(data);
    if (msg.method) return events.get(msg.method)?.(msg.params);
    const p = waiting.get(msg.id);
    if (!p) return;
    waiting.delete(msg.id);
    clearTimeout(p.timer);
    if (msg.error) p.reject(new Error(msg.error.message));
    else p.resolve(msg.result);
  });
  return {
    send(method, params = {}) {
      return new Promise((resolve, reject) => {
        const key = ++id;
        const timer = setTimeout(() => {
          waiting.delete(key);
          reject(new Error(`${method}: debugger timeout`));
        }, 60000);
        waiting.set(key, { resolve, reject, timer });
        ws.send(JSON.stringify({ id: key, method, params }));
      });
    },
    on(method, handler) { events.set(method, handler); },
    close() { ws.close(); },
  };
}

async function setup() {
  const el = id => document.getElementById(id);
  const message = () => el('app-message').textContent;
  const check = (ok, why) => { if (!ok) throw new Error(`${why}: ${message()}`); };
  async function until(fn, why, timeout = 9000) {
    const deadline = performance.now() + timeout;
    while (!(await fn())) {
      check(performance.now() < deadline, why);
      await new Promise(resolve => setTimeout(resolve, 40));
    }
  }
  const { defaultSessionStorage: storage } = await import('/src/sessions/session-storage.mjs');
  const { defaultVideoStore: videos } = await import('/src/sessions/video-store.mjs');
  const { SessionRecorder } = await import('/src/sessions/session-recorder.mjs');
  const { OverlayRenderer } = await import('/src/overlays/overlay-renderer.mjs');
  let ghostSet = false;
  const setGhostPose = OverlayRenderer.prototype.setGhostPose;
  OverlayRenderer.prototype.setGhostPose = function (landmarks) {
    ghostSet = Boolean(landmarks);
    return setGhostPose.call(this, landmarks);
  };
  let lastFrame = 0;
  // The fake camera test pattern contains no person. Exercise nonempty telemetry
  // payloads while leaving the real SDK and inference path running unchanged.
  const points = Array.from({ length: 33 }, (_, i) => ({ x: 0.3 + (i % 2) * 0.4, y: 0.12 + i * 0.02, z: 0, visibility: 1 }));
  const recordFrame = SessionRecorder.prototype.recordFrame;
  SessionRecorder.prototype.recordFrame = function (frame) {
    if (this.isRecording) lastFrame++;
    return recordFrame.call(this, { ...frame, landmarks: points, angles: { leftKnee: 120 } });
  };
  async function videoCount() {
    const db = await videos._getDB();
    check(db, 'IndexedDB unavailable');
    return new Promise((resolve, reject) => {
      const req = db.transaction('session_videos').objectStore('session_videos').count();
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(new Error('video count failed'));
    });
  }
  async function record(withVideo, expected, { viaCameraStop = false, duringSave = null } = {}) {
    const optIn = el('include-video');
    check(optIn && !optIn.checked && !optIn.disabled, 'video choice must be available and unchecked before every recording');
    if (withVideo) optIn.click();
    const prior = lastFrame;
    el('record-button').click();
    check(optIn.disabled, 'video choice still editable mid-recording');
    check(el('recording-kind').textContent.includes(withVideo ? 'VIDEO + TELEMETRY' : 'REC · TELEMETRY'), 'recording indicator does not disclose the active mode');
    await until(() => lastFrame >= prior + 12, 'no inference frames recorded');
    el(viaCameraStop ? 'stop-button' : 'record-button').click();
    duringSave?.();
    await until(() => expected.test(message()), 'wrong save outcome');
    if (!viaCameraStop) await until(() => !el('record-button').disabled, 'recording did not finalize');
  }
  async function remove(req, expected) {
    req.click();
    await until(() => expected.test(message()), 'wrong delete outcome');
  }
  window.pt13 = {
    async policy() {
      // Reserved test-only domain; no input data in the probe.
      let blocked = false;
      const checkPolicy = e => {
        if (e.effectiveDirective === 'connect-src' && e.blockedURI.startsWith('https://privacy-probe.test')) blocked = true;
      };
      document.addEventListener('securitypolicyviolation', checkPolicy);
      try {
        await fetch('https://privacy-probe.test/', { signal: AbortSignal.timeout(2000) }).catch(() => {});
        await until(() => blocked, 'page did not enforce external connection allowlist', 2000);
      } finally {
        document.removeEventListener('securitypolicyviolation', checkPolicy);
      }
      return true;
    },
    async start() {
      el('start-button').click();
      await until(() => !el('record-button').disabled, 'real pose model did not start', 42000);
      const tracks = el('camera-video').srcObject.getTracks().map(t => t.kind);
      check(tracks.length === 1 && tracks[0] === 'video', 'unexpected track inventory');
      check(storage.getIndex().length === 0 && await videoCount() === 0, 'camera start persisted a recording');
      return { tracks, defaultSavedSessions: 0, defaultSavedVideos: 0 };
    },
    async capture() {
      await record(false, /telemetry saved.*no camera video/i);
      const telemetry = storage.getIndex()[0];
      check(telemetry && !telemetry.hasVideo && await videoCount() === 0, 'default record saved video');
      await record(true, /telemetry and camera video saved/i);
      const filmed = storage.getIndex()[0];
      const blob = await videos.getVideo(filmed.id);
      check(filmed.hasVideo && blob?.size > 0 && await videoCount() === 1, 'opted-in video missing');
      check(el('replay-video').getAttribute('src')?.startsWith('blob:'), 'video did not load from a local blob');
      return { telemetryFrames: telemetry.frameCount, videoFrames: filmed.frameCount, videoBytes: blob.size, mime: blob.type };
    },
    async deleteCases() {
      const { id } = storage.getIndex()[0];
      const url = el('replay-video').getAttribute('src');
      el('compare-btn').click();
      el('set-ghost-btn').click();
      check(ghostSet, 'ghost reference could not be set');
      const transaction = IDBDatabase.prototype.transaction;
      IDBDatabase.prototype.transaction = function (...args) {
        if (args[1] === 'readwrite') throw new DOMException('Injected test denial', 'SecurityError');
        return transaction.apply(this, args);
      };
      try {
        await remove(el('delete-session-btn'), /video could not be deleted/i);
        check(storage.getSession(id) && await videos.getVideo(id), 'failed video delete removed the retry target');
      } finally {
        IDBDatabase.prototype.transaction = transaction;
      }
      const removeItem = Storage.prototype.removeItem;
      Storage.prototype.removeItem = function (key) {
        if (key === `kinelab_session_data_${id}`) throw new DOMException('Injected test denial', 'SecurityError');
        return removeItem.call(this, key);
      };
      try {
        await remove(el('delete-session-btn'), /session data could not be fully deleted/i);
        check(storage.getSession(id) && await videoCount() === 0, 'partial delete did not preserve the remaining telemetry for retry');
        check(!ghostSet && el('export-json-btn').disabled && !el('replay-video').hasAttribute('src'), 'partial delete retained stale replay or ghost state');
        await until(() => Array.from(document.querySelectorAll('.session-meta')).some(e => /video unavailable/i.test(e.textContent)), 'session list still claims deleted video is available', 2000);
      } finally {
        Storage.prototype.removeItem = removeItem;
      }
      const selector = el('session-select-top');
      selector.value = id;
      selector.dispatchEvent(new Event('change', { bubbles: true }));
      await until(() => !el('delete-session-btn').disabled, 'remaining telemetry cannot be selected for retry');
      await remove(el('delete-session-btn'), /session deleted from this browser/i);
      check(!storage.getSession(id) && !storage.getIndex().some(s => s.id === id) && await videoCount() === 0, 'deleted session is still present');
      check(!el('replay-video').hasAttribute('src') && el('timeline-scrubber').max === '0' && el('timeline-scrubber').disabled && el('export-json-btn').disabled && !el('compare-result').textContent && !ghostSet, 'stale replay or comparison UI');
      check(el('session-select-top').value === '', 'stale session selection');
      // Check revocation without making a request: assign the prior URL to a detached video.
      const probe = document.createElement('video');
      const rejected = new Promise(resolve => {
        probe.onerror = () => resolve(true);
        probe.onloadedmetadata = () => resolve(false);
      });
      probe.src = url;
      check(await rejected, 'previous replay blob URL still resolves');
      return { failedDeleteRetainedBoth: true, partialDeleteRetainedTelemetryForRetry: true, retryRemovedBoth: true, priorBlobURLRevoked: true, staleUI: false };
    },
    async quotas() {
      const put = IDBObjectStore.prototype.put;
      IDBObjectStore.prototype.put = function (...args) {
        const req = put.apply(this, args);
        if (this.name === 'session_videos') req.addEventListener('success', () => this.transaction.abort());
        return req;
      };
      try {
        await record(true, /telemetry saved.*video could not be saved/i, { duringSave() {
          el('clear-all-sessions-btn').click();
          check(/finish saving.*before deleting/i.test(message()), 'deletion raced an unfinished save');
        } });
        const latest = storage.getIndex()[0];
        check(!latest.hasVideo && storage.getSession(latest.id)?.videoMimeType === null && await videoCount() === 0, 'aborted video write left a phantom video');
      } finally {
        IDBObjectStore.prototype.put = put;
      }
      const set = Storage.prototype.setItem;
      const priorCount = storage.getIndex().length;
      Storage.prototype.setItem = function (key, value) {
        if (key.startsWith('kinelab_session_data_') && this.getItem(key) === null) {
          // Allow rollback of existing sessions, but make the new recording too large to save.
          if (!previousKeys.has(key)) throw new DOMException('Injected test quota', 'QuotaExceededError');
        }
        return set.call(this, key, value);
      };
      const previousKeys = new Set(Object.keys(localStorage));
      try {
        await record(true, /session could not be saved/i, { viaCameraStop: true });
        await until(async () => await videoCount() === 0, 'video orphaned after telemetry quota');
        check(storage.getIndex().length === priorCount && Object.keys(localStorage).filter(k => k.startsWith('kinelab_session_data_')).length === priorCount, 'quota changed existing sessions');
      } finally {
        Storage.prototype.setItem = set;
      }
      return { videoCommitAborted: true, telemetrySurvived: true, telemetryQuotaPreservedExisting: true, deleteDuringSaveRejected: true, orphanVideos: 0 };
    },
    async eviction() {
      const oldest = storage.getIndex().at(-1);
      check(await videos.saveVideo(oldest.id, new Blob(['test-only linked video'])), 'could not seed a linked blob for eviction');
      for (let i = storage.getIndex().length; i < 20; i++) {
        check(storage.saveSession({ id: `synthetic-${i}`, exerciseId: 'free', frames: [], frameCount: 0, durationMs: 0, finalReps: 0 }), 'could not seed synthetic session');
      }
      await record(false, /telemetry saved.*no camera video/i);
      check(storage.getIndex().length === 20 && !storage.getSession(oldest.id) && await videoCount() === 0, 'cap eviction left session data or video');
      return { cap: 20, evictedSessionAndVideo: true };
    },
    async clear() {
      const kept = storage.getIndex().length;
      check(kept === 20 && await videoCount() === 0, 'deleted video or session reappeared after reload');
      el('open-settings').click();
      document.querySelector('[data-tab=tab-privacy]').click();
      check(/telemetry.*excludes video/i.test(el('storage-estimate-label').textContent), 'storage label combines retention classes');
      check(await videos.saveVideo('synthetic-orphan', new Blob(['test-only placeholder'])), 'could not seed residual video');
      await remove(el('clear-all-sessions-btn'), /local sessions and.*videos cleared/i);
      check(storage.getIndex().length === 0 && await videoCount() === 0, 'clear all left persisted data');
      return { sessionsAfterReload: kept, clearedAll: true, clearedResidualVideo: true };
    },
  };
}

const info = await get('/json/version');
const browser = await connect(info.webSocketDebuggerUrl);
let page, context, downloadsDir;
const network = new Map();
const downloadEvents = [];
let phase = 'launch';
try {
  const { arguments: args } = await browser.send('Browser.getBrowserCommandLine');
  for (const flag of ['--use-fake-device-for-media-stream', '--remote-debugging-address=127.0.0.1']) assert(args.includes(flag), `required flag: ${flag}`);
  assert(args.some(arg => /--user-data-dir=.*pt13-chrome\./.test(arg)), 'disposable pt13 profile required');
  assert(process.env.TMPDIR, 'Hermes scratch directory required');
  downloadsDir = await mkdtemp(join(process.env.TMPDIR, 'pt13-downloads-'));
  ({ browserContextId: context } = await browser.send('Target.createBrowserContext'));
  const { targetId } = await browser.send('Target.createTarget', { url: 'about:blank', browserContextId: context });
  await browser.send('Browser.setPermission', { permission: { name: 'camera' }, setting: 'granted', origin, browserContextId: context });
  await browser.send('Browser.setDownloadBehavior', { behavior: 'allowAndName', downloadPath: downloadsDir, browserContextId: context, eventsEnabled: true });
  browser.on('Browser.downloadWillBegin', d => {
    downloadEvents.push({ guid: d.guid, type: d.suggestedFilename.split('.').at(-1), scheme: new URL(d.url).protocol, state: 'started' });
  });
  browser.on('Browser.downloadProgress', d => {
    const matched = downloadEvents.find(x => x.guid === d.guid);
    if (matched) matched.state = d.state;
  });
  page = await connect((await get('/json/list')).find(tab => tab.id === targetId).webSocketDebuggerUrl);
  const uncaught = [];
  page.on('Runtime.exceptionThrown', e => uncaught.push(e.exceptionDetails.text));
  page.on('Network.requestWillBeSent', ({ requestId, request, type }) => {
    const u = new URL(request.url);
    const external = /^https?:$/.test(u.protocol) && u.origin !== origin;
    const key = `${requestId}:${u.origin}${u.pathname}`;
    // Do not retain headers, raw payloads, URLs with query values, or synthetic landmarks.
    const ct = Object.entries(request.headers).find(([k]) => k.toLowerCase() === 'content-type')?.[1];
    const postBytes = request.postDataEntries?.reduce((n, e) => n + Buffer.from(e.bytes ?? '', 'base64').length, 0);
    network.set(key, {
      ...(external ? { origin: u.origin, path: u.pathname } : {}),
      external, query: Boolean(u.search), scheme: u.protocol, method: request.method, phase, type,
      body: Boolean(request.hasPostData), ...(ct ? { contentType: ct } : {}), ...(postBytes ? { postBytes } : {}),
    });
  });
  page.on('Network.responseReceived', ({ requestId, response }) => {
    const u = new URL(response.url);
    const entry = network.get(`${requestId}:${u.origin}${u.pathname}`);
    if (entry) entry.status = response.status;
  });
  page.on('Network.loadingFailed', ({ requestId, blockedReason }) => {
    if (!blockedReason) return;
    for (const [key, entry] of network) {
      if (key.startsWith(`${requestId}:`)) entry.blocked = blockedReason;
    }
  });
  await page.send('Page.enable');
  await page.send('Runtime.enable');
  await page.send('Network.enable');
  await page.send('Network.setCacheDisabled', { cacheDisabled: true });
  async function evalPage(expression) {
    const result = await page.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  }
  async function load() {
    await page.send('Page.navigate', { url: origin });
    for (let i = 0; i < 150; i++) {
      if (await evalPage('location.origin === "http://localhost:4173" && document.readyState === "complete"')) {
        await evalPage(`(${setup})()`);
        return;
      }
      await wait(50);
    }
    throw new Error('App did not load');
  }
  await load();
  phase = 'policy';
  const cspBlocksUnlistedOrigin = await evalPage('pt13.policy()');
  phase = 'model-start';
  const start = await evalPage('pt13.start()');
  phase = 'record';
  const capture = await evalPage('pt13.capture()');
  phase = 'export';
  await evalPage('document.getElementById("export-json-btn").click(); document.getElementById("export-csv-btn").click();');
  for (let i = 0; i < 100 && downloadEvents.filter(d => d.state === 'completed').length < 2; i++) await wait(50);
  assert.deepEqual(downloadEvents.map(d => d.type).sort(), ['csv', 'json']);
  const exports = [];
  for (const d of downloadEvents) {
    assert.equal(d.scheme, 'blob:');
    assert.equal(d.state, 'completed');
    assert.match(d.guid, /^[a-f0-9-]+$/i);
    const bytes = await readFile(join(downloadsDir, d.guid));
    if (d.type === 'json') {
      const output = JSON.parse(bytes);
      assert.equal(output.frames.length, capture.videoFrames);
      assert.equal(output.frames[0].landmarks.length, 33);
      assert(!('videoBlob' in output));
    } else {
      assert(bytes.toString().startsWith('elapsed_ms,elapsed_sec,'));
      assert(bytes.toString().includes(',120,'));
    }
    exports.push({ type: d.type, bytes: bytes.length, scheme: d.scheme });
  }
  phase = 'delete';
  const deletion = await evalPage('pt13.deleteCases()');
  for (const d of downloadEvents) assert((await readFile(join(downloadsDir, d.guid))).length > 0);
  deletion.downloadedCopiesRemain = true;
  phase = 'eviction';
  const eviction = await evalPage('pt13.eviction()');
  phase = 'quota';
  const quotas = await evalPage('pt13.quotas()');
  phase = 'reload-clear';
  await load();
  const clear = await evalPage('pt13.clear()');
  const entries = [...network.values()];
  const http = entries.filter(e => /^https?:$/.test(e.scheme));
  assert(http.filter(e => !e.external).every(e => e.method === 'GET' && !e.body));
  const external = http.filter(e => e.external);
  assert(external.some(e => e.origin === 'https://cdn.jsdelivr.net' && e.status === 200), 'no real SDK download');
  assert(external.some(e => e.origin === 'https://storage.googleapis.com' && e.status === 200), 'no real model download');
  assert(external.every(e => {
    if (e.blocked === 'csp' && !e.status) {
      return e.origin === 'https://privacy-probe.test' || e.origin === 'https://odml.pa.googleapis.com' && e.path === '/v1/log';
    }
    if (e.query || e.phase !== 'model-start') return false;
    if (e.origin === 'https://cdn.jsdelivr.net' && e.path.startsWith('/npm/@mediapipe/tasks-vision@1.2.3/')) return e.method === 'GET' && !e.body;
    if (e.origin === 'https://storage.googleapis.com' && e.path.startsWith('/mediapipe-models/pose_landmarker/')) return e.method === 'GET' && !e.body;
    return false;
  }), 'unexpected external method, destination, or payload class');
  assert.deepEqual(uncaught, []);
  console.log(JSON.stringify({ browser: info.Browser, source: 'Chromium fake camera; real SDK/model; synthetic telemetry injected at recorder boundary', start, capture, exports, deletion, eviction, quotas, clear,
    network: { cspBlocksUnlistedOrigin, localHTTPRequests: http.length - external.length, external, uncaught: uncaught.length } }, null, 2));
} catch (err) {
  console.error('Smoke phase:', phase, 'external request classes:', JSON.stringify([...network.values()].filter(e => e.external)));
  throw err;
} finally {
  page?.close();
  try {
    if (context) await browser.send('Target.disposeBrowserContext', { browserContextId: context });
  } finally {
    browser.close();
    if (downloadsDir) await rm(downloadsDir, { recursive: true, force: true });
  }
}

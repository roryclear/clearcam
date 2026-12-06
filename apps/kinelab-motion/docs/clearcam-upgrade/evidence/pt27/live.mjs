// PT 27 controlled Full/GPU observation through the real app. Never use an optical camera.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { isAbsolute } from 'node:path';
import { observe, openSocket, summarizeLive } from '../pt09/live-observer.mjs';

const [out] = process.argv.slice(2);
assert.ok(out, 'Usage: node live.mjs OUTPUT_JSON');
const debug = 'http://127.0.0.1:4732';
const origins = { pin: 'http://127.0.0.1:4734', post: 'http://127.0.0.1:4731' };
const sha256 = 'aa09643b36b8a41128c752c0b2cfcefdae5d9e043746d01c389f769fef43b635';
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
async function protocol(path, method = 'GET') {
  const response = await fetch(debug + path, { method });
  assert.ok(response.ok, `${path}: HTTP ${response.status}`);
  return response.json();
}
const version = await protocol('/json/version');
const browser = await openSocket(version.webSocketDebuggerUrl);
let gpu;
try {
  const { arguments: flags } = await browser.send('Browser.getBrowserCommandLine');
  const fileFlag = '--use-file-for-fake-video-capture=';
  const file = flags.find((flag) => flag.startsWith(fileFlag))?.slice(fileFlag.length);
  assert.ok(flags.includes('--use-fake-device-for-media-stream') && file && isAbsolute(file), 'Pinned fake camera required');
  assert.equal(createHash('sha256').update(await readFile(file)).digest('hex'), sha256, 'Fake camera digest');
  ({ gpu } = await browser.send('SystemInfo.getInfo'));
} finally {
  browser.close();
}
const record = {
  input: { kind: 'Chromium fake camera', sha256 }, focusEmulation: true,
  browser: { product: version.Browser, v8: version['V8-Version'], userAgent: version['User-Agent'],
    glRenderer: gpu.auxAttributes?.glRenderer ?? null, gpuCompositing: gpu.featureStatus?.gpu_compositing ?? null },
  cases: [],
};
const save = () => writeFile(out, JSON.stringify(record) + '\n');
for (const pair of [1, 2, 3, 4]) {
  const odd = pair % 2 === 1;
  for (const preset of odd ? ['adaptive', 'direct'] : ['direct', 'adaptive']) {
    for (const arm of odd ? ['pin', 'post'] : ['post', 'pin']) {
      const label = { pair, preset, arm };
      const target = await protocol('/json/new?about:blank', 'PUT');
      const socket = await openSocket(target.webSocketDebuggerUrl);
      try {
        await socket.send('Page.bringToFront');
        await socket.send('Emulation.setFocusEmulationEnabled', { enabled: true });
        const { errorText } = await socket.send('Page.navigate', { url: `${origins[arm]}/?input=${preset}` });
        assert.ok(!errorText, errorText);
        await sleep(800);
        const result = await socket.send('Runtime.evaluate', {
          expression: `(${observe})(4000, 10000, true, true)`, awaitPromise: true, returnByValue: true,
        });
        if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
        const row = result.result.value;
        assert.deepEqual(row.runtime, { model: 'full', delegate: 'GPU', preset });
        record.cases.push({ ...label, ...row, summary: summarizeLive(row) });
        await save();
        console.log(`${pair}/${preset}/${arm} ok`, JSON.stringify(record.cases.at(-1).summary));
      } catch (error) {
        record.cases.push({ ...label, error: error.message });
        await save();
        throw error;
      } finally {
        try { await fetch(`${debug}/json/close/${target.id}`); } finally { socket.close(); }
      }
    }
  }
}

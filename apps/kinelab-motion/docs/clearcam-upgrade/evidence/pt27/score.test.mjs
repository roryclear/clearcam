import assert from 'node:assert/strict';
import test from 'node:test';
import { clocks, pairedGate, resources, verifyOverlayWork } from './score.mjs';

test('four matched pairs are required; one repeat over 1.5 cannot hide in the median', () => {
  assert.equal(pairedGate([1, 1, 1], 1.10).status, 'not measured');
  assert.equal(pairedGate([0.99, 1, 1.01, 1.50], 1.10).status, 'pass');
  assert.equal(pairedGate([0.99, 1, 1.01, 1.51], 1.10).status, 'fail');
  assert.equal(pairedGate([1, 1, 1.20, 1.30], 1.10).median, 1.10);
  assert.equal(pairedGate([0.94, 0.94, 0.95, 1.01], 0.95, true).status, 'fail');
});

test('clocks are split and unsupported resource samples are null rather than zero', () => {
  assert.deepEqual(clocks([[40, 'presentation'], [10, 'capture'], [20, 'capture']]), {
    capture: { n: 2, p50: 10, p95: 20 }, presentation: { n: 1, p50: 40, p95: 40 },
  });
  assert.deepEqual(resources([{ startUtcMs: 0, endUtcMs: 2, browserRssMiB: 1 },
    { startUtcMs: 1, endUtcMs: 2, browserRssMiB: 30 }], 1, 2).rss, { n: 1, mean: 30, peak: 30 });
  assert.deepEqual(resources([], 0, 1).gpu, { n: 0, mean: null, peak: null });
});

test('overlay ledger balances offers, replacements, clears, consuming draws and carry', () => {
  const work = { carryIn: true, carryOut: false, offered: 11, superseded: 2, cleared: 1, drawn: 9, drawWithoutOffer: 0 };
  assert.equal(verifyOverlayWork(work, 9), true);
  assert.equal(verifyOverlayWork({ ...work, drawn: 10 }, 10), false);
  assert.equal(verifyOverlayWork(work, 8), false);
});

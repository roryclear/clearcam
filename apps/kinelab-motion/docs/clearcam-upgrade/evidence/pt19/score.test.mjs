import test from 'node:test';
import assert from 'node:assert/strict';
import { score } from './score.mjs';

const orders = [['direct', 'balanced'], ['balanced', 'direct'], ['direct', 'balanced'], ['balanced', 'direct']];
const size = (arm) => arm === 'direct' ? '640x480' : '480x360';
function fixture() {
  function clipPair(order, hasPose) {
    const count = hasPose ? 180 : 60;
    return order.map((preset) => ({ preset, model: 'full', delegate: 'CPU', staged: { [size(preset)]: count },
      frames: Array.from({ length: count }, (_, i) =>
        [i, i / 30, preset === 'direct' ? 50 : 40, 0.1, hasPose, hasPose ? 120 : null, hasPose ? 130 : null]) }));
  }
  function liveArm(preset) {
    return { runtime: { preset, model: 'full', delegate: 'GPU' }, staged: { [size(preset)]: 300 }, elapsedMs: 10000,
      source: { width: 640, height: 480, frameRate: 30, videoWidth: 640, videoHeight: 480 },
      viewport: [1000, 750, 1], hidden: false, teardown: true, detected: 300, drops: [],
      playback: { totalFrames: 300, droppedFrames: 0 }, inference: Array(300).fill(10), render: Array(600).fill(0),
      landmarks: Array(300).fill([15, 'capture']), overlay: Array(300).fill([22, 'capture']) };
  }
  return { clip: orders.map((order) => clipPair(order, true)), negative: clipPair(orders[0], false), live: orders.flatMap((order) => order.map(liveArm)) };
}

test('detects a primary p95 no-win despite identical output coverage', () => {
  const input = fixture();
  for (const pass of input.clip.flat().filter((p) => p.preset === 'balanced')) {
    for (const frame of pass.frames) frame[2] = 49;
  }
  assert.equal(score(input).status, 'retain');
  assert.deepEqual(score(input).failures, ['primary-cpu-p95']);
});

test('does not credit speed if a single knee loses useful samples', () => {
  const input = fixture();
  for (const frame of input.clip[0][1].frames.slice(0, 5)) frame[6] = null;
  const result = score(input);
  assert.equal(result.status, 'retain');
  assert.equal(result.clip[0].angles.right.aOnly, 5);
  assert.ok(result.failures.includes('clip-1-right-quality'));
});

test('counts a detector false positive against the negative control', () => {
  const input = fixture();
  input.negative[1].frames[0][4] = true;
  assert.deepEqual(score(input).failures, ['negative-control']);
});

test('rejects an unmatched media schedule rather than returning a measured no-win', () => {
  const input = fixture();
  input.clip[0][1].frames[20][1] += 0.001;
  assert.throws(() => score(input), /schedule/);
});

test('rejects different or mixed live clocks instead of pooling them', () => {
  const input = fixture();
  input.live[1].overlay[2] = [22, 'callback'];
  assert.throws(() => score(input), /clock/);
});

test('requires teardown and never equates an engineering pass with release', () => {
  const input = fixture();
  assert.equal(score(input).status, 'engineering-screen-pass-only');
  input.live[1].teardown = false;
  assert.deepEqual(score(input).failures, ['live-1-teardown']);
});

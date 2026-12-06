import test from 'node:test';
import assert from 'node:assert/strict';
import { compareSessions } from '../src/sessions/session-compare.mjs';
import { alignedSessions } from './fixtures/aligned-sessions.mjs';

const compare = ([a, b], mode = 'time', joint = 'leftKnee') => compareSessions(a, b, joint, mode);

test('time comparison maps verified offset to both chart values and exact video positions at unequal rates', () => {
  const r = compare(alignedSessions());
  assert.equal(r.reason, null);
  assert.equal(r.extent, 800);
  assert.equal(r.meanDeltaDeg, 6);
  assert.equal(r.maxDeltaDeg, 6);
  assert.deepEqual(r.at(125), {
    position: 125,
    a: { timeMs: 225, videoTimeMs: 225, angle: 135 },
    b: { timeMs: 325, videoTimeMs: 425, angle: 141 },
  });
  assert.equal(r.at(-1), null);
  assert.equal(r.at(801), null);
});

test('phase comparison uses independent turn landmarks despite unequal outbound and return speeds', () => {
  const r = compare(alignedSessions('phase'), 'phase');
  assert.equal(r.reason, null);
  assert.equal(r.extent, 100);
  assert.deepEqual(r.at(75), {
    position: 75,
    a: { timeMs: 700, videoTimeMs: 700, angle: 120 },
    b: { timeMs: 1020, videoTimeMs: 1120, angle: 126 },
  });
  assert.deepEqual([r.at(50).a.timeMs, r.at(50).b.timeMs], [500, 800]);
  assert.equal(r.meanDeltaDeg, null, 'phase stretching is illustrative, not quantitative time matching');
});

test('an explicit missing sample breaks the chart and the matched angle while both videos still seek', () => {
  const r = compare(alignedSessions('time', { missing: [[240, 240]] }));
  assert.equal(r.reason, null);
  assert.equal(r.coverage, 0.9);
  assert.equal(r.at(220).b.angle, null, 'even a 40 ms bracket may not skip an explicit null');
  assert.equal(r.at(240).b.videoTimeMs, 540);
  assert.equal(r.at(280).b.angle, 110);
  assert.ok(r.charts.b.some(f => f.timeMs > 200 && f.timeMs < 280 && f.angles.leftKnee === null));
});

test('a missing interval without an explicit sentinel is not bridged', () => {
  const r = compare(alignedSessions('time', { missing: [[240, 240, 'omitted']] }));
  assert.equal(r.reason, null);
  assert.equal(r.coverage, 0.9);
  assert.equal(r.at(240).b.angle, null);
});

test('low common-window overlap is refused even when each individual trace is complete', () => {
  const sessions = alignedSessions();
  sessions[1].alignment.time.anchors.forEach(anchor => { anchor[1] += 700; });
  const r = compare(sessions);
  assert.equal(r.reason, 'low-overlap');
  assert.equal(r.meanDeltaDeg, null);
  assert.equal(r.at, undefined);
});

test('low paired coverage is refused rather than pairing surviving samples by index', () => {
  const r = compare(alignedSessions('time', { missing: [[200, 440, 'omitted']] }));
  assert.equal(r.reason, 'low-coverage');
  assert.equal(r.maxDeltaDeg, null);
});

test('alignment rejects inconsistent clock evidence instead of fitting the movement trace', () => {
  const sessions = alignedSessions();
  sessions[1].alignment.time.anchors[1][1] += 40;
  assert.equal(compare(sessions).reason, 'unverified-time');
  sessions[1].alignment.time.anchors[1][1] -= 40;
  sessions[1].alignment.time.clockId = 'unrelated-clock';
  assert.equal(compare(sessions).reason, 'unverified-time');
});

test('a checked affine time map permits clock drift without substituting speed normalization', () => {
  const sessions = alignedSessions();
  sessions[1].alignment.time.anchors = [[200, 500], [600, 906], [1000, 1312]];
  const r = compare(sessions);
  assert.equal(r.reason, null);
  assert.equal(r.at(406).b.timeMs, 600);
});

test('phase comparison refuses missing, reversed or unobserved phase anchors', () => {
  const sessions = alignedSessions('phase');
  const metadata = sessions[1].alignment.phase;
  delete sessions[1].alignment.phase;
  assert.equal(compare(sessions, 'phase').reason, 'unverified-phase');
  sessions[1].alignment.phase = { ...metadata, anchors: { ...metadata.anchors, turn: 199 } };
  assert.equal(compare(sessions, 'phase').reason, 'unverified-phase');
  assert.equal(compare(alignedSessions('phase', { missing: [[600, 600]] }), 'phase').reason, 'unverified-phase');
});

test('an unverified video clock suppresses only that video anchor; telemetry-only sessions need no video clock', () => {
  const sessions = alignedSessions();
  sessions[0].hasVideo = false;
  delete sessions[0].alignment.videoAnchors;
  sessions[1].alignment.videoAnchors[1][1] += 40;
  const r = compare(sessions);
  assert.equal(r.reason, null);
  assert.deepEqual(r.at(125), {
    position: 125,
    a: { timeMs: 225, videoTimeMs: null, angle: 135 },
    b: { timeMs: 325, videoTimeMs: null, angle: 141 },
  });
});

test('different task, side, view, source, convention, config, joint or unknown provenance cannot produce a match', () => {
  for (const field of ['side', 'view', 'source', 'convention', 'config', 'joint']) {
    const sessions = alignedSessions();
    sessions[1].alignment.measurement[field] = 'different';
    assert.equal(compare(sessions).reason, 'incompatible-measurement', field);
  }
  const sessions = alignedSessions();
  sessions[1].exerciseId = 'lunge';
  assert.equal(compare(sessions).reason, 'incompatible-measurement');
  const legacy = { ...sessions[1], alignment: undefined };
  assert.equal(compare([sessions[0], legacy]).meanDeltaDeg, null);
});

test('non-monotonic recorded times are not silently sorted or paired', () => {
  const sessions = alignedSessions();
  sessions[1].frames[5].timeMs = sessions[1].frames[4].timeMs;
  assert.equal(compare(sessions).reason, 'invalid-timeline');
});

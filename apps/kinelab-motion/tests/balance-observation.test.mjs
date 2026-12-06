import test from 'node:test';
import assert from 'node:assert/strict';
import { SingleLegBalanceExercise } from '../src/exercises/balance-exercise.mjs';
import { advanceMeasuredExercise } from '../src/exercises/measured-exercise.mjs';
import { balanceTraces, stanceFrame } from '../teaching/balance-traces.mjs';

const exercise = new SingleLegBalanceExercise();
function run(frames) {
  let state = exercise.createState();
  return frames.map(frame => state = frame.reset ? exercise.reset(state) : exercise.update(state, frame));
}
const lesson = id => run(balanceTraces[id].frames);
const values = state => [state.status, state.stanceLeg, state.currentHoldSec, state.lastHoldSec, state.bestHoldSec];

// The fixture raises one foot at 100 ms and last shows it raised at 3100 ms.
// The 3200 ms return brackets, but does not itself contribute to, that interval.
test('times only consecutive raised-foot samples on the same anatomical side', t => {
  const observed = lesson('foot-return').slice(1, -1);
  assert.deepEqual(values(observed[0]), ['holding', 'right', 0, null, 0]);
  assert.deepEqual(values(observed.at(-1)), ['holding', 'right', 3, null, 3]);
  t.diagnostic(JSON.stringify({ trace: 'foot-return', referenceMs: [100, 3100], observedSec: observed.at(-1).currentHoldSec }));
});

test('visibly returned foot ends timing without adding the return interval', t => {
  const returned = lesson('foot-return').at(-1);
  assert.deepEqual(values(returned), ['foot-return', null, null, 3, 3]);
  t.diagnostic(JSON.stringify({ trace: 'foot-return', returnSampleMs: 3200, recordedSec: returned.lastHoldSec }));
});

for (const [id, reason] of [['occlusion', 'landmarks-unusable'], ['hidden-support', 'support-unobserved'],
  ['support-touch', 'support-touch'], ['tilt', 'camera-tilt'], ['wrong-view', 'camera-view']]) {
  test(`${id} clears the timer and requires a new visible two-foot start`, t => {
    const observed = lesson(id);
    assert.deepEqual(values(observed[2]), ['holding', 'right', .1, null, .1]);
    assert.deepEqual(values(observed[3]), [reason, null, null, null, null]);
    assert.deepEqual(values(observed[4]), ['awaiting-start', null, null, null, null]);
    assert.deepEqual(values(observed[7]), ['holding', 'left', .1, null, .1]);
    assert.deepEqual(values(observed[8]), ['foot-return', null, null, .1, .1]);
    t.diagnostic(JSON.stringify({ trace: id, excludedSampleMs: [300, 400], reason: observed[3].status,
      beforeSec: observed[2].currentHoldSec, afterSec: observed[8].lastHoldSec }));
  });
}

for (const [label, options, reason] of [
  ['unknown view', { view: undefined }, 'camera-view'],
  ['unverified level', { tilt: null }, 'camera-tilt'],
  ['pitch', { tilt: { rollDeg: 0, pitchDeg: -8 } }, 'camera-tilt'],
  ['camera movement', { fixed: false }, 'camera-moved'],
  ['floor crop', { floorVisible: false }, 'support-unobserved'],
  ['lost pose', { trackingQuality: 'lost' }, 'tracking-lost'],
  ['ankle clipped', { landmarks: points => { points[27].y = 1.02; } }, 'landmarks-unusable'],
  ['landmark without confidence', { landmarks: points => { points[28] = { x: .40, y: .86 }; } }, 'landmarks-unusable'],
  ['heel below confidence', { landmarks: points => { points[29].presence = .2; } }, 'landmarks-unusable'],
  ['hand hidden', { landmarks: points => { points[15] = null; } }, 'landmarks-unusable'],
  ['stale pose', { landmarks: points => { points[27].wasOutlier = true; } }, 'landmarks-unusable'],
  ['conflicting foot evidence', { feet: 'down' }, 'foot-uncertain'],
  ['unobserved foot return', { feet: undefined }, 'foot-uncertain'],
  ['subthreshold raised foot', { landmarks: points => { points[27].y = .84; } }, 'foot-uncertain'],
  ['raised ankle but level toe', { landmarks: points => { points[31].y = .89; } }, 'foot-uncertain'],
]) {
  test(`censors ${label} instead of inferring stance or contact`, () => {
    const frames = [stanceFrame(0), stanceFrame(100, 'left-up'), stanceFrame(200, 'left-up'), stanceFrame(300, 'left-up', options)];
    assert.deepEqual(values(run(frames).at(-1)), [reason, null, null, null, null]);
  });
}

for (const [name, timestamp] of [['missing interval', 601], ['duplicate sample', 200], ['backwards clock', 190], ['nonfinite clock', NaN]]) {
  test(`does not bridge ${name}`, () => {
    const frames = [stanceFrame(0), stanceFrame(100, 'left-up'), stanceFrame(200, 'left-up'), stanceFrame(timestamp, 'left-up'),
      stanceFrame(700, 'left-up'), stanceFrame(800), stanceFrame(900, 'left-up'), stanceFrame(1000, 'left-up')];
    const observed = run(frames);
    assert.deepEqual(values(observed[3]), ['time-gap', null, null, null, null]);
    assert.equal(observed[4].currentHoldSec, null);
    assert.equal(observed.at(-1).currentHoldSec, .1);
  });
}

test('a leg swap without a visible two-foot start never starts a new hold', () => {
  const observed = run([stanceFrame(0), stanceFrame(100, 'left-up'), stanceFrame(200, 'right-up'), stanceFrame(300, 'right-up')]);
  assert.deepEqual(values(observed[2]), ['leg-switched', null, null, null, null]);
  assert.deepEqual(values(observed[3]), ['awaiting-start', null, null, null, null]);
});

test('a single raised sample followed by return does not publish a zero-duration hold', () => {
  const observed = run([stanceFrame(0), stanceFrame(100, 'left-up'), stanceFrame(200)]);
  assert.equal(observed.at(-1).lastHoldSec, null);
});

test('a newly unobservable setup also removes previously completed timing', () => {
  const observed = run([...balanceTraces['foot-return'].frames, stanceFrame(3300, 'down', { floorVisible: false })]);
  assert.equal(observed.at(-2).lastHoldSec, 3);
  assert.deepEqual(values(observed.at(-1)), ['support-unobserved', null, null, null, null]);
});

test('reset clears active and completed timing and will not resume mid-hold', t => {
  const observed = lesson('reset');
  assert.deepEqual(values(observed[3]), ['waiting', null, null, null, null]);
  assert.deepEqual(values(observed[4]), ['awaiting-start', null, null, null, null]);
  assert.deepEqual(values(observed.at(-1)), ['foot-return', null, null, .1, .1]);
  assert.deepEqual(values(exercise.reset(lesson('foot-return').at(-1))), ['waiting', null, null, null, null]);
  t.diagnostic(JSON.stringify({ trace: 'reset', resetSec: observed[3].bestHoldSec, recoveredSec: observed.at(-1).lastHoldSec }));
});

test('live exercise integration withholds timing even with uninterrupted good poses', () => {
  let state = exercise.createState();
  for (const [timeMs, pose] of [[0, 'down'], [100, 'left-up'], [200, 'left-up']]) {
    const result = advanceMeasuredExercise(exercise, state, { context: { timeMs, width: 640, height: 480 },
      landmarks: stanceFrame(timeMs, pose).landmarks, angles: {}, counterReason: null, counterSide: null });
    state = result.state;
    assert.equal(result.paused, true);
    assert.match(result.guidance, /live.*timing.*unavailable/i);
    assert.deepEqual(exercise.getTelemetry(state), []);
  }
});

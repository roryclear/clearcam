import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ShoulderAbductionExercise } from '../src/exercises/shoulder-abduction-exercise.mjs';
import { JOINTS as J } from '../src/biomechanics/landmark-indices.mjs';

// Ideal, unmirrored non-square source. The person faces the lens: anatomical left
// is image right. Expected angles below come from the constructed rays, not app math.
const exercise = new ShoulderAbductionExercise();
function trial(side = 'left', peak = 105) {
  const width = 640, height = 480;
  const frames = [10, 10, 10, 45, peak, peak, 55, 10, 10, 10].map((angle, i) => {
    const landmarks = Array(33).fill(null);
    const worldLandmarks = Array(33).fill(null);
    const put = (index, px, py) => {
      landmarks[index] = { x: px / width, y: py / height, visibility: 1, presence: 1 };
      worldLandmarks[index] = { x: px / 300, y: py / 300, z: 0, visibility: 1, presence: 1 };
    };
    for (const arm of ['left', 'right']) {
      const direction = arm === 'left' ? 1 : -1;
      const x = 320 + direction * 60;
      const rad = (arm === side ? angle : 5) * Math.PI / 180;
      put(J[`${arm}Shoulder`], x, 190);
      put(J[`${arm}Hip`], x, 350);
      put(J[`${arm}Elbow`], x + direction * 105 * Math.sin(rad), 190 + 105 * Math.cos(rad));
    }
    return { timeMs: i * 100, landmarks, worldLandmarks };
  });
  return { side, posture: 'standing', view: 'front', setupId: 'synthetic-front', width, height, frames };
}

const observe = input => exercise.observeTeachingTrial?.(input) ?? {};
const compare = (a, b) => exercise.compareTeachingTrials?.(a, b);

function withhold(input, reason, index) {
  const result = observe(input);
  assert.equal(result.reason, reason);
  assert.equal(result.summary, null);
  if (index !== undefined) assert.equal(result.frameIndex, index);
  return result;
}

test('a full rest → peak → return measures projected excursion without requiring overhead reach', () => {
  const result = observe(trial());
  assert.equal(result.reason, null);
  assert.equal(result.view, 'front');
  assert.deepEqual(result.summary, { restDeg: 10, peakDeg: 105, excursionDeg: 95, peakIndex: 4 });
});

test('a cropped peak elbow withholds the entire attempt instead of borrowing the opposite side', () => {
  const input = trial();
  input.frames[4].landmarks[J.leftElbow].x = 1.01;
  withhold(input, 'clipped', 4);
});

test('a low-confidence frame cannot donate an extremum even if tracking recovers next frame', () => {
  const input = trial();
  input.frames[5].landmarks[J.leftElbow].visibility = 0.2;
  withhold(input, 'low-confidence', 5);
});

test('a truncated trace does not publish degrees on the first return frame', () => {
  const input = trial();
  input.frames.length = 8;
  withhold(input, 'return-unobserved', 7);
});

test('an isolated peak spike is not reported as a supported extremum', () => {
  const input = trial();
  input.frames[5] = { ...input.frames[6], timeMs: 500 };
  withhold(input, 'peak-unobserved', 4);
});

test('a discontinuous clock withholds the result even if all landmarks are visible', () => {
  const input = trial();
  input.frames.slice(5).forEach(frame => { frame.timeMs += 500; });
  withhold(input, 'time-gap', 5);
});

test('the selected anatomical side cannot change to whichever arm is higher', () => {
  const input = trial('right', 80);
  input.side = 'left';
  withhold(input, 'other-arm-moving', 3);
});

test('comparable completed trials retain anatomical labels regardless of comparison order', () => {
  const left = observe(trial('left', 105));
  const right = observe(trial('right', 80));
  assert.deepEqual(compare(right, left), { left: left.summary, right: right.summary });
  assert.equal(left.summary.excursionDeg, 95);
  assert.equal(right.summary.excursionDeg, 70);
});

test('a single valid side never produces a paired left/right summary', () => {
  const input = trial('right');
  input.frames[4].landmarks[J.rightElbow] = null;
  const right = withhold(input, 'missing-landmark', 4);
  const left = observe(trial());
  assert.equal(compare(left, right), null);
  assert.equal(compare(left, left), null);
});

test('completed opposite sides from different setups are not compared', () => {
  const right = observe({ ...trial('right'), setupId: 'different-camera' });
  assert.ok(right.summary);
  assert.equal(compare(observe(trial()), right), null);
});

test('a medial arm raise is not reported as lateral abduction', () => {
  const input = trial();
  const shoulderX = input.frames[4].landmarks[J.leftShoulder].x;
  input.frames[4].landmarks[J.leftElbow].x = 2 * shoulderX - input.frames[4].landmarks[J.leftElbow].x;
  withhold(input, 'not-lateral', 4);
});

test('starting mid-raise does not supply an observed rest', () => {
  const input = trial();
  input.frames = input.frames.slice(3);
  withhold(input, 'rest-unobserved', 0);
});

test('a clip with a new excursion after return is not one comparable trial', () => {
  const input = trial();
  const second = trial().frames.slice(3).map(frame => ({ ...frame, timeMs: frame.timeMs + 700 }));
  input.frames.push(...second);
  withhold(input, 'multiple-raises', 7);
});

test('front-facing torso does not override an out-of-plane upper-arm cue', () => {
  const input = trial();
  input.frames[4].worldLandmarks[J.leftElbow].z = 0.4;
  withhold(input, 'out-of-plane', 4);
});

test('a known oblique torso or unobservable depth cue cannot yield a front ROM number', () => {
  const oblique = trial();
  oblique.frames[4].worldLandmarks[J.leftShoulder].z = 0.3;
  oblique.frames[4].worldLandmarks[J.leftHip].z = 0.3;
  withhold(oblique, 'view-unverified', 4);
  const unknown = trial();
  unknown.frames[4].worldLandmarks[J.leftElbow] = null;
  withhold(unknown, 'plane-unverified', 4);
});

for (const posture of ['seated', 'supine']) {
  test(`${posture} is not treated as verified standing ROM`, () => {
    withhold({ ...trial(), posture }, 'posture-unverified');
  });
}

test('a declared side view does not qualify as the frontal abduction workflow', () => {
  withhold({ ...trial(), view: 'side' }, 'view-unverified');
});

test('visible trunk change is reported separately from the observed arm-to-trunk angle', () => {
  const input = trial();
  assert.equal(observe(input).trunkMotionObserved, false);
  for (const i of [4, 5]) {
    input.frames[i].landmarks[J.leftHip].x += 32 / input.width;
    input.frames[i].landmarks[J.rightHip].x += 32 / input.width;
  }
  const result = observe(input);
  assert.equal(result.trunkMotionObserved, true);
  assert.deepEqual(result.summary, { restDeg: 10, peakDeg: 93.69, excursionDeg: 83.69, peakIndex: 4 });
  assert.equal(compare(result, observe(trial('right'))), null);
});

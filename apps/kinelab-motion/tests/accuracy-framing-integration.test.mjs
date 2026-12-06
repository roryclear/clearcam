import test from 'node:test';
import assert from 'node:assert/strict';
import { validateSettings, DEFAULT_SETTINGS } from '../src/settings/settings-schema.mjs';
import { getJointAngles, getJointAngles3D, trackingStatus } from '../src/biomechanics/angle-calculations.mjs';
import { defaultFramingAssistant } from '../src/tracking/framing-assistant.mjs';
import { ViewOrientationEstimator } from '../src/biomechanics/view-orientation.mjs';
import { selectFrameTime } from '../src/tracking/frame-clock.mjs';
import { offlineSessionFrames } from '../src/sessions/offline-analysis.mjs';

const pt2D = (x, y, visibility = 0.99) => ({ x, y, visibility, presence: 0.99 });
const pt3D = (x, y, z, visibility = 0.99) => ({ x, y, z, visibility, presence: 0.99 });

test('setup view reports the current torso evidence, not the smoothed Auto yaw', () => {
  const estimator = new ViewOrientationEstimator();
  const torso = (x, z, hipX = x, hipZ = z) => Object.assign(Array(33).fill(null), {
    11: pt3D(0, 0, 0), 12: pt3D(x, 0, z), 23: pt3D(0, 0.5, 0), 24: pt3D(hipX, 0.5, hipZ),
  });
  const side = estimator.update(torso(0.015, 0.3), 100);
  assert.equal(side.setupView?.view, 'side');
  assert.equal(side.setupView.nearSide, 'left');
  const turn = estimator.update(torso(0.16, 0.277), 133); // 30° away from side
  assert.ok(turn.yawDeg < 20, 'legacy yaw still lags the turn');
  assert.equal(turn.setupView.view, 'oblique');
  const frontOblique = estimator.update(torso(0.277, 0.16), 166); // 30° away from front
  assert.equal(frontOblique.setupView.view, 'oblique');
  const front = estimator.update(torso(0.3, 0), 199);
  assert.equal(front.setupView.view, 'front');
  assert.equal(front.setupView.nearSide, null);
  assert.equal(estimator.update(torso(0, -0.3), 232).setupView.nearSide, 'right');
  const twist = estimator.update(torso(0.3, 0, 0, 0.3), 265);
  assert.equal(twist.setupView.issue, 'torso-disagreement');
  const crossed = estimator.update(torso(0.015, 0.3, 0.015, -0.3), 298);
  assert.equal(crossed.setupView.issue, 'side-disagreement');
  assert.equal(crossed.setupView.nearSide, null);
  const partial = torso(0.015, 0.3);
  partial[24] = null;
  assert.equal(estimator.update(partial, 331).setupView.issue, 'partial-torso');
  assert.equal(estimator.update(torso(0, 0.3), 331).setupView.view, 'unknown', 'duplicate time is not fresh evidence');
  assert.equal(estimator.update(null, 364).setupView.nearSide, null);
});

test('a missing torso clears yaw instead of lending the previous view to the next pose', () => {
  const estimator = new ViewOrientationEstimator();
  const torso = (x, z) => Object.assign(Array(33).fill(null), { 11: pt3D(0, 0, 0), 12: pt3D(x, 0, z) });
  assert.equal(estimator.update(torso(0, 0.3), 100).yawDeg, 0);
  assert.equal(estimator.update(null, 133).yawDeg, null);
  assert.equal(estimator.update(torso(0.3, 0), 166).yawDeg, 90);
});

test('setup readiness requires three fresh compatible frames after interruption or confirmation change', async () => {
  const { MeasurementGate } = await import('../src/tracking/measurement-gate.mjs');
  const gate = new MeasurementGate();
  const pose = Array.from({ length: 33 }, () => pt2D(0.5, 0.3));
  let frameId = 0;
  const sample = (overrides = {}, issue = null) => gate.update({
    context: { streamEpoch: 1, frameId: ++frameId, timeMs: frameId * 33, clock: 'capture', width: 640, height: 480, issue },
    observedLandmarks: pose, landmarks: pose, mode: '2d', exerciseId: 'shoulder_abduction', quality: 'good',
    framing: { readiness: { state: 'ready', expectedView: 'front', side: 'left', level: 'sensor', viewEvidence: 'model', ...overrides } },
  }).setup;
  assert.equal(sample()?.state, 'checking');
  assert.equal(sample().state, 'checking');
  assert.equal(sample().state, 'ready');
  assert.equal(sample({}, 'invalid-time').state, 'unavailable');
  assert.equal(sample().state, 'checking');
  assert.equal(sample().state, 'checking');
  assert.equal(sample().state, 'ready');
  assert.equal(sample({ side: 'right' }).state, 'checking');
  assert.equal(sample({ side: 'right', state: 'adjust' }).state, 'adjust');
  assert.equal(sample({ side: 'right' }).state, 'checking');
});

test('a duplicate capture timestamp is marked invalid even though inference needs monotonic time', () => {
  const frame = selectFrameTime(133, { captureTime: 100 }, 100);
  assert.ok(frame.timeMs > 100);
  assert.equal(frame.issue, 'invalid-time');
});

test('offline analysis leaves a recorded withheld angle missing rather than filling it', () => {
  const frames = [180, null, 90].map((leftKnee, i) => ({ timeMs: 33 * i, angles: { leftKnee }, rawAngles: { leftKnee } }));
  assert.deepEqual(offlineSessionFrames(frames).frames.map(f => f.angles.leftKnee), [180, null, 90]);
});

test('side-on readings stay missing when the camera-side limb is ambiguous or unavailable', async () => {
  const { MeasurementGate } = await import('../src/tracking/measurement-gate.mjs');
  const gate = new MeasurementGate();
  const points = Array.from({ length: 33 }, () => pt2D(0.5, 0.25));
  for (const i of [23, 24]) points[i] = pt2D(0.5, 0.4);
  for (const i of [25, 26]) points[i] = pt2D(0.5, 0.6);
  for (const i of [27, 28]) points[i] = pt2D(0.5, 0.8);
  let frameId = 0;
  const sample = (observedLandmarks, landmarks = observedLandmarks) => gate.update({
    context: { streamEpoch: 1, frameId: ++frameId, timeMs: frameId * 33, clock: 'capture', width: 640, height: 480 },
    observedLandmarks, landmarks, view: { yawDeg: 5, observedYawDeg: 5 }, mode: '2d', exerciseId: 'squat', quality: 'good',
  });
  const ambiguous = sample(points);
  assert.equal(ambiguous.joints.leftKnee.reason, 'ambiguous-side');
  assert.equal(ambiguous.joints.rightKnee.value, null);
  assert.equal(ambiguous.counterReason, 'ambiguous-side');

  const leftNear = points.map((p, i) => [24, 26, 28].includes(i) ? { ...p, visibility: 0.81 } : p);
  assert.equal(sample(leftNear).joints.leftKnee.reason, 'recovering');
  assert.equal(sample(leftNear).angles.leftKnee, null);
  const recovered = sample(leftNear);
  assert.equal(recovered.angles.leftKnee, 180);
  assert.equal(recovered.joints.rightKnee.reason, 'far-side');
  assert.equal(recovered.counterSide, 'left');

  const held = leftNear.map((p, i) => i === 27 ? { ...p, wasOutlier: true } : p);
  assert.equal(sample(leftNear, held).joints.leftKnee.reason, 'stale-landmark');
  const noSubstitute = sample(leftNear.map((p, i) => i === 27 ? { ...p, y: 1.1 } : p));
  assert.equal(noSubstitute.joints.leftKnee.reason, 'clipped');
  assert.equal(noSubstitute.angles.rightKnee, null);
  assert.notEqual(noSubstitute.counterReason, null);
  const rightNear = points.map((p, i) => [23, 25, 27].includes(i) ? { ...p, visibility: 0.81 } : p);
  for (let i = 0; i < 4; i++) {
    const switched = sample(rightNear);
    assert.equal(switched.joints.rightKnee.value, null, 'a confidence reversal is not permission to switch legs');
    assert.equal(switched.counterReason, 'ambiguous-side');
  }
});

test('a fresh but collapsed raw joint cannot be rescued by filter history', async () => {
  const { MeasurementGate } = await import('../src/tracking/measurement-gate.mjs');
  const gate = new MeasurementGate();
  const poses = Array.from({ length: 33 }, () => pt2D(0.5, 0.2));
  poses[23] = pt2D(0.5, 0.4); poses[25] = pt2D(0.5, 0.6); poses[27] = pt2D(0.5, 0.8);
  let frameId = 0;
  const send = observedLandmarks => gate.update({
    context: { streamEpoch: 1, frameId: ++frameId, timeMs: frameId * 33, clock: 'capture', width: 640, height: 480 },
    observedLandmarks, landmarks: poses, mode: '2d', quality: 'good',
  });
  send(poses); send(poses);
  assert.equal(send(poses).joints.leftKnee.value, 180);
  const collapsed = poses.slice();
  collapsed[27] = collapsed[25];
  assert.deepEqual(send(collapsed).joints.leftKnee, { value: null, reason: 'geometry', source: null });
});

test('an exercise requires three compatible observations after a view interruption', async () => {
  const { MeasurementGate } = await import('../src/tracking/measurement-gate.mjs');
  const gate = new MeasurementGate();
  const poses = Array.from({ length: 33 }, () => pt2D(0.5, 0.2));
  for (const s of [0, 1]) {
    poses[13 + s] = pt2D(0.4 + s * 0.2, 0.3);
    poses[23 + s] = pt2D(0.4 + s * 0.2, 0.5);
  }
  let frameId = 0;
  const send = observedYawDeg => gate.update({
    context: { streamEpoch: 1, frameId: ++frameId, timeMs: frameId * 33, clock: 'capture', width: 640, height: 480 },
    observedLandmarks: poses, landmarks: poses, view: { observedYawDeg }, mode: '2d',
    quality: 'good', recommendedView: 'front', exerciseId: 'shoulder_abduction',
  });
  send(80); send(80);
  assert.equal(send(80).counterReason, null);
  assert.equal(send(45).counterReason, 'incompatible-view');
  assert.equal(send(80).counterReason, 'recovering');
  assert.equal(send(80).counterReason, 'recovering');
  assert.equal(send(80).counterReason, null);
});

test('Integration: Settings schema defaults to view-aware angle calculations', () => {
  const settings = validateSettings({});
  assert.equal(settings.tracking.angleDimension, 'auto');
});

test('Integration: 3D metric space resolves depth that collapses in 2D image plane', () => {
  // Hip at (0, 0, 0), Knee at (0, 0.4, 0), Ankle foreshortened along Z axis at (0, 0.4, 0.4)
  const worldLandmarks = Array.from({ length: 33 }, () => pt3D(0, 0, 0, 0.1));
  worldLandmarks[23] = pt3D(0, 0, 0, 0.95);     // leftHip
  worldLandmarks[25] = pt3D(0, 0.4, 0, 0.95);   // leftKnee
  worldLandmarks[27] = pt3D(0, 0.4, 0.4, 0.95); // leftAnkle

  const angles3D = getJointAngles3D(worldLandmarks, 0.55);
  // Ray BA is (0, -0.4, 0), ray BC is (0, 0, 0.4) -> perpendicular vectors in 3D -> 90 degrees
  assert.equal(angles3D.leftKnee, 90);

  // In 2D projected image plane, if Z collapses, the ankle (0, 0.4) is coincident with knee (0, 0.4) -> degenerate or 0 length
  const landmarks2D = Array.from({ length: 33 }, () => pt2D(0.5, 0.5, 0.1));
  landmarks2D[23] = pt2D(0.5, 0.3, 0.95);
  landmarks2D[25] = pt2D(0.5, 0.7, 0.95);
  landmarks2D[27] = pt2D(0.5, 0.7, 0.95); // collapsed in 2D
  const angles2D = getJointAngles(landmarks2D, 1000, 1000, 0.55);
  assert.equal(angles2D.leftKnee, null); // safely rejected degenerate joint
});

test('Integration: FramingAssistant and trackingStatus cooperate to guide lower body vs upper body', () => {
  const upperBodyOnlyPose = Array.from({ length: 33 }, () => pt2D(0.5, 0.5, 0.1));
  // Head, shoulders, elbows, wrists, hips visible (sitting at desk)
  [0, 11, 12, 13, 14, 15, 16, 23, 24].forEach(idx => {
    upperBodyOnlyPose[idx] = pt2D(0.5, 0.5, 0.95);
  });

  // For Squats: inadequate framing, guides to step back
  const squatFraming = defaultFramingAssistant.evaluate(upperBodyOnlyPose, 'squat');
  assert.equal(squatFraming.status, 'inadequate');
  assert.ok(squatFraming.missingSegments.includes('lowerBody'));
  assert.ok(squatFraming.guidance.includes('Step back'));
  assert.equal(trackingStatus(upperBodyOnlyPose, 0.55, 'squat'), 'partial');

  // For Shoulder Abduction: optimal framing, does NOT require legs
  const shoulderFraming = defaultFramingAssistant.evaluate(upperBodyOnlyPose, 'shoulder-abduction');
  assert.equal(shoulderFraming.status, 'optimal');
  assert.equal(shoulderFraming.missingSegments.length, 0);
  assert.equal(trackingStatus(upperBodyOnlyPose, 0.55, 'shoulder-abduction'), 'good');
});

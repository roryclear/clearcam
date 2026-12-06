import { ANGLE_DEFINITIONS, angleAt } from '../biomechanics/angle-calculations.mjs';
import { JOINTS } from '../biomechanics/landmark-indices.mjs';
import { ViewOrientationEstimator } from '../biomechanics/view-orientation.mjs';
import { imageLandmarkIssue, MAX_MEASUREMENT_GAP_MS, observedWorldLandmarks } from '../tracking/measurement-gate.mjs';

// Teaching heuristics for the annotated fixture, not clinical cutoffs.
const CONFIDENCE = 0.55;
const REST_FRAMES = 3;
const REST_MAX_DEG = 25;
const MIN_EXCURSION_DEG = 15;
const EXTREMUM_BAND_DEG = 5;
const MAX_DEPTH_FRACTION = Math.sin(20 * Math.PI / 180);
const MIN_PROJECTED_SPAN = 0.045;
const arms = ['left', 'right'];
const otherSide = side => side === 'left' ? 'right' : 'left';

export function shoulderTriplet(side) {
  const { from, joint, to } = ANGLE_DEFINITIONS.find(def => def.key === `${side}Shoulder`);
  return [from, joint, to];
}

function phaseSummary(samples) {
  const last = samples.length - 1;
  const rest = samples.slice(0, REST_FRAMES).map(sample => sample.angle).sort((a, b) => a - b);
  if (rest.length < REST_FRAMES || rest.at(-1) > REST_MAX_DEG || rest.at(-1) - rest[0] > EXTREMUM_BAND_DEG) {
    return { reason: 'rest-unobserved', frameIndex: 0 };
  }
  const raise = samples.findIndex(sample => sample.angle > REST_MAX_DEG);
  if (raise < 0) return { reason: 'peak-unobserved', frameIndex: last };
  const returned = samples.findIndex((sample, index) => index > raise && sample.angle <= REST_MAX_DEG);
  if (returned < 0 || samples.length - returned < REST_FRAMES) return { reason: 'return-unobserved', frameIndex: last };
  if (samples.slice(returned).some(sample => sample.angle > REST_MAX_DEG)) {
    return { reason: 'multiple-raises', frameIndex: returned };
  }

  // Extrema must be corroborated, not an isolated spike, and bracketed by
  // elevations actually observed on both the rising and lowering portions.
  const peakIndex = samples.slice(raise, returned).reduce((best, sample, i) =>
    sample.angle > samples[best].angle ? raise + i : best, raise);
  const peakDeg = samples[peakIndex].angle;
  const restDeg = rest[1];
  const reached = sample => sample.angle >= peakDeg - EXTREMUM_BAND_DEG;
  const movement = samples.slice(raise, returned);
  const peakOffset = peakIndex - raise;
  const supported = [movement[peakOffset - 1], movement[peakOffset + 1]].some(sample => sample && reached(sample));
  if (peakDeg - restDeg < MIN_EXCURSION_DEG || !supported || !movement.slice(0, peakOffset).some(s => !reached(s)) ||
      !movement.slice(peakOffset + 1).some(s => !reached(s))) {
    return { reason: 'peak-unobserved', frameIndex: peakIndex };
  }
  return { summary: { restDeg, peakDeg, excursionDeg: Math.round((peakDeg - restDeg) * 100) / 100, peakIndex } };
}

/** Observes one complete, annotated synthetic trial. Not wired to live or saved sessions. */
export function observeShoulderRom(trial, { recommendedCamera, requiredLandmarks }) {
  const { side, posture, view, setupId, width, height, frames } = trial;
  const result = { side, setupId, width, height, view: null, reason: null, frameIndex: null, summary: null, trunkMotionObserved: null };
  const stop = (reason, frameIndex = null) => ({ ...result, reason, frameIndex });
  if (!arms.includes(side)) return stop('side-unverified');
  if (posture !== 'standing') return stop('posture-unverified');
  if (view !== recommendedCamera) return stop('view-unverified');
  if (![width, height].every(n => Number.isFinite(n) && n > 0)) return stop('frame-size');

  const selected = shoulderTriplet(side);
  const other = shoulderTriplet(otherSide(side));
  const estimator = new ViewOrientationEstimator({ minVisibility: CONFIDENCE });
  const samples = [];
  let prevTime = -Infinity;
  for (const [i, frame] of frames.entries()) {
    const { timeMs, landmarks, worldLandmarks } = frame ?? {};
    if (!Number.isFinite(timeMs) || timeMs < 0 || timeMs <= prevTime || (i > 0 && timeMs - prevTime > MAX_MEASUREMENT_GAP_MS)) {
      return stop('time-gap', i);
    }
    prevTime = timeMs;
    for (const id of requiredLandmarks) {
      const issue = imageLandmarkIssue(landmarks?.[id], CONFIDENCE);
      if (issue) return stop(issue, i);
    }
    const [elbow, shoulder, hip] = selected.map(id => landmarks[id]);
    const [, otherShoulder, otherHip] = other.map(id => landmarks[id]);
    const world = observedWorldLandmarks(worldLandmarks, landmarks, CONFIDENCE);
    const { setupView } = estimator.update(world, timeMs);
    if (setupView.view !== recommendedCamera || setupView.issue) return stop('view-unverified', i);
    for (const triplet of [selected, other]) {
      const [wElbow, wShoulder] = triplet.map(id => world[id]);
      if (!wElbow || !wShoulder) return stop('plane-unverified', i);
      const dz = wElbow.z - wShoulder.z;
      const length = Math.hypot(wElbow.x - wShoulder.x, wElbow.y - wShoulder.y, dz);
      if (length < 0.05) return stop('plane-unverified', i);
      if (Math.abs(dz) / length > MAX_DEPTH_FRACTION) return stop('out-of-plane', i);
    }

    const delta = (a, b) => [(a.x - b.x) * width, (a.y - b.y) * height];
    const upperArm = delta(elbow, shoulder);
    const shoulderLine = delta(shoulder, otherShoulder);
    const minSpan = MIN_PROJECTED_SPAN * Math.min(width, height);
    if ([upperArm, shoulderLine, delta(hip, shoulder), delta(otherHip, otherShoulder),
      delta(landmarks[other[0]], otherShoulder)].some(ray => Math.hypot(...ray) < minSpan)) return stop('geometry', i);
    const angle = angleAt(elbow, shoulder, hip, width, height, CONFIDENCE);
    const outward = (upperArm[0] * shoulderLine[0] + upperArm[1] * shoulderLine[1]) / Math.hypot(...shoulderLine);
    if (angle > REST_MAX_DEG && outward < -0.08 * Math.hypot(...upperArm)) return stop('not-lateral', i);
    if (angleAt(...other.map(id => landmarks[id]), width, height, CONFIDENCE) > REST_MAX_DEG) return stop('other-arm-moving', i);

    const [dx, dy] = delta(hip, shoulder);
    const [otherDx, otherDy] = delta(otherHip, otherShoulder);
    if (dy + otherDy <= 0) return stop('posture-unverified', i);
    samples.push({ angle, trunkTilt: Math.atan2(dx + otherDx, dy + otherDy) * 180 / Math.PI });
  }
  const phases = phaseSummary(samples);
  if (phases.reason) return stop(phases.reason, phases.frameIndex);

  const trunkRest = samples.slice(0, REST_FRAMES).map(s => s.trunkTilt).sort((a, b) => a - b)[1];
  const trunkMotionObserved = samples.some(s => Math.abs(s.trunkTilt - trunkRest) > 5);
  return { ...result, view, summary: phases.summary, trunkMotionObserved };
}

/** Pair only independently complete opposite sides from the same annotated setup. */
export function compareShoulderRom(a, b) {
  if (!a?.summary || !b?.summary || !arms.includes(a.side) || b.side !== otherSide(a.side) ||
      !a.setupId || a.setupId !== b.setupId || a.view !== b.view || a.width !== b.width || a.height !== b.height ||
      a.trunkMotionObserved || b.trunkMotionObserved) return null;
  return { [a.side]: a.summary, [b.side]: b.summary };
}

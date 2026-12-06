// Original, hand-labeled synthetic side-view traces. No recording or human data.
// Positions are source pixels (640×480); these drawings are not a biomechanical model.
import { JOINTS, LANDMARKS } from '../src/biomechanics/landmark-indices.mjs';

export const source = Object.freeze({ width: 640, height: 480 });
export const chairPath = 'M145 324 V230 M145 324 H238 M158 324 V400 M228 324 V400';
const poses = {
  seated: [[204, 180], [205, 228], [218, 309], [300, 310], [299, 390]],
  lean: [[235, 171], [222, 221], [217, 303], [298, 315], [299, 390]],
  rise: [[280, 144], [256, 193], [236, 263], [297, 318], [299, 390]],
  middle: [[290, 131], [276, 183], [255, 255], [295, 322], [299, 390]],
  upright: [[294, 105], [291, 158], [292, 240], [298, 315], [299, 390]],
};

function observation(pose, issue) {
  const landmarks = Array(33).fill(null);
  const point = ([x, y], visibility = 1) => ({ x: x / source.width, y: y / source.height, visibility });
  const [head, shoulder, hip, knee, ankle] = poses[pose];
  landmarks[JOINTS.nose] = point(head);
  for (const [index, coord] of [[JOINTS.leftShoulder, shoulder], [JOINTS.leftHip, hip],
    [JOINTS.leftKnee, knee], [JOINTS.leftAnkle, ankle], [LANDMARKS.LEFT_HEEL, [286, 401]],
    [LANDMARKS.LEFT_FOOT_INDEX, [327, 401]]]) {
    landmarks[index] = point(coord);
    // Opposite limb remains visible enough to tempt an incorrect side switch during a dropout.
    landmarks[index + 1] = point([coord[0] - 7, coord[1]], 0.8);
  }
  if (issue === 'hip-hidden') landmarks[JOINTS.leftHip] = null;
  if (issue === 'foot-crop') landmarks[LANDMARKS.LEFT_FOOT_INDEX] = point([639, 401]);
  return {
    ...source, landmarks,
    orientation: { view: issue === 'front' ? 'front' : 'side', nearSide: issue === 'side-conflict' ? 'right' : 'left' },
    tilt: { rollDeg: issue === 'tilt' ? 5 : 0, pitchDeg: 0 },
    confirmation: { view: 'side', side: 'left' },
  };
}

const seat = ['seated', 'seated', 'seated', 'seated'];
const up = ['rise', 'middle', 'upright', 'upright', 'upright', 'upright'];
const down = ['middle', 'rise', ...seat];
const cycle = [...seat, ...up, ...down];
// Boundaries are literal author labels, entered from the pose timeline before running the detector.
// Rise start is last rest; upright onset is first of its hold; return starts on first lowering frame.
// Seated return is first of its hold. Values are ms on the original synthetic source clock.
const examples = [
  ['full', 'Two complete cycles', [...cycle, ...up, 'upright', 'upright', ...down], [
    [300, 600, 1000, 1200, 1500], [1500, 1800, 2400, 2600, 2900],
  ], []],
  ['no-rise', 'No rise · seated lean only', [...seat, 'lean', 'lean', ...seat], [], []],
  ['partial', 'Partial rise, then a fresh full cycle', [...seat, 'rise', 'middle', ...seat, ...up, ...down], [
    [900, 1200, 1600, 1800, 2100],
  ], [[400, 600, 'partial']]],
  ['unheld-stand', 'Upright glimpses do not make a hold', [...seat, 'rise', 'upright', 'upright', 'middle', 'upright', 'upright', ...down], [], [[400, 1200, 'partial']]],
  ['unheld-return', 'A seated glimpse then reversal', [...seat, ...up, 'middle', 'seated', 'middle', 'upright', 'upright', ...seat], [], [[400, 1300, 'return-reversed']]],
  ['mid-cycle', 'Start upright, then sit down', ['upright', 'upright', 'middle', 'rise', ...seat], [], []],
  ['unheld-start', 'Only one seated sample before starting', ['seated', ...up, ...down], [], []],
  ['unresolved-return', 'Upright jumps to seated with no lowering sample', [...seat, ...up, ...seat], [], [[400, 1000, 'unresolved-return']]],
  ['truncated', 'Ends while lowering', [...seat, ...up, 'middle', 'rise', 'seated'], [], [[400, 1200, 'incomplete']]],
  ['reset', 'Reset during the second return', [...cycle, ...up, 'middle', { pose: 'rise', reset: true }, ...seat], [
    [300, 600, 1000, 1200, 1500],
  ], [[1600, 2300, 'reset']]],
  ['occlusion', 'Hip obscured on return; fresh start required', [...seat, ...up, { pose: 'middle', issue: 'hip-hidden' }, 'rise', ...seat, ...up, ...down], [
    [1500, 1800, 2200, 2400, 2700],
  ], [[400, 1000, 'landmarks']]],
  ['clock-gap', 'Source frames missing during return', [...seat, ...up, { pose: 'middle', skip: 5 }, 'rise', ...seat], [], [[400, 1500, 'frame-gap']]],
  ['duplicate', 'Duplicate source timestamp during rise', [...seat, ...up.slice(0, 3), { pose: 'upright', duplicate: true }, ...up.slice(3), ...down], [], [[400, 600, 'invalid-time']]],
  ['crop', 'Near foot clipped during upright hold', [...seat, ...up.slice(0, 4), { pose: 'upright', issue: 'foot-crop' }, 'upright', ...down], [], [[400, 800, 'crop']]],
  ['side-conflict', 'Selected side contradicts view cue', [...seat, ...up.slice(0, 5), { pose: 'upright', issue: 'side-conflict' }, ...down], [], [[400, 900, 'side-conflict']]],
  ['front', 'Unsupported front view during rise', [...seat, 'rise', { pose: 'middle', issue: 'front' }, ...up.slice(2), ...down], [], [[400, 500, 'wrong-view']]],
  ['tilt', 'Camera roll during upright hold', [...seat, ...up.slice(0, 5), { pose: 'upright', issue: 'tilt' }, ...down], [], [[400, 900, 'roll']]],
];

export const chairTraces = examples.map(([id, label, samples, cycles, censored]) => {
  let timestampMs = -100;
  const frames = samples.map(sample => {
    const { pose, issue, skip = 0, duplicate = false, reset = false } = typeof sample === 'string' ? { pose: sample } : sample;
    if (!duplicate) timestampMs += 100 * (1 + skip);
    return { timestampMs, pose, reset, issue, ...observation(pose, issue) };
  });
  return { id, label, frames, cycles, censored, finalCount: id === 'reset' ? 0 : cycles.length };
});

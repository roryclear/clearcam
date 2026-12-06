// PT 08 §2 synthetic stop fixture. No media, model inference, or app changes.
import assert from 'node:assert/strict';
import { computeFrameAngles } from '../../../../src/biomechanics/frame-angles.mjs';
import { getJointAngles3D } from '../../../../src/biomechanics/angle-calculations.mjs';

const wrongAspect = process.argv.includes('--wrong-aspect-control');
const stops = [0, 30, 60, 90, 120, 150, 180];
const limit = 0.02;
// Fixture inputs encode the protocol triplets independently of ANGLE_DEFINITIONS.
const triplets = {
  Knee: [[23, 25, 27], [24, 26, 28]],
  Hip: [[11, 23, 25], [12, 24, 26]],
  Elbow: [[11, 13, 15], [12, 14, 16]],
  Shoulder: [[13, 11, 23], [14, 12, 24]],
};
const sizes = [[1280, 720], [480, 800]];
const transforms = [[0, 1], [23, 1], [-37, -1]];
const radians = degrees => degrees * Math.PI / 180;
const ray = (length, degrees) => [length * Math.cos(radians(degrees)), length * Math.sin(radians(degrees))];
const point = (x, y, z = 0) => ({ x, y, z, visibility: 1, presence: 1 });
const measured = (landmarks, width, height) => computeFrameAngles({
  landmarks, width: wrongAspect ? height : width, height, mode: 'projected_2d', threshold: 0.55,
});

let finite = 0, invalid = 0, wrongSide = 0, maxAbsDeg = 0;
function check(result, key, expected) {
  const output = result.angles[key];
  const side = key.startsWith('left') ? 'right' : 'left';
  const opposite = `${side}${key.replace(/^(left|right)/, '')}`;
  assert.equal(result.yawAdjusted2D, false);
  assert.equal(result.sources[key], '2d', key);
  assert.ok(Number.isFinite(output), `missing ${key}`);
  if (output !== expected && result.angles[opposite] === expected) wrongSide++;
  const error = Math.abs(output - expected);
  assert.ok(error <= limit, `${key}: ${output}° vs ${expected}° (absolute error ${error}°)`);
  finite++;
  maxAbsDeg = Math.max(maxAbsDeg, error);
}

for (const [width, height] of sizes) for (const [rotation, sign] of transforms) {
  for (const [joint, [left, right]] of Object.entries(triplets)) {
    function fixture(l, r) {
      const landmarks = Array(33).fill(null);
      for (const [indices, deg, center] of [[left, l, 0.28], [right, r, 0.72]]) {
        const [a, b, c] = indices;
        const translate = ([x, y]) => point((sign < 0 ? 1 - center : center) + sign * x / width, 0.47 + y / height);
        landmarks[a] = translate(ray(80, rotation));
        landmarks[b] = translate([0, 0]);
        landmarks[c] = translate(ray(60, rotation + deg));
      }
      return landmarks;
    }
    for (const [i, l] of stops.entries()) {
      const r = stops[(i + 2) % stops.length];
      const result = measured(fixture(l, r), width, height);
      check(result, `left${joint}`, l);
      check(result, `right${joint}`, r);
    }
    for (const [side, [a, b]] of [['left', left], ['right', right]]) {
      const key = `${side}${joint}`;
      const other = `${side === 'left' ? 'right' : 'left'}${joint}`;
      const edits = [
        v => { v[a] = v[b]; },
        v => { v[a] = null; },
        v => { v[a].visibility = 0.54; },
        v => { v[a].presence = 0.54; },
      ];
      for (const edit of edits) {
        const v = fixture(60, 90);
        edit(v);
        const result = measured(v, width, height);
        assert.equal(result.angles[key], null, key);
        assert.equal(result.sources[key], null, key);
        assert.equal(result.angles[other], side === 'left' ? 90 : 60, other);
        invalid++;
      }
    }
  }
}

// Separate truth spaces: rotate a planar 45° hinge 60° about camera Y. An
// orthographic image drops z and halves horizontal displacement, not the angle.
const world = Array(33).fill(null);
world[24] = point(2, 0, -4 * Math.sin(radians(60)));
world[26] = point(0, 0);
world[28] = point(1.5, 3, -3 * Math.sin(radians(60)));
const image = world.map(p => p && point(0.45 + p.x * 40 / 1280, 0.42 + p.y * 40 / 720));
const projectedTruth = Math.atan2(3, 1.5) * 180 / Math.PI;
const projectedDeg = measured(image, 1280, 720).angles.rightKnee;
const worldDeg = getJointAngles3D(world).rightKnee;
assert.ok(Number.isFinite(projectedDeg) && Math.abs(projectedDeg - projectedTruth) <= limit);
assert.equal(worldDeg, 45);
assert.equal(finite, 336);
assert.equal(invalid, 192);
assert.equal(wrongSide, 0);
console.log(JSON.stringify({ finite, invalid, wrongSide, maxAbsDeg, limit,
  obliqueControl: { projectedTruth, projectedDeg, worldTruth: 45, worldDeg } }, null, 2));

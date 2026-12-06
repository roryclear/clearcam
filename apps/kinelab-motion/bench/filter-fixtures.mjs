import { mulberry32 } from './synthetic-pose.mjs';

export const FILTER_CONDITIONS = ['still', 'fast', 'irregular', 'gaps'];
export const FILTER_SPLITS = {
  development: Array.from({ length: 5 }, (_, i) => i + 1),
  'held-out': Array.from({ length: 20 }, (_, i) => i + 101),
};

const WIDTH = 1280, HEIGHT = 720;
const radians = degrees => degrees * Math.PI / 180;
const ease = phase => (1 - Math.cos(Math.PI * phase)) / 2;

function interiorAt(cycle, t) {
  const { startMs, turnMs, endMs, restDeg, peakDeg } = cycle;
  const flex = t <= turnMs ? ease((t - startMs) / (turnMs - startMs))
    : 1 - ease((t - turnMs) / (endMs - turnMs));
  return restDeg - (restDeg - peakDeg) * flex;
}

export function makeFilterTrace(split, condition, seed) {
  if (!FILTER_SPLITS[split]?.includes(seed) || !FILTER_CONDITIONS.includes(condition)) {
    throw new RangeError(`Unknown filter fixture: ${split}/${condition}/${seed}`);
  }
  const heldOut = split === 'held-out';
  const rng = mulberry32(seed);
  const origin = heldOut ? [635, 387] : [610, 373];
  const lengths = heldOut ? [133, 161] : [154, 146];
  const baseTilt = heldOut ? 12 : -6;
  const restDeg = (heldOut ? 156 : 168) + (rng() - 0.5) * 10;
  const initialHoldMs = heldOut ? 1230 : 1100;
  const cycles = [];
  if (condition !== 'still') {
    let startMs = initialHoldMs;
    for (let i = 0; i < 2; i++) {
      const peakDeg = (heldOut ? 81 : 91) + (rng() - 0.5) * 14;
      const turnMs = startMs + (heldOut ? 465 : 510) + Math.round(rng() * 90);
      const endMs = turnMs + (heldOut ? 410 : 540) + Math.round(rng() * 100);
      cycles.push({ startMs, turnMs, endMs, restDeg, peakDeg });
      startMs = endMs + 350;
    }
  }
  const cadence = condition === 'irregular' ? (heldOut ? [16, 46, 24, 49, 21, 38] : [20, 44, 25, 38, 31]) : [1000 / 30];
  const endMs = cycles.length ? cycles.at(-1).endMs + 400 : 2800;
  const first = cycles[0];
  const gaps = condition === 'gaps';
  const lossStart = gaps ? first.startMs + (heldOut ? 134 : 166) : Infinity;
  const lossEnd = gaps ? first.turnMs + (heldOut ? 242 : 222) : -Infinity;
  const lowConfidenceAt = heldOut ? 21 : 19;
  const outlierAt = heldOut ? 28 : 25;
  const noisePx = () => (rng() + rng() + rng() + rng() - 2) * (heldOut ? 5.5 : 4.5);
  const point = (x, y) => ({ x: (x + noisePx()) / WIDTH, y: (y + noisePx()) / HEIGHT, visibility: 0.98, presence: 0.98 });

  const frames = [];
  for (let timeMs = 0, i = 0; timeMs <= endMs; timeMs += cadence[i++ % cadence.length]) {
    const cycle = cycles.find(c => timeMs >= c.startMs && timeMs <= c.endMs);
    const truthDeg = cycle ? interiorAt(cycle, timeMs) : restDeg;
    const flex = restDeg - truthDeg;
    const hipRay = radians(baseTilt + flex * (heldOut ? 0.42 : 0.62) - 90);
    const ankleRay = hipRay + radians(truthDeg);
    const x = origin[0] + flex * (heldOut ? 0.62 : 0.45);
    const y = origin[1] + flex * (heldOut ? 0.33 : 0.5);
    let points = [point(x + lengths[0] * Math.cos(hipRay), y + lengths[0] * Math.sin(hipRay)),
      point(x, y), point(x + lengths[1] * Math.cos(ankleRay), y + lengths[1] * Math.sin(ankleRay))];
    let unsupported = null;
    if (gaps && timeMs >= lossStart && timeMs < lossEnd) {
      unsupported = 'blackout';
      points = null;
    } else if (gaps && i === lowConfidenceAt) {
      unsupported = 'occluded-knee';
      points[1].visibility = 0.1;
    } else if (gaps && i === outlierAt) {
      unsupported = 'injected-outlier';
      points[2].x += 0.28; // inside source bounds but an implausible one-frame jump
    }
    frames.push({ timeMs, truthDeg, hold: timeMs >= 250 && (condition === 'still' || timeMs < initialHoldMs), points, unsupported });
  }
  return { seed, condition, width: WIDTH, height: HEIGHT, cycles, frames };
}

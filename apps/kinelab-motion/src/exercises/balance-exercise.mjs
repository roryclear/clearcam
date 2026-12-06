import { BaseExercise } from './exercise-base.mjs';
import { LANDMARKS as L } from '../biomechanics/landmark-indices.mjs';
import { LEVEL_TOLERANCE_DEG, PITCH_TOLERANCE_DEG } from '../tracking/device-level.mjs';
import { imageLandmarkIssue, MAX_MEASUREMENT_GAP_MS } from '../tracking/measurement-gate.mjs';

const footPairs = [[L.LEFT_ANKLE, L.RIGHT_ANKLE], [L.LEFT_HEEL, L.RIGHT_HEEL], [L.LEFT_FOOT_INDEX, L.RIGHT_FOOT_INDEX]];
const requiredLandmarks = [L.NOSE, L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_WRIST, L.RIGHT_WRIST,
  L.LEFT_HIP, L.RIGHT_HIP, L.LEFT_KNEE, L.RIGHT_KNEE, ...footPairs.flat()];
// Frame-height fractions corroborate the schematic labels only. They are not
// cutoffs for ground contact, foot clearance, or any assessment of balance.
const RAISED_FRACTION = 0.055;
const LEVEL_FEET_FRACTION = 0.025;

export class SingleLegBalanceExercise extends BaseExercise {
  constructor(options = {}) {
    super({ id: 'single_leg_balance', name: 'Single-Leg Balance', type: 'hold', recommendedCamera: 'front',
      description: 'Camera-free example of when a raised-foot interval is observable. Live stance timing is unavailable.',
      requiredLandmarks, ...options });
  }

  createState() {
    return { phase: null, status: 'waiting', lastFrameMs: null, holdStartedAt: null, stanceLeg: null,
      currentHoldSec: null, lastHoldSec: null, bestHoldSec: null };
  }

  /** Accepts authored synthetic annotations only. A camera pose cannot supply support or foot-contact evidence. */
  update(state, { landmarks, timestampMs, trackingQuality, annotation }) {
    const prior = state.lastFrameMs;
    const monotonic = Number.isFinite(timestampMs) && timestampMs >= 0 && (prior === null || timestampMs > prior);
    const lastFrameMs = monotonic ? timestampMs : prior;
    const exclude = status => ({ ...this.createState(), lastFrameMs, status });
    if (!annotation) return exclude('teaching-only');
    if (!monotonic || (prior !== null && timestampMs - prior > MAX_MEASUREMENT_GAP_MS)) return exclude('time-gap');
    const { view, fixed, tilt, floorVisible, support, feet } = annotation;
    if (view !== 'front') return exclude('camera-view');
    if (fixed !== true) return exclude('camera-moved');
    if (!Number.isFinite(tilt?.rollDeg) || !Number.isFinite(tilt?.pitchDeg) ||
        Math.abs(tilt.rollDeg) >= LEVEL_TOLERANCE_DEG || Math.abs(tilt.pitchDeg) >= PITCH_TOLERANCE_DEG) {
      return exclude('camera-tilt');
    }
    if (trackingQuality === 'lost' || !Array.isArray(landmarks)) return exclude('tracking-lost');
    if (requiredLandmarks.some(i => imageLandmarkIssue(landmarks[i], 0.55) || landmarks[i]?.wasOutlier)) {
      return exclude('landmarks-unusable');
    }
    if (floorVisible !== true || (support !== 'clear' && support !== 'touch')) return exclude('support-unobserved');
    if (support === 'touch') return exclude('support-touch');

    const heights = footPairs.map(([left, right]) => landmarks[right].y - landmarks[left].y);
    if (feet === 'down' && heights.every(d => Math.abs(d) <= LEVEL_FEET_FRACTION)) {
      const returned = state.phase === 'holding';
      return { ...state, lastFrameMs, phase: 'two_feet', status: returned ? 'foot-return' : 'ready-to-lift',
        holdStartedAt: null, stanceLeg: null, currentHoldSec: null,
        lastHoldSec: returned ? (state.currentHoldSec || null) : state.lastHoldSec };
    }
    const stanceLeg = feet === 'left-up' && heights.every(d => d >= RAISED_FRACTION) ? 'right'
      : feet === 'right-up' && heights.every(d => d <= -RAISED_FRACTION) ? 'left' : null;
    if (!stanceLeg) return exclude('foot-uncertain');
    if (state.phase === null) return exclude('awaiting-start');
    if (state.phase === 'holding' && state.stanceLeg !== stanceLeg) return exclude('leg-switched');

    // Only endpoints of uninterrupted observed intervals count: nothing between
    // the last down pose and the first lift, or last lift and the first return.
    const holdStartedAt = state.holdStartedAt ?? timestampMs;
    const currentHoldSec = (timestampMs - holdStartedAt) / 1000;
    return { ...state, lastFrameMs, phase: 'holding', status: 'holding', stanceLeg, holdStartedAt, currentHoldSec,
      bestHoldSec: Math.max(state.bestHoldSec ?? 0, currentHoldSec) };
  }

  getFeedback() {
    return 'Live stance timing is unavailable. Open the camera-free single-leg stance lesson in Camera setup check.';
  }
}

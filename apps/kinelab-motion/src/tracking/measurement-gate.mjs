import { ANGLE_DEFINITIONS, angleAt, angle3DAt, bilateralSide, reliable, reliable3D } from '../biomechanics/angle-calculations.mjs';
import { angleReliability } from '../biomechanics/angle-reliability.mjs';
import { computeFrameAngles } from '../biomechanics/frame-angles.mjs';
import { JOINTS } from '../biomechanics/landmark-indices.mjs';

// Match the image filter's dropout horizon. Three consecutive observations are
// required at start and after an interruption, not after three render ticks.
export const MAX_MEASUREMENT_GAP_MS = 400;
const RECOVERY_FRAMES = 3;
const SIDE_VIEW_MAX_DEG = 40;
const FRONT_VIEW_MIN_DEG = 50;
const LATERAL_CANDIDATES = Object.fromEntries(ANGLE_DEFINITIONS.map(({ key }) => [key, 0]));
const REASON_TEXT = Object.freeze({
  'no-pose': 'No pose · Step into camera view',
  'stale-frame': 'No new camera frame · Tracking paused',
  'invalid-time': 'Invalid frame timing · Tracking paused',
  'frame-size': 'Camera frame size unavailable',
  'missing-landmark': 'Required landmark missing',
  'low-confidence': 'Low landmark confidence',
  'clipped': 'Landmark outside the camera frame',
  'stale-landmark': 'Landmark estimate held · Awaiting a new observation',
  'ambiguous-side': 'Camera-side limb uncertain',
  'far-side': 'Far-side limb · Angle withheld',
  'incompatible-view': 'Exercise paused · Adjust camera view',
  'framing': 'Exercise paused · Required body segments out of frame',
  'geometry': 'Angle geometry unavailable',
  'recovering': 'Recovering tracking · Hold in view',
});
export const measurementReasonText = reason => REASON_TEXT[reason] ?? '';

function hasConfidence(point) {
  return (Number.isFinite(point.visibility) || Number.isFinite(point.presence)) &&
    [point.visibility, point.presence].every(v => v === undefined || (Number.isFinite(v) && v >= 0 && v <= 1));
}

export function imageLandmarkIssue(point, threshold) {
  if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return 'missing-landmark';
  if (point.x < 0 || point.x > 1 || point.y < 0 || point.y > 1) return 'clipped';
  if (!hasConfidence(point) || !reliable(point, threshold)) return 'low-confidence';
  return null;
}

export function observedWorldLandmarks(world, image, threshold) {
  return world?.map((p, i) => image?.[i] && p && hasConfidence(p) && reliable3D(p, threshold) ? p : null) ?? null;
}

const blockingReason = reasons => reasons.find(reason => reason && reason !== 'recovering') ?? reasons.find(Boolean) ?? null;

function exerciseSignal(exerciseId, sideOn, nearSides, joints, pointReasons) {
  if (exerciseId === 'single_leg_balance') {
    const reasons = [JOINTS.leftHip, JOINTS.rightHip, JOINTS.leftAnkle, JOINTS.rightAnkle]
      .map(i => pointReasons[i] === undefined ? 'missing-landmark' : pointReasons[i]);
    return { counterReason: blockingReason(reasons), counterSide: null };
  }
  const required = exerciseId === 'squat' || exerciseId === 'lunge' ? ['Knee']
    : exerciseId === 'sit_to_stand' ? ['Knee', 'Hip']
      : exerciseId?.startsWith('shoulder_') ? ['Shoulder'] : [];
  const side = sideOn && required.length ? nearSides[required[0]] : null;
  if (sideOn && required.some(joint => !side || nearSides[joint] !== side)) {
    return { counterReason: 'ambiguous-side', counterSide: null };
  }
  const sides = side ? [side] : ['left', 'right'];
  return { counterReason: blockingReason(required.flatMap(joint => sides.map(s => joints[s + joint].reason))), counterSide: side };
}

/** Owns the validity of one camera observation. Never pass render/interpolator data here. */
export class MeasurementGate {
  constructor() {
    this.reset();
  }

  reset() {
    this.lastContext = null;
    this.pointRuns = [];
    this.jointRuns = {};
    this.lateralSides = {};
    this.wasSideOn = false;
    this.counterRun = 0;
    this.counterSide = null;
    this.resetSetup();
  }

  resetSetup() {
    this.setupRun = 0;
    this.setupKey = null;
  }

  timingIssue(context) {
    const prev = this.lastContext;
    if (context.issue) return context.issue;
    if (!Number.isSafeInteger(context.streamEpoch) || !Number.isSafeInteger(context.frameId) ||
        !Number.isFinite(context.timeMs) || context.timeMs < 0) return 'invalid-time';
    if (prev && context.streamEpoch < prev.streamEpoch) return 'stale-frame';
    if (!prev || context.streamEpoch !== prev.streamEpoch) return null;
    if (context.frameId <= prev.frameId || context.timeMs <= prev.timeMs) return 'invalid-time';
    if (context.timeMs - prev.timeMs > MAX_MEASUREMENT_GAP_MS) return 'stale-frame';
    return null;
  }

  /** MeasurementFrame: context, per-joint {value, reason, source}, and exercise continuity. */
  update({ context, observedLandmarks = null, landmarks = null, worldLandmarks = null,
    observedWorld = null,
    view = null, quality = 'lost', framing = null, recommendedView = 'any', exerciseId = 'free',
    mode = 'auto', threshold = 0.55 }) {
    const exercise = exerciseId.replaceAll('-', '_');
    const newStream = this.lastContext && context.streamEpoch > this.lastContext.streamEpoch;
    if (newStream) this.reset();
    const timeIssue = this.timingIssue(context);
    if (!context.issue && (!timeIssue || (timeIssue === 'stale-frame' && context.streamEpoch === this.lastContext?.streamEpoch))) {
      // The first observation after an actual long gap is withheld but anchors the new clock run.
      this.lastContext = context;
    }
    const { width, height } = context;
    const reason = timeIssue ?? (!(width > 0 && height > 0 && Number.isFinite(width) && Number.isFinite(height)) ? 'frame-size'
      : quality === 'lost' || !observedLandmarks ? 'no-pose' : null);
    if (reason) {
      this.pointRuns = [];
      this.jointRuns = {};
      this.lateralSides = {};
    }

    const yaw = view?.observedYawDeg === undefined ? view?.yawDeg : view.observedYawDeg;
    const sideOn = Number.isFinite(yaw) && yaw <= SIDE_VIEW_MAX_DEG;
    // Keep the existing side identity while the view is unknown, but do not pass a
    // side-dependent measurement until it is observable again. A known non-side
    // view can start a new lateral episode.
    if (!reason && Number.isFinite(yaw)) {
      if (!sideOn) this.lateralSides = {};
      this.wasSideOn = sideOn;
    }
    const pendingSide = !Number.isFinite(yaw) && this.wasSideOn;
    const nearSides = {};
    const issues = reason ? [] : Array.from(observedLandmarks, (p, i) =>
      imageLandmarkIssue(p, threshold) ?? (landmarks?.[i]?.wasOutlier ? 'stale-landmark'
        : imageLandmarkIssue(landmarks?.[i], threshold)));
    const current = reason ? null : issues.map((issue, i) => issue ? null : landmarks[i]);
    const currentWorld = worldLandmarks?.map((p, i) => current?.[i] ? p : null) ?? null;
    const candidate = computeFrameAngles({ landmarks: current, worldLandmarks: currentWorld, width, height, threshold, mode, view });
    const reliability = angleReliability(candidate.angles, observedLandmarks, null); // reuse mean confidence; side is resolved independently below
    const joints = {};
    const angles = {};
    const sources = {};
    for (const { key, from, joint, to } of ANGLE_DEFINITIONS) {
      const side = key.startsWith('left') ? 'left' : 'right';
      const pair = key.replace(/^(left|right)/, '');
      if (!reason && sideOn && !(pair in nearSides)) {
        // Compare raw confidence independently of angle geometry. A missing angle
        // is not evidence that the other (potentially far) limb is camera-side.
        const hint = bilateralSide(LATERAL_CANDIDATES, observedLandmarks, pair);
        const clear = hint === 'left' || hint === 'right';
        if (clear && !this.lateralSides[pair]) this.lateralSides[pair] = hint;
        nearSides[pair] = clear && this.lateralSides[pair] === hint ? hint : null;
      }
      const observedIssue = [from, joint, to].map(i => issues[i]).find(Boolean);
      const sideIssue = sideOn ? (!nearSides[pair] ? 'ambiguous-side' : nearSides[pair] !== side ? 'far-side' : null)
        : pendingSide ? 'ambiguous-side' : null;
      let invalid = reason ?? observedIssue ?? sideIssue ?? (reliability[key].low ? 'low-confidence' : null);
      if (!invalid) {
        const source = candidate.sources[key];
        const raw2D = source === '2d' || source === 'blend';
        const raw3D = source === '3d' || source === 'blend';
        if (!source || (raw2D && !Number.isFinite(angleAt(observedLandmarks[from], observedLandmarks[joint], observedLandmarks[to], width, height, threshold))) ||
            (raw3D && !Number.isFinite(angle3DAt(observedWorld?.[from], observedWorld?.[joint], observedWorld?.[to], threshold)))) {
          invalid = 'geometry';
        }
      }
      this.jointRuns[key] = invalid ? 0 : Math.min(RECOVERY_FRAMES, (this.jointRuns[key] ?? 0) + 1);
      if (!invalid && this.jointRuns[key] < RECOVERY_FRAMES) invalid = 'recovering';
      angles[key] = invalid ? null : candidate.angles[key];
      sources[key] = invalid ? null : candidate.sources[key];
      joints[key] = { value: angles[key], reason: invalid, source: sources[key] };
    }

    const pointReasons = issues.map((issue, i) => {
      this.pointRuns[i] = issue ? 0 : Math.min(RECOVERY_FRAMES, (this.pointRuns[i] ?? 0) + 1);
      return issue ?? (this.pointRuns[i] < RECOVERY_FRAMES ? 'recovering' : null);
    });
    const usable = current?.map((p, i) => pointReasons[i] ? null : p) ?? null;
    const wrongView = Number.isFinite(yaw) && ((recommendedView === 'front' && yaw < FRONT_VIEW_MIN_DEG) ||
      (recommendedView === 'side' && yaw > SIDE_VIEW_MAX_DEG));
    const signal = exerciseSignal(exercise, sideOn, nearSides, joints, pointReasons);
    let counterReason = reason ?? signal.counterReason;
    if (exercise !== 'free') {
      counterReason = reason ?? (wrongView ? 'incompatible-view'
        : framing?.missingSegments?.length ? 'framing' : pendingSide ? 'ambiguous-side' : null) ?? signal.counterReason;
      if (signal.counterSide !== this.counterSide) this.counterRun = 0;
      this.counterSide = signal.counterSide;
      this.counterRun = counterReason && counterReason !== 'recovering' ? 0 : Math.min(RECOVERY_FRAMES, this.counterRun + 1);
      if (!counterReason && this.counterRun < RECOVERY_FRAMES) counterReason = 'recovering';
    }
    let setup = framing?.readiness ?? null;
    const setupKey = !reason && setup?.state === 'ready'
      ? [exercise, width, height, setup.expectedView, setup.side, setup.level, setup.viewEvidence, setup.sideEvidence].join(':') : null;
    this.setupRun = !setupKey ? 0 : this.setupKey === setupKey ? Math.min(RECOVERY_FRAMES, this.setupRun + 1) : 1;
    this.setupKey = setupKey;
    if (setup && reason && setup.state !== 'unsupported') {
      setup = { ...setup, state: 'unavailable', reason, guidance: measurementReasonText(reason) };
    } else if (setupKey && this.setupRun < RECOVERY_FRAMES) {
      setup = { ...setup, state: 'checking', reason: 'recovering', guidance: 'Checking setup… hold this view.' };
    }
    // Record the current coarse torso observation, never the recommended or
    // operator-selected view, partial torso evidence, or the smoothed yaw.
    const observedView = !reason && view?.setupView?.issue === null ? view.setupView.view : null;
    return { context, exerciseId: exercise, observedView, reason, joints, angles, sources, yawAdjusted2D: candidate.yawAdjusted2D, setup,
      landmarks: usable, worldLandmarks: currentWorld?.map((p, i) => usable?.[i] ? p : null) ?? null,
      counterReason, counterSide: signal.counterSide };
  }
}

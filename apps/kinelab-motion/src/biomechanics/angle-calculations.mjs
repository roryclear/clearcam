/**
 * 2D projected joint angle calculations, geometric metrics, and confidence indicators.
 */

import { SAGITTAL_ANGLE_KEYS } from './view-orientation.mjs';
import { JOINTS, KEY_TRACKED_INDICES } from './landmark-indices.mjs';

export const ANGLE_DEFINITIONS = Object.freeze([
  { key: 'leftKnee', label: 'LEFT KNEE', from: JOINTS.leftHip, joint: JOINTS.leftKnee, to: JOINTS.leftAnkle, group: 'Lower body' },
  { key: 'rightKnee', label: 'RIGHT KNEE', from: JOINTS.rightHip, joint: JOINTS.rightKnee, to: JOINTS.rightAnkle, group: 'Lower body' },
  { key: 'leftHip', label: 'LEFT HIP', from: JOINTS.leftShoulder, joint: JOINTS.leftHip, to: JOINTS.leftKnee, group: 'Lower body' },
  { key: 'rightHip', label: 'RIGHT HIP', from: JOINTS.rightShoulder, joint: JOINTS.rightHip, to: JOINTS.rightKnee, group: 'Lower body' },
  { key: 'leftElbow', label: 'LEFT ELBOW', from: JOINTS.leftShoulder, joint: JOINTS.leftElbow, to: JOINTS.leftWrist, group: 'Upper body' },
  { key: 'rightElbow', label: 'RIGHT ELBOW', from: JOINTS.rightShoulder, joint: JOINTS.rightElbow, to: JOINTS.rightWrist, group: 'Upper body' },
  { key: 'leftShoulder', label: 'LEFT SHOULDER', from: JOINTS.leftElbow, joint: JOINTS.leftShoulder, to: JOINTS.leftHip, group: 'Upper body' },
  { key: 'rightShoulder', label: 'RIGHT SHOULDER', from: JOINTS.rightElbow, joint: JOINTS.rightShoulder, to: JOINTS.rightHip, group: 'Upper body' },
]);

/**
 * Checks whether a landmark point has valid coordinates and satisfies visibility threshold.
 */
export function reliable(point, minVisibility = 0.55) {
  return Boolean(
    point &&
    Number.isFinite(point.x) &&
    Number.isFinite(point.y) &&
    (point.visibility === undefined || point.visibility >= minVisibility) &&
    (point.presence === undefined || point.presence >= minVisibility)
  );
}

/**
 * The internal angle at joint B formed by rays BA and BC, in image-plane degrees.
 * Scale normalized coordinates by the intrinsic source width/height, not the
 * preview canvas or CSS size. Left/right are anatomical landmark identities.
 * Returns null if points are occluded, degenerate, or invalid.
 */
export function angleAt(a, b, c, width, height, minVisibility = 0.55) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return null;
  if (![a, b, c].every(point => reliable(point, minVisibility))) return null;

  const ux = (a.x - b.x) * width;
  const uy = (a.y - b.y) * height;
  const vx = (c.x - b.x) * width;
  const vy = (c.y - b.y) * height;

  const denominator = Math.hypot(ux, uy) * Math.hypot(vx, vy);
  if (denominator < 1e-6) return null;

  const cos = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / denominator));
  return Math.round(Math.acos(cos) * 18000 / Math.PI) / 100;
}

/**
 * Computes an estimated uncertainty score [0, 1] for an angle based on landmark visibility.
 * 0 = high confidence, 1 = maximum uncertainty.
 */
export function angleUncertainty(a, b, c) {
  if (!a || !b || !c) return 1.0;
  const va = a.visibility ?? 0.5;
  const vb = b.visibility ?? 0.5;
  const vc = c.visibility ?? 0.5;
  const avg = (va + vb + vc) / 3;
  return Math.max(0, Math.min(1, 1 - avg));
}

/** Legacy Auto heuristic; 1 means the projected image width is unchanged. */
export function sagittalProjectionCosine(view) {
  return view?.sagittal2DWeight > 0 && Number.isFinite(view.yawDeg)
    ? Math.cos(Math.min(55, Math.abs(view.yawDeg)) * Math.PI / 180) : 1;
}

/** Calculates joint angles for all eight definitions in the image plane. */
export function getJointAngles(landmarks, width, height, threshold = 0.55, view = null) {
  const sagittalWidth = Number.isFinite(width) ? width / sagittalProjectionCosine(view) : width;
  return Object.fromEntries(
    ANGLE_DEFINITIONS.map(def => [
      def.key,
      angleAt(landmarks?.[def.from], landmarks?.[def.joint], landmarks?.[def.to],
        SAGITTAL_ANGLE_KEYS.includes(def.key) ? sagittalWidth : width, height, threshold),
    ])
  );
}

/**
 * Checks for finite XYZ on a model-estimated world landmark and sufficient confidence.
 */
export function reliable3D(point, minVisibility = 0.55) {
  return Boolean(
    point &&
    Number.isFinite(point.x) &&
    Number.isFinite(point.y) &&
    Number.isFinite(point.z) &&
    (point.visibility === undefined || point.visibility >= minVisibility) &&
    (point.presence === undefined || point.presence >= minVisibility)
  );
}

/**
 * Unsigned interior angle between BA and BC in model-estimated 3D coordinates.
 * The geometry does not use image pixels, but monocular depth is inferred,
 * not a calibrated measurement. Missing depth is not a zero-depth landmark.
 */
export function angle3DAt(a, b, c, minVisibility = 0.55) {
  if (![a, b, c].every(point => reliable3D(point, minVisibility))) return null;

  const ux = a.x - b.x;
  const uy = a.y - b.y;
  const uz = a.z - b.z;

  const vx = c.x - b.x;
  const vy = c.y - b.y;
  const vz = c.z - b.z;

  const magU = Math.hypot(ux, uy, uz);
  const magV = Math.hypot(vx, vy, vz);

  if (magU < 1e-6 || magV < 1e-6) return null;

  const dot = ux * vx + uy * vy + uz * vz;
  const cos = Math.max(-1, Math.min(1, dot / (magU * magV)));
  return Math.round(Math.acos(cos) * 18000 / Math.PI) / 100;
}

/**
 * Calculates joint angles for all eight definitions using model-estimated XYZ.
 */
export function getJointAngles3D(worldLandmarks, threshold = 0.55) {
  return Object.fromEntries(
    ANGLE_DEFINITIONS.map(def => [
      def.key,
      angle3DAt(worldLandmarks?.[def.from], worldLandmarks?.[def.joint], worldLandmarks?.[def.to], threshold),
    ])
  );
}

/**
 * Calculates trunk inclination angle relative to vertical (in degrees).
 * Useful for posture monitoring and sit-to-stand trunk lean.
 */
export function calculateTrunkAngle(landmarks, width, height, threshold = 0.55) {
  if (!Array.isArray(landmarks)) return null;
  const ls = landmarks[JOINTS.leftShoulder];
  const rs = landmarks[JOINTS.rightShoulder];
  const lh = landmarks[JOINTS.leftHip];
  const rh = landmarks[JOINTS.rightHip];

  if (!reliable(ls, threshold) || !reliable(rs, threshold) ||
      !reliable(lh, threshold) || !reliable(rh, threshold)) {
    return null;
  }

  // Mid-shoulder and mid-hip in pixel space
  const midShoulderX = ((ls.x + rs.x) / 2) * width;
  const midShoulderY = ((ls.y + rs.y) / 2) * height;
  const midHipX = ((lh.x + rh.x) / 2) * width;
  const midHipY = ((lh.y + rh.y) / 2) * height;

  const dx = midShoulderX - midHipX;
  const dy = midShoulderY - midHipY; // pointing up is negative y

  // Angle with vertical (0 deg = upright vertical)
  const angleRad = Math.atan2(Math.abs(dx), -dy);
  return Math.round((angleRad * 180 / Math.PI) * 10) / 10;
}

/**
 * Calculates trunk inclination in 3D metric space relative to vertical axis (0 deg = upright).
 * Captures true forward and lateral spinal tilt invariant to camera angle.
 */
export function calculateTrunkAngle3D(worldLandmarks, threshold = 0.55) {
  if (!Array.isArray(worldLandmarks)) return null;
  const ls = worldLandmarks[JOINTS.leftShoulder];
  const rs = worldLandmarks[JOINTS.rightShoulder];
  const lh = worldLandmarks[JOINTS.leftHip];
  const rh = worldLandmarks[JOINTS.rightHip];

  if (!reliable3D(ls, threshold) || !reliable3D(rs, threshold) ||
      !reliable3D(lh, threshold) || !reliable3D(rh, threshold)) {
    return null;
  }

  const midShoulderX = (ls.x + rs.x) / 2;
  const midShoulderY = (ls.y + rs.y) / 2;
  const midShoulderZ = ((ls.z ?? 0) + (rs.z ?? 0)) / 2;

  const midHipX = (lh.x + rh.x) / 2;
  const midHipY = (lh.y + rh.y) / 2;
  const midHipZ = ((lh.z ?? 0) + (rh.z ?? 0)) / 2;

  const dx = midShoulderX - midHipX;
  const dy = midShoulderY - midHipY; // pointing up is negative y in metric coordinates
  const dz = midShoulderZ - midHipZ;

  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-4) return null;

  // Angle with vertical upwards vector (0, -1, 0)
  const cosTheta = Math.max(-1.0, Math.min(1.0, -dy / len));
  const angleRad = Math.acos(cosTheta);
  return Math.round((angleRad * 180 / Math.PI) * 10) / 10;
}

/**
 * Calculates tibial / shank inclination angle relative to vertical (in degrees) in 2D image plane.
 * In standing, shank is vertical (0 deg). In a squat/lunge, forward knee travel increases this angle.
 */
export function calculateShankAngle(landmarks, width, height, side = 'left', threshold = 0.55) {
  if (!Array.isArray(landmarks)) return null;
  const kneeIdx = side === 'right' ? JOINTS.rightKnee : JOINTS.leftKnee;
  const ankleIdx = side === 'right' ? JOINTS.rightAnkle : JOINTS.leftAnkle;

  const knee = landmarks[kneeIdx];
  const ankle = landmarks[ankleIdx];
  if (!reliable(knee, threshold) || !reliable(ankle, threshold)) return null;

  const dx = (ankle.x - knee.x) * width;
  const dy = (ankle.y - knee.y) * height; // downward pointing vector in image space
  const len = Math.hypot(dx, dy);
  if (len < 1e-4) return null;

  const cosTheta = Math.max(-1.0, Math.min(1.0, dy / len));
  return Math.round(Math.acos(cosTheta) * 1800 / Math.PI) / 10;
}

/**
 * Calculates tibial / shank inclination in 3D metric space relative to gravity vertical (0 deg = vertical).
 * Eliminates perspective foreshortening for accurate dorsiflexion and knee travel diagnostics.
 */
export function calculateShankAngle3D(worldLandmarks, side = 'left', threshold = 0.55) {
  if (!Array.isArray(worldLandmarks)) return null;
  const kneeIdx = side === 'right' ? JOINTS.rightKnee : JOINTS.leftKnee;
  const ankleIdx = side === 'right' ? JOINTS.rightAnkle : JOINTS.leftAnkle;

  const knee = worldLandmarks[kneeIdx];
  const ankle = worldLandmarks[ankleIdx];
  if (!reliable3D(knee, threshold) || !reliable3D(ankle, threshold)) return null;

  const dx = ankle.x - knee.x;
  const dy = ankle.y - knee.y; // downward is +Y in metric landmarks
  const dz = (ankle.z ?? 0) - (knee.z ?? 0);
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-4) return null;

  const cosTheta = Math.max(-1.0, Math.min(1.0, dy / len));
  return Math.round(Math.acos(cosTheta) * 1800 / Math.PI) / 10;
}

/**
 * Evaluates squat segment alignment: parallel torso and shin lines vs excessive forward lean.
 * In biomechanics, balanced squats maintain parallel torso and shank vectors (diff <= 10 deg).
 */
export function evaluateSquatBiomechanics({ kneeAngle, trunkAngle, shankAngle } = {}) {
  if (!Number.isFinite(kneeAngle)) {
    return { isParallel: false, alignmentScore: 'UNKNOWN', diffDeg: null };
  }

  const hasTrunk = Number.isFinite(trunkAngle);
  const hasShank = Number.isFinite(shankAngle);

  if (!hasTrunk || !hasShank) {
    return { isParallel: false, alignmentScore: 'MEASURING', diffDeg: null };
  }

  const diffDeg = Math.round(Math.abs(trunkAngle - shankAngle) * 10) / 10;
  const isParallel = diffDeg <= 10.0;

  let alignmentScore = 'OPTIMAL';
  if (diffDeg > 20.0) {
    alignmentScore = trunkAngle > shankAngle ? 'TORSO LEAN' : 'UPRIGHT';
  } else if (diffDeg > 10.0) {
    alignmentScore = 'MODERATE';
  }

  return {
    isParallel,
    alignmentScore,
    diffDeg,
    trunkAngle,
    shankAngle,
  };
}

const UPPER_BODY_EXERCISES = new Set(['shoulder-abduction', 'shoulder_abduction', 'shoulder-flexion', 'shoulder_flexion']);
const UPPER_KEY_INDICES = Object.freeze([11, 12, 13, 14, 15, 16, 23, 24]);

/**
 * Assesses overall body visibility and tracking stability.
 * Decouples upper-body movements so seated or waist-up framing tracks accurately.
 */
export function trackingStatus(landmarks, threshold = 0.55, exerciseId = null) {
  if (!Array.isArray(landmarks) || landmarks.length < 29) return 'lost';

  if (exerciseId && UPPER_BODY_EXERCISES.has(exerciseId)) {
    const trackedUpper = UPPER_KEY_INDICES.filter(index => reliable(landmarks[index], threshold)).length;
    if (trackedUpper >= 5) return 'good';
    return trackedUpper >= 3 ? 'partial' : 'lost';
  }

  const tracked = KEY_TRACKED_INDICES.filter(index => reliable(landmarks[index], threshold)).length;
  if (tracked >= 10) return 'good';
  return tracked >= 5 ? 'partial' : 'lost';
}

/**
 * Calculates representative knee angle (averaging visible legs or single leg).
 */
export function dominantKneeAngle(angles) {
  const values = [angles?.leftKnee, angles?.rightKnee].filter(Number.isFinite);
  if (!values.length) return null;
  return Math.round((values.reduce((sum, v) => sum + v, 0) / values.length) * 10) / 10;
}

const SIDE_JOINTS = Object.freeze({
  Knee: { left: [JOINTS.leftHip, JOINTS.leftKnee, JOINTS.leftAnkle], right: [JOINTS.rightHip, JOINTS.rightKnee, JOINTS.rightAnkle] },
  Hip: { left: [JOINTS.leftShoulder, JOINTS.leftHip, JOINTS.leftKnee], right: [JOINTS.rightShoulder, JOINTS.rightHip, JOINTS.rightKnee] },
  Shoulder: { left: [JOINTS.leftElbow, JOINTS.leftShoulder, JOINTS.leftHip], right: [JOINTS.rightElbow, JOINTS.rightShoulder, JOINTS.rightHip] },
  Elbow: { left: [JOINTS.leftShoulder, JOINTS.leftElbow, JOINTS.leftWrist], right: [JOINTS.rightShoulder, JOINTS.rightElbow, JOINTS.rightWrist] },
});

function meanVisibility(landmarks, indices) {
  if (!Array.isArray(landmarks)) return null;
  let sum = 0;
  for (const i of indices) {
    const p = landmarks[i];
    if (!p) return 0;
    sum += Math.min(p.visibility ?? 1, p.presence ?? 1);
  }
  return sum / indices.length;
}

/**
 * Picks the bilateral angle to trust. In a lateral view the far limb is occluded:
 * MediaPipe still reports it with moderate visibility, but its knee angle error is
 * roughly 2.5x the near limb's (10.7° vs 25.1° RMSE, Dill et al., Sensors 2024).
 * Averaging both legs therefore mixes in the bad estimate. When one side is clearly
 * more visible, use it alone; otherwise average.
 * @param {Object} angles  e.g. { leftKnee, rightKnee }
 * @param {Array<Object>|null} landmarks image landmarks carrying visibility
 * @param {'Knee'|'Hip'|'Shoulder'|'Elbow'} joint
 * @param {number} [margin=0.12] visibility difference that counts as "clearly"
 * @returns {number|null}
 */
export function selectBilateralAngle(angles, landmarks, joint = 'Knee', margin = 0.12) {
  const side = bilateralSide(angles, landmarks, joint, margin);
  if (side === null) return null;
  if (side === 'left') return angles[`left${joint}`];
  if (side === 'right') return angles[`right${joint}`];
  return Math.round(((angles[`left${joint}`] + angles[`right${joint}`]) / 2) * 10) / 10;
}

/**
 * Which side selectBilateralAngle trusts: 'left', 'right', 'both' (averaged) or null.
 * @returns {'left'|'right'|'both'|null}
 */
export function bilateralSide(angles, landmarks, joint = 'Knee', margin = 0.12) {
  const hasL = Number.isFinite(angles?.[`left${joint}`]);
  const hasR = Number.isFinite(angles?.[`right${joint}`]);
  if (!hasL && !hasR) return null;
  if (hasL !== hasR) return hasL ? 'left' : 'right';
  const sides = SIDE_JOINTS[joint];
  const vl = sides ? meanVisibility(landmarks, sides.left) : null;
  const vr = sides ? meanVisibility(landmarks, sides.right) : null;
  if (vl !== null && vr !== null && Math.abs(vl - vr) >= margin) return vl > vr ? 'left' : 'right';
  return 'both';
}

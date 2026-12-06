/**
 * Estimates how the body is turned relative to the camera for the legacy Auto blend.
 *
 * yaw 0° = pure lateral (side-on) view, 90° = facing the camera. The estimate uses
 * the shoulder and hip lines of the 3D world landmarks and is smoothed over time:
 * per-frame depth is noisy, but body orientation changes slowly.
 */

import { JOINTS } from './landmark-indices.mjs';

const NO_SETUP_VIEW = Object.freeze({ view: 'unknown', nearSide: null, issue: 'no-torso' });

// Coarse software guard, not a measure of optical yaw or of the moving limb's plane.
const setupClass = yaw => yaw <= 20 ? 'side' : yaw >= 70 ? 'front' : 'oblique';

function setupViewFromAxes(shoulders, hips, shoulderYaw, hipYaw) {
  if (shoulderYaw === null && hipYaw === null) return NO_SETUP_VIEW;
  const view = setupClass(shoulderYaw ?? hipYaw);
  if (shoulderYaw === null || hipYaw === null) return { view, nearSide: null, issue: 'partial-torso' };
  if (view !== setupClass(hipYaw)) return { view: 'unknown', nearSide: null, issue: 'torso-disagreement' };
  if (view !== 'side') return { view, nearSide: null, issue: null };
  // Smaller model z suggests the nearer limb. Both pairs must agree; never use
  // this cue to choose the limb for the operator or to infer physical distance.
  const leftNear = shoulders[0].z < shoulders[1].z;
  if (leftNear !== (hips[0].z < hips[1].z)) return { view, nearSide: null, issue: 'side-disagreement' };
  return { view, nearSide: leftNear ? 'left' : 'right', issue: null };
}

function lateralYaw(a, b) {
  if (!a || !b) return null;
  const dx = b.x - a.x;
  const dz = b.z - a.z;
  const len = Math.hypot(dx, dz);
  if (!Number.isFinite(len) || len < 0.05) return null;
  // Lateral axis along depth (dz) => side view (yaw 0); along x => frontal (yaw 90).
  return Math.atan2(Math.abs(dx), Math.abs(dz)) * 180 / Math.PI;
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export class ViewOrientationEstimator {
  /**
   * @param {Object} [o]
   * @param {number} [o.timeConstantMs=600] EMA time constant for the yaw estimate
   * @param {number} [o.minVisibility=0.5]
   */
  constructor({ timeConstantMs = 600, minVisibility = 0.5 } = {}) {
    this.timeConstantMs = timeConstantMs;
    this.minVisibility = minVisibility;
    this.reset();
  }

  reset() {
    this.yawDeg = null;
    this.observedYawDeg = null;
    this.lastTs = null;
    this.setupView = NO_SETUP_VIEW;
  }

  _visible(p) {
    return p && Number.isFinite(p.x) && Number.isFinite(p.z) &&
      (p.visibility ?? 1) >= this.minVisibility && (p.presence ?? 1) >= this.minVisibility;
  }

  /**
   * @param {Array<Object>|null} world 33 world landmarks
   * @param {number} timestampMs
   * Also returns the unsmoothed setup observation, which does not affect legacy blending.
   */
  update(world, timestampMs) {
    this.observedYawDeg = null;
    if (Array.isArray(world) && Number.isFinite(timestampMs) && (this.lastTs === null || timestampMs > this.lastTs)) {
      const shoulders = [world[JOINTS.leftShoulder], world[JOINTS.rightShoulder]];
      const hips = [world[JOINTS.leftHip], world[JOINTS.rightHip]];
      const shoulderYaw = shoulders.every(p => this._visible(p)) ? lateralYaw(...shoulders) : null;
      const hipYaw = hips.every(p => this._visible(p)) ? lateralYaw(...hips) : null;
      // Shoulders are rarely occluded in either view; hips are used only as a fallback
      // because the far hip is pulled toward the near one in lateral views.
      const sample = shoulderYaw ?? hipYaw;
      if (sample !== null) {
        this.setupView = setupViewFromAxes(shoulders, hips, shoulderYaw, hipYaw);
        this.observedYawDeg = sample;
        if (this.yawDeg === null || this.lastTs === null) {
          this.yawDeg = sample;
        } else {
          const dt = Math.max(0, timestampMs - this.lastTs);
          const alpha = 1 - Math.exp(-dt / this.timeConstantMs);
          this.yawDeg += alpha * (sample - this.yawDeg);
        }
        this.lastTs = timestampMs;
      }
    }
    if (this.observedYawDeg === null) this.reset();
    return { ...this.getWeights(), setupView: this.setupView };
  }

  /**
   * 2D weights: sagittal-plane angles (knee/hip flexion) project faithfully in a side
   * view; frontal-plane movement (e.g. shoulder abduction) in a front view.
   */
  getWeights() {
    if (this.yawDeg === null) return { yawDeg: null, observedYawDeg: null, sagittal2DWeight: 0, frontal2DWeight: 0 };
    return {
      yawDeg: Math.round(this.yawDeg * 10) / 10,
      observedYawDeg: this.observedYawDeg,
      sagittal2DWeight: 1 - smoothstep(35, 55, this.yawDeg),
      frontal2DWeight: smoothstep(35, 55, this.yawDeg),
    };
  }
}

/** Angle keys measured in the sagittal plane for the exercises this app tracks. */
export const SAGITTAL_ANGLE_KEYS = Object.freeze(['leftKnee', 'rightKnee', 'leftHip', 'rightHip']);

/**
 * Blends image-derived and model-estimated 3D angles by inferred view. Other
 * joints keep the 3D estimate, falling back to 2D when unavailable.
 */
export function blendAnglesByView(angles2D, angles3D, weights) {
  const out = {};
  const keys = new Set([...Object.keys(angles2D || {}), ...Object.keys(angles3D || {})]);
  for (const key of keys) {
    const a2 = angles2D?.[key];
    const a3 = angles3D?.[key];
    const w = SAGITTAL_ANGLE_KEYS.includes(key) ? (weights?.sagittal2DWeight ?? 0) : 0;
    if (Number.isFinite(a2) && Number.isFinite(a3)) out[key] = Math.round((w * a2 + (1 - w) * a3) * 100) / 100;
    else out[key] = Number.isFinite(a3) ? a3 : (Number.isFinite(a2) ? a2 : null);
  }
  return out;
}

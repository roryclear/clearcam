/**
 * Live frame joint-angle selection.
 *
 * Picks unsigned interior angles per anatomical joint. 'projected_2d' (legacy
 * setting '2d') uses only the unmirrored source image. The legacy '3d' and
 * 'auto' modes may fall back to 2D; Auto may yaw-adjust 2D before blending.
 * Preview mirroring and stage layout are not inputs to joint-angle selection.
 */

import { ANGLE_DEFINITIONS, getJointAngles, getJointAngles3D, sagittalProjectionCosine } from './angle-calculations.mjs';
import { blendAnglesByView, SAGITTAL_ANGLE_KEYS } from './view-orientation.mjs';

const finite = v => Number.isFinite(v);

/** Source of the measurement actually selected for one joint: '2d' | '3d' | 'blend' | null. */
function sourceFor(key, a2, a3, mode, view) {
  if (mode === 'auto') {
    const w = SAGITTAL_ANGLE_KEYS.includes(key) ? (view?.sagittal2DWeight ?? 0) : 0;
    if (finite(a2) && finite(a3)) {
      // A weight of exactly 0 or 1 selects a single measurement; only in-between weights blend.
      if (w === 1) return '2d';
      if (w === 0) return '3d';
      return 'blend';
    }
    return finite(a3) ? '3d' : (finite(a2) ? '2d' : null);
  }
  // Forced 3D (and any other non-2d mode): 3D overrides where finite, 2D otherwise.
  return finite(a3) ? '3d' : (finite(a2) ? '2d' : null);
}

/**
 * Computes the live frame's joint angles and the measurement source behind each one.
 *
 * @param {Object} options
 * @param {Array|null} options.landmarks normalized unmirrored source-image landmarks
 * @param {Array|null} options.worldLandmarks model-estimated 3D landmarks (null when unavailable)
 * @param {number} options.width intrinsic video width in pixels
 * @param {number} options.height intrinsic video height in pixels
 * @param {number} [options.threshold] landmark confidence threshold
 * @param {'auto'|'3d'|'2d'|'projected_2d'} [options.mode] angle dimension mode
 * @param {Object|null} [options.view] view estimate ({ sagittal2DWeight, ... }), used in 'auto'
 * @param {boolean} [options.includeSources] build the per-joint source map (hot path can skip it)
 * @returns {{ angles: Object, sources: Object<'2d'|'3d'|'blend'|null>|null, yawAdjusted2D: boolean }}
 */
export function computeFrameAngles({ landmarks, worldLandmarks, width, height, threshold, mode = 'auto', view = null, includeSources = true }) {
  const imageView = mode === 'auto' && worldLandmarks ? view : null;
  const angles2D = getJointAngles(landmarks, width, height, threshold, imageView);

  if (mode === 'projected_2d' || mode === '2d' || !worldLandmarks) {
    return {
      angles: angles2D,
      yawAdjusted2D: false,
      sources: includeSources
        ? Object.fromEntries(ANGLE_DEFINITIONS.map(def => [
            def.key,
            finite(angles2D[def.key]) ? '2d' : null,
          ]))
        : null,
    };
  }

  const angles3D = getJointAngles3D(worldLandmarks, threshold);
  let angles;
  if (mode === 'auto') {
    angles = blendAnglesByView(angles2D, angles3D, view);
  } else {
    angles = { ...angles2D };
    for (const [k, v] of Object.entries(angles3D)) {
      if (finite(v)) angles[k] = v;
    }
  }

  return {
    angles,
    yawAdjusted2D: includeSources && sagittalProjectionCosine(imageView) !== 1,
    sources: includeSources
      ? Object.fromEntries(ANGLE_DEFINITIONS.map(def => [
          def.key,
          sourceFor(def.key, angles2D[def.key], angles3D[def.key], mode, view),
        ]))
      : null,
  };
}

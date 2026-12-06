import { selectBilateralAngle } from '../biomechanics/angle-calculations.mjs';
import { measurementReasonText } from '../tracking/measurement-gate.mjs';

function startingPosture(exercise, state, angles, landmarks) {
  const { angleToleranceDeg } = exercise.getPresetConfig();
  switch (exercise.id) {
    case 'squat': {
      const knee = selectBilateralAngle(angles, landmarks, 'Knee');
      return Number.isFinite(knee) && knee >= 155 - Math.max(0, angleToleranceDeg / 2);
    }
    case 'lunge': return state.status === 'standing-ready' && state.leadKneeAngle >= 150 - Math.max(0, angleToleranceDeg / 2);
    case 'shoulder_abduction':
    case 'shoulder_flexion': {
      const arms = [angles.leftShoulder, angles.rightShoulder].filter(Number.isFinite);
      return arms.length > 0 && Math.max(...arms) <= 45 + Math.max(0, angleToleranceDeg / 2);
    }
    case 'sit_to_stand': return state.status === 'seated-ready';
    default: return true;
  }
}

/** Censor open attempts on measurement gaps. Never advance time or phase on a held pose. */
export function advanceMeasuredExercise(exercise, state, measurement) {
  // Live RGB cannot certify what supports the body. The stance observer is
  // exercised only by authored camera-free examples, never by live poses.
  if (exercise.id === 'single_leg_balance') {
    return { state: exercise.createState(), paused: true, guidance: exercise.getFeedback() };
  }
  const { counterReason, counterSide, context, angles, landmarks } = measurement;
  const changedSide = state.measurementReady && state.measurementSide !== counterSide;
  const resetAttempt = () => ({
    ...exercise.createState(),
    ...Object.fromEntries(['reps', 'lastRepAt']
      .filter(key => key in state).map(key => [key, state[key]])),
    measurementReady: false,
  });
  if (counterReason || changedSide) {
    return { state: { ...resetAttempt(), status: 'tracking-lost' }, paused: true,
      guidance: measurementReasonText(counterReason ?? 'ambiguous-side') };
  }

  // Keep angle and hip/ankle depth inputs on the same anatomical limb in a lateral view.
  // Indices 11–32 are left/right body pairs, starting with the left shoulder at 11.
  const exerciseLandmarks = counterSide ? landmarks.map((p, i) =>
    i < 11 || (i % 2 === (counterSide === 'left' ? 1 : 0)) ? p : null) : landmarks;
  const exerciseAngles = counterSide ? Object.fromEntries(Object.entries(angles).map(([key, value]) =>
    [key, key.startsWith(counterSide) ? value : null])) : angles;
  const step = previous => exercise.update(previous, { landmarks: exerciseLandmarks, angles: exerciseAngles,
    width: context.width, height: context.height, timestampMs: context.timeMs, trackingQuality: 'good' });
  if (state.measurementReady) return { state: step(state), paused: false, angles: exerciseAngles, landmarks: exerciseLandmarks };

  // A pose found mid-movement can be measured, but cannot start a counted attempt.
  const next = step(resetAttempt());
  if (!startingPosture(exercise, next, exerciseAngles, exerciseLandmarks)) {
    return { state: { ...resetAttempt(), status: 'tracking-lost' }, paused: true,
      guidance: 'Return to the starting position to resume counting' };
  }
  return { state: { ...next, measurementReady: true, measurementSide: counterSide }, paused: false,
    angles: exerciseAngles, landmarks: exerciseLandmarks };
}

/**
 * Sit-to-Stand movement module: detects seated → upright → seated cycles.
 */

import { formatAngle } from '../biomechanics/angle-convention.mjs';
import { BaseExercise } from './exercise-base.mjs';
import { JOINTS } from '../biomechanics/landmark-indices.mjs';
import { angleAt, selectBilateralAngle } from '../biomechanics/angle-calculations.mjs';
import { defaultFramingAssistant } from '../tracking/framing-assistant.mjs';

// Classroom trace acceptance, not a claim about physical contact or live accuracy.
const OBSERVED_HOLD_MS = 300;
const MAX_OBSERVED_STEP_MS = 150;

function chairObservation(frame, side, threshold) {
  const { landmarks, width, height, orientation, tilt, confirmation } = frame;
  const setup = defaultFramingAssistant.evaluate(landmarks, 'sit_to_stand', {
    width, height, orientation, tilt, confirmation, threshold, setupGuidance: false,
  }).readiness;
  if (setup.state !== 'ready') return { reason: setup.reason };
  if (setup.side !== side) return { reason: 'side-conflict' };
  const [shoulder, hip, knee, ankle] = ['Shoulder', 'Hip', 'Knee', 'Ankle'].map(joint => landmarks[JOINTS[side + joint]]);
  return { knee: angleAt(hip, knee, ankle, width, height, threshold),
    hip: angleAt(shoulder, hip, knee, width, height, threshold) };
}

function interruptAttempt(state, reason, status) {
  if (state.attempt) state.interruption = { firstMotionMs: state.attempt.firstMotionMs, reason };
  Object.assign(state, { attempt: null, lastSeatedMs: null, poseSinceMs: null, phase: 'seated',
    seatedConfirmed: false, status, observationIssue: reason });
}

export class SitToStandExercise extends BaseExercise {
  constructor({ observationSide = null, ...options } = {}) {
    super({
      id: 'sit_to_stand',
      name: 'Sit-to-Stand',
      type: 'repetition',
      recommendedCamera: 'side',
      description: 'Measures transitions between seated chair position and upright standing. Side camera angle recommended.',
      requiredLandmarks: [
        JOINTS.leftShoulder, JOINTS.rightShoulder,
        JOINTS.leftHip, JOINTS.rightHip,
        JOINTS.leftKnee, JOINTS.rightKnee,
        JOINTS.leftAnkle, JOINTS.rightAnkle,
      ],
      ...options,
    });
    // The registry uses the default. Only the built-in trace lesson opts in.
    this.observationSide = observationSide;
  }

  createState() {
    return {
      phase: 'seated', // 'seated' | 'rising' | 'standing' | 'sitting'
      // A stand only counts once a seated posture has actually been observed, so a
      // user who starts standing and sits down is not credited with a repetition.
      seatedConfirmed: false,
      reps: 0,
      seatedFrames: 0,
      standingFrames: 0,
      enteredStandingAt: null,
      lastRepAt: -Infinity,
      status: 'waiting',
      kneeAngle: null,
      hipAngle: null,
      ...(this.observationSide !== null && {
        lastTimeMs: null, lastSeatedMs: null, poseSinceMs: null,
        attempt: null, lastCycle: null, interruption: null, observationIssue: null,
      }),
    };
  }

  update(state, frame) {
    const { angles, landmarks, timestampMs, trackingQuality } = frame;
    const next = { ...state };
    const observing = this.observationSide !== null;
    const preset = this.getPresetConfig();
    let knee, hip;

    if (observing) {
      const ordered = Number.isFinite(timestampMs) && timestampMs >= 0 &&
        (state.lastTimeMs === null || timestampMs > state.lastTimeMs);
      const gap = ordered && state.lastTimeMs !== null && timestampMs - state.lastTimeMs > MAX_OBSERVED_STEP_MS;
      if (ordered) next.lastTimeMs = timestampMs;
      const observation = !ordered ? { reason: 'invalid-time' }
        : gap ? { reason: 'frame-gap' }
          : trackingQuality === 'lost' ? { reason: 'no-pose' }
            : chairObservation(frame, this.observationSide, preset.confidenceThreshold);
      ({ knee, hip } = observation);
      if (!Number.isFinite(knee) || !Number.isFinite(hip)) {
        interruptAttempt(next, observation.reason ?? 'geometry', 'observation-unavailable');
        next.kneeAngle = next.hipAngle = null;
        return next;
      }
      next.observationIssue = null;
    } else if (trackingQuality === 'lost') {
      next.status = 'tracking-lost';
      next.phase = 'seated';
      next.seatedConfirmed = false;
      next.standingFrames = 0;
      next.seatedFrames = 0;
      next.kneeAngle = null;
      next.hipAngle = null;
      return next;
    } else {
      // Legacy side-on estimates favor the more visible side when possible.
      knee = selectBilateralAngle(angles, landmarks, 'Knee');
      const hipRaw = selectBilateralAngle(angles, landmarks, 'Hip');
      hip = Number.isFinite(hipRaw) ? Math.round(hipRaw) : null;
    }

    next.kneeAngle = knee;
    next.hipAngle = hip;

    if (!Number.isFinite(knee) || !Number.isFinite(hip)) {
      next.status = 'partial-tracking';
      return next;
    }

    const standThreshold = 155 - preset.angleToleranceDeg;
    const sitThreshold = 110 + preset.angleToleranceDeg;
    const holdFrames = preset.requiredHoldFrames;
    const seated = knee <= sitThreshold && hip <= sitThreshold + 10;
    const upright = knee >= standThreshold && hip >= standThreshold - 10;

    switch (state.phase) {
      case 'seated':
        if (observing && seated) {
          next.poseSinceMs ??= timestampMs;
          next.seatedConfirmed ||= timestampMs - next.poseSinceMs >= OBSERVED_HOLD_MS;
          next.lastSeatedMs = timestampMs;
        } else if (observing) {
          next.poseSinceMs = null;
        } else if (knee <= sitThreshold) {
          next.seatedConfirmed = true;
        }
        if (!next.seatedConfirmed) {
          next.status = 'sit-to-begin';
        } else if (knee > sitThreshold + 15) {
          next.phase = 'rising';
          next.status = 'rising';
          next.standingFrames = 0;
          if (observing) {
            next.attempt = { riseStartMs: state.lastSeatedMs, firstMotionMs: timestampMs };
            next.poseSinceMs = upright ? timestampMs : null;
          }
        } else {
          next.status = 'seated-ready';
        }
        break;

      case 'rising':
        if (upright) {
          next.standingFrames++;
          if (observing) next.poseSinceMs ??= timestampMs;
          if (observing ? timestampMs - next.poseSinceMs >= OBSERVED_HOLD_MS : next.standingFrames >= holdFrames) {
            next.phase = 'standing';
            next.enteredStandingAt = timestampMs;
            next.status = 'standing-hold';
            next.standingFrames = 0;
            if (observing) next.attempt = { ...state.attempt, uprightMs: next.poseSinceMs };
          }
        } else if (observing) {
          next.poseSinceMs = null;
          if (seated) {
            interruptAttempt(next, 'partial', 'partial-rise');
            next.poseSinceMs = timestampMs;
          }
        } else if (knee < sitThreshold) {
          // Returned back without reaching stand
          next.phase = 'seated';
          next.status = 'seated-ready';
        }
        break;

      case 'standing':
        if (observing && seated) {
          // Without a lowering frame there is no resolvable return interval.
          interruptAttempt(next, 'unresolved-return', 'unresolved-return');
          next.poseSinceMs = timestampMs;
        } else if (observing ? !upright : knee < standThreshold - 15) {
          next.phase = 'sitting';
          next.status = 'lowering';
          next.seatedFrames = 0;
          if (observing) {
            next.attempt = { ...state.attempt, loweringMs: timestampMs };
            next.poseSinceMs = null;
          }
        }
        break;

      case 'sitting':
        if (seated) {
          next.seatedFrames++;
          if (observing) next.poseSinceMs ??= timestampMs;
          const held = observing ? timestampMs - next.poseSinceMs >= OBSERVED_HOLD_MS
            : next.seatedFrames >= holdFrames && timestampMs - next.lastRepAt >= preset.minPhaseDurationMs;
          if (held) {
            next.reps++;
            next.lastRepAt = timestampMs;
            next.phase = 'seated';
            next.status = 'completed';
            next.seatedFrames = 0;
            if (observing) {
              const { riseStartMs, uprightMs, loweringMs } = state.attempt;
              next.lastCycle = { riseStartMs, uprightMs, loweringMs, seatedMs: next.poseSinceMs, confirmedMs: timestampMs };
              next.attempt = null;
              next.lastSeatedMs = timestampMs;
            }
          }
        } else if (observing) {
          next.poseSinceMs = null;
          if (upright) interruptAttempt(next, 'return-reversed', 'return-reversed');
        } else if (knee >= standThreshold) {
          next.phase = 'standing';
          next.status = 'standing-hold';
        }
        break;
    }

    return next;
  }

  getFeedback(state) {
    if (state.status === 'tracking-lost' || !Number.isFinite(state.kneeAngle)) {
      return 'Body tracking lost. Ensure chair and full body are visible from the side.';
    }
    const map = {
      waiting: 'Start seated on a stable chair with side profile to camera.',
      'sit-to-begin': 'Sit down on the chair to begin. Counting starts from a seated position.',
      'seated-ready': 'Seated position detected. Stand up smoothly to begin.',
      rising: 'Rising... Extend hips and knees fully into standing.',
      'standing-hold': 'Standing detected. Now sit back down in a controlled motion.',
      lowering: 'Lowering toward the seat...',
      completed: 'Full repetition counted! Ready for next stand.',
    };
    return map[state.status] ?? 'Maintain side-profile visibility.';
  }

  getTelemetry(state) {
    return [
      { label: 'STANDS', value: state.reps, highlight: true },
      { label: 'PHASE', value: state.phase.toUpperCase() },
      { label: 'KNEE', value: formatAngle('Knee', state.kneeAngle) },
      { label: 'HIP', value: formatAngle('Hip', state.hipAngle) },
    ];
  }
}

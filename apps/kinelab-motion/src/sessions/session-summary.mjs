import { analyzeReps, DEFAULT_QUALITY_GATE, profileFor, REST_TOLERANCE_DEG, sampleFrame } from '../exercises/rep-analysis.mjs';
import { defaultExerciseRegistry } from '../exercises/exercise-registry.mjs';
import { MAX_MEASUREMENT_GAP_MS } from '../tracking/measurement-gate.mjs';
import { offlineSessionFrames } from './offline-analysis.mjs';

const cameraViews = new Set(['front', 'side', 'oblique']);
const isTime = t => Number.isFinite(t) && t >= 0;
const isInterior = value => Number.isFinite(value) && value >= 0 && value <= 180;

// Use the same reset boundaries as the rep export, but ignore the count already
// present when recording began. A multi-step jump cannot identify a single cycle.
function counterEvents(frames) {
  if (!frames.every(f => Number.isSafeInteger(f?.reps) && f.reps >= 0)) return null;
  const events = new Map();
  let set = 1, steps = 0;
  for (let i = 1; i < frames.length; i++) {
    const delta = frames[i].reps - frames[i - 1].reps;
    if (delta < 0) set++;
    if (delta > 0) steps += delta;
    if (delta === 1) events.set(`${set}:${frames[i].reps}`, i);
  }
  return Number.isSafeInteger(steps) ? { steps, events } : null;
}

function primarySample(profile, frame) {
  const pair = ['left', 'right'].map(side => frame.angles?.[side + profile.joint]);
  if (pair.some(value => value != null && !isInterior(value))) return null;
  const sample = sampleFrame(profile, frame);
  return isInterior(sample.angle) && sample.conf >= DEFAULT_QUALITY_GATE && sample.conf <= 1 ? sample : null;
}

/** Local, allowlisted observations. Optional analysis is the same replay/CSV computation. */
export function summarizeObservation(session, { analysis } = {}) {
  const frames = Array.isArray(session?.frames) ? session.frames : [];
  const exerciseId = typeof session?.exerciseId === 'string' ? session.exerciseId.replaceAll('-', '_') : '';
  const exercise = defaultExerciseRegistry.get(exerciseId);
  const profile = exercise && profileFor(exerciseId);
  const mixed = session?.mixedExercise === true;
  const views = new Set();
  const times = new Map();
  let observed = 0, timeGap = false;
  const validTime = frames.map((f, i) => {
    const t = f?.timeMs;
    const valid = isTime(t) && (i === 0 || (isTime(frames[i - 1]?.timeMs) && t > frames[i - 1].timeMs));
    if (!valid || (i && t - frames[i - 1].timeMs > MAX_MEASUREMENT_GAP_MS)) timeGap = true;
    // An ambiguous timestamp must not identify a rep endpoint.
    if (isTime(t)) times.set(t, times.has(t) ? undefined : i);
    if (valid && f.status !== 'tracking-lost' && cameraViews.has(f.observation?.view)) {
      observed++;
      views.add(f.observation.view);
    }
    return valid;
  });
  const kind = !views.size ? 'unknown' : views.size > 1 ? 'mixed' : views.values().next().value;
  const limits = [];
  const result = {
    movement: mixed ? 'Multiple movement modes' : exercise?.name ?? (exerciseId === 'free' ? 'Free tracking' : null),
    view: { kind, observed, total: frames.length }, coverage: null,
    observedReps: null, counterSteps: null, meanDurationMs: null, meanRomDeg: null,
    limits,
  };
  if (!frames.length) limits.push('empty');
  if (mixed) limits.push('mixed-exercises');
  if (exerciseId === 'single_leg_balance') limits.push('stance-teaching-only');
  else if (!profile) limits.push('no-rep-profile');
  if (timeGap) limits.push('time-gap');
  if (frames.length && !frames.some(f => typeof f?.observation?.counterEligible === 'boolean')) limits.push('no-provenance');
  if (!frames.length || !profile || mixed || limits.includes('no-provenance')) return result;

  const usable = frames.map((f, i) => validTime[i] && f.observation?.view === exercise.recommendedCamera &&
    f.observation?.counterEligible === true && f.status !== 'tracking-lost' && Boolean(primarySample(profile, f)));
  const usableCount = usable.filter(Boolean).length;
  result.coverage = { joint: profile.joint, usable: usableCount, total: frames.length };
  if (usableCount < frames.length) limits.push('frame-gaps');

  const counter = counterEvents(frames);
  if (!counter) {
    limits.push('invalid-counter');
    return result;
  }
  result.counterSteps = counter.steps;
  if (counter.steps === 0) {
    if (frames.length >= 2 && usableCount === frames.length && !timeGap) result.observedReps = 0;
    return result;
  }

  if (!usableCount) {
    limits.push('unmeasured-reps');
    return result;
  }
  const offline = analysis?.frames ?? offlineSessionFrames(frames).frames;
  const reps = analysis?.reps ?? analyzeReps(offline, exerciseId);
  let count = 0, time = 0, rom = 0;
  for (const rep of reps) {
    const counted = counter.events.get(`${rep.set}:${rep.index}`);
    const first = times.get(rep.startMs), peak = times.get(rep.extremeMs), last = times.get(rep.endMs);
    if (rep.quality !== 'ok' || rep.partial || counted === undefined || !(first < peak && peak < last && peak < counted) ||
        !(rep.durationMs > 0) || !isInterior(rep.romDeg) || !isInterior(rep.startAngle) || !isInterior(rep.extremeAngle)) continue;
    // Check original observations across the entire cycle and through the count.
    // An analysis/CSV row may tolerate a short dropout or finalize on Stop before return.
    const end = Math.max(last, counted);
    if (!usable.slice(first, end + 1).every((valid, i) => valid &&
      (i === 0 || frames[first + i].timeMs - frames[first + i - 1].timeMs <= MAX_MEASUREMENT_GAP_MS))) continue;
    const returned = primarySample(profile, offline[last]);
    if (!returned || (profile.direction === 'min' ? rep.startAngle - returned.angle : returned.angle - rep.startAngle)
        > REST_TOLERANCE_DEG) continue;
    count++;
    time += rep.durationMs;
    rom += rep.romDeg;
  }
  if (count < counter.steps) limits.push('unmeasured-reps');
  if (count) {
    result.observedReps = count;
    result.meanDurationMs = Math.round(time / count);
    result.meanRomDeg = Math.round(10 * rom / count) / 10;
  }
  return result;
}

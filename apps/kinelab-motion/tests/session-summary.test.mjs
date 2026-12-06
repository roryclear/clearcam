import test from 'node:test';
import assert from 'node:assert/strict';
import { summarySessions } from './fixtures/session-summaries.mjs';
import { analyzeReps } from '../src/exercises/rep-analysis.mjs';
import { offlineSessionFrames } from '../src/sessions/offline-analysis.mjs';
import { exportRepsToCSV, exportToJSON } from '../src/sessions/export-helpers.mjs';
import { SessionRecorder } from '../src/sessions/session-recorder.mjs';
import { MeasurementGate } from '../src/tracking/measurement-gate.mjs';
import { ViewOrientationEstimator } from '../src/biomechanics/view-orientation.mjs';

import { summarizeObservation } from '../src/sessions/session-summary.mjs';

const csv = session => exportRepsToCSV(analyzeReps(offlineSessionFrames(session.frames).frames, session.exerciseId));
const measures = result => [result.observedReps, result.meanDurationMs, result.meanRomDeg];

test('empty session does not turn missing measurements into zeros', () => {
  const result = summarizeObservation(summarySessions().empty);
  assert.deepEqual(result.view, { kind: 'unknown', observed: 0, total: 0 });
  assert.equal(result.coverage, null);
  assert.deepEqual(measures(result), [null, null, null]);
});

test('complete recorded cycle reconciles with timestamps and interior degrees in rep CSV', () => {
  const { valid } = summarySessions();
  const result = summarizeObservation(valid);
  assert.equal(result.movement, 'Squat');
  assert.deepEqual(result.view, { kind: 'side', observed: 21, total: 21 });
  assert.deepEqual(result.coverage, { joint: 'Knee', usable: 21, total: 21 });
  assert.equal(result.counterSteps, 1);
  assert.deepEqual(measures(result), [1, 1400, 75]);
  assert.equal(csv(valid).trim().split('\n')[1], '1,1,300,1700,1400,700,700,170,95,75,0.95,0,ok');
});

test('a gap withholds its cycle even if legacy CSV quality tolerated it', () => {
  const { partial } = summarySessions();
  assert.match(csv(partial).trim().split('\n')[2], /^2,1,.*?,ok$/);
  const result = summarizeObservation(partial);
  assert.deepEqual(result.view, { kind: 'side', observed: 41, total: 42 });
  assert.deepEqual(result.coverage, { joint: 'Knee', usable: 41, total: 42 });
  assert.equal(result.counterSteps, 2);
  assert.deepEqual(measures(result), [1, 1400, 75]);
  assert.ok(result.limits.includes('unmeasured-reps'));
});

test('a counter step at the end is not a measured repetition without a full return', () => {
  const result = summarizeObservation(summarySessions().truncated);
  assert.equal(result.counterSteps, 1);
  assert.deepEqual(measures(result), [null, null, null]);
  assert.ok(result.limits.includes('unmeasured-reps'));
});

test('a return past the start posture qualifies in the same direction as the rep CSV', () => {
  const { valid } = summarySessions();
  const frames = valid.frames.map((f, i) => ({ ...f, angles: {
    leftKnee: i < 4 ? 162 : i >= 17 ? 180 : Math.min(f.angles.leftKnee, 147),
  } }));
  const session = { ...valid, frames };
  assert.equal(csv(session).trim().split('\n')[1], '1,1,300,1700,1400,700,700,162,95,67,0.95,0,ok');
  assert.deepEqual(measures(summarizeObservation(session)), [1, 1400, 67]);
});

test('qualified frames can establish zero new repetitions without inventing tempo or ROM', () => {
  const { zero } = summarySessions();
  const priorCount = { ...zero, finalReps: 7, frames: zero.frames.map(f => ({ ...f, reps: 7 })) };
  const result = summarizeObservation(priorCount);
  assert.equal(result.counterSteps, 0);
  assert.deepEqual(measures(result), [0, null, null]);
});

test('a long unsampled interval prevents a cycle from counting as observed', () => {
  const { valid } = summarySessions();
  const frames = valid.frames.map((f, i) => ({ ...f, timeMs: f.timeMs + (i >= 11 ? 450 : 0) }));
  const result = summarizeObservation({ ...valid, frames });
  assert.ok(result.limits.includes('time-gap'));
  assert.deepEqual(measures(result), [null, null, null]);
});

test('a counter jump reports unmatched steps, not one verified cycle', () => {
  const { valid } = summarySessions();
  const result = summarizeObservation({ ...valid, frames: valid.frames.map(f => ({ ...f, reps: 2 * f.reps })) });
  assert.equal(result.counterSteps, 2);
  assert.deepEqual(measures(result), [null, null, null]);
});

test('legacy camera view is unknown; recommendation and alignment metadata are not recording evidence', () => {
  const { legacy } = summarySessions();
  const result = summarizeObservation({ ...legacy, alignment: { measurement: { view: 'side' } } });
  assert.deepEqual(result.view, { kind: 'unknown', observed: 0, total: 21 });
  assert.equal(result.coverage, null);
  assert.deepEqual(measures(result), [null, null, null]);
  assert.ok(result.limits.includes('no-provenance'));
});

test('mixed camera views are disclosed; a cycle crossing the wrong view is unavailable', () => {
  const { valid } = summarySessions();
  const frames = valid.frames.map((f, i) => i === 10 ? { ...f, observation: { ...f.observation, view: 'front' } } : f);
  const result = summarizeObservation({ ...valid, frames });
  assert.deepEqual(result.view, { kind: 'mixed', observed: 21, total: 21 });
  assert.deepEqual(result.coverage, { joint: 'Knee', usable: 20, total: 21 });
  assert.deepEqual(measures(result), [null, null, null]);
});

test('single-leg stance does not turn a recording duration into a measured hold', () => {
  const { valid } = summarySessions();
  const result = summarizeObservation({ ...valid, exerciseId: 'single_leg_balance' });
  assert.equal(result.coverage, null);
  assert.deepEqual(measures(result), [null, null, null]);
  assert.ok(result.limits.includes('stance-teaching-only'));
});

test('result is a deterministic allowlist of observations, not a copy of the recording', () => {
  const a = summarizeObservation(summarySessions().valid);
  assert.deepEqual(a, summarizeObservation(summarySessions().valid));
  assert.doesNotMatch(JSON.stringify(a), /pt26-valid|2026-01-01|SYNTHETIC_IDENTIFIER|RAW_MEDIA|landmarks|video/i);
});

test('recorder persists a current coarse view, not a partial torso or a stale observation', () => {
  const estimator = new ViewOrientationEstimator();
  const gate = new MeasurementGate();
  const recorder = new SessionRecorder();
  recorder.start({ exerciseId: 'squat' });
  const torso = Array.from({ length: 33 }, (_, i) => ({ x: i % 2 ? 0.4 : 0.402, y: 0.6, z: i % 2 ? 0 : 0.4, visibility: 0.95 }));
  const partial = torso.map((p, i) => i === 23 ? null : p);
  for (const [i, world, issue, exerciseId] of [[1, torso, null, 'squat'], [2, partial, null, 'squat'],
    [3, torso, 'stale-frame', 'squat'], [4, torso, null, 'shoulder_flexion']]) {
    const timeMs = recorder.startTimeMs + i * 100;
    const context = { streamEpoch: 1, frameId: i, timeMs, width: 640, height: 480, issue };
    const measurement = gate.update({ context, view: estimator.update(world, timeMs), quality: 'good',
      observedLandmarks: torso, landmarks: torso, recommendedView: 'side', exerciseId });
    recorder.recordFrame({ measurement });
  }
  const persisted = JSON.parse(exportToJSON(recorder.stop()));
  assert.deepEqual(persisted.frames.map(f => f.observation?.view), ['side', null, null, 'side']);
  assert.equal(persisted.frames[2].observation.counterEligible, false);
  const result = summarizeObservation(persisted);
  assert.equal(result.movement, 'Multiple movement modes');
  assert.deepEqual(measures(result), [null, null, null]);
});

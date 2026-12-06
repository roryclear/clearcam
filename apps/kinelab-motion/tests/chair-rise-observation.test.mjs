import assert from 'node:assert/strict';
import test from 'node:test';
import { SitToStandExercise } from '../src/exercises/sit-to-stand-exercise.mjs';
import { chairTraces } from '../teaching/sit-to-stand-traces.mjs';

// A threshold-only crossing, stale continuity, a switched limb, or an unconfirmed
// return must fail against the corresponding independently labeled timeline.
for (const { id, frames, cycles, censored, finalCount } of chairTraces) {
  test(`Chair rise: ${id} matches independently labeled cycles and censors`, t => {
    const exercise = new SitToStandExercise({ observationSide: 'left' });
    let state = exercise.createState();
    const observed = [], censors = [];
    for (const frame of frames) {
      if (frame.reset) {
        if (state.attempt) censors.push([state.attempt.firstMotionMs, frame.timestampMs, 'reset']);
        state = exercise.reset(state);
      }
      const before = state;
      state = exercise.update(state, frame);
      if (state.reps > before.reps) {
        const { riseStartMs, uprightMs, loweringMs, seatedMs, confirmedMs } = state.lastCycle;
        observed.push([riseStartMs, uprightMs, loweringMs, seatedMs, confirmedMs]);
        assert.equal(confirmedMs, frame.timestampMs, 'emit only when the seated hold is confirmed');
        assert.equal(state.reps, before.reps + 1, 'count exactly once');
      }
      if (state.interruption && state.interruption !== before.interruption) {
        censors.push([state.interruption.firstMotionMs, frame.timestampMs, state.interruption.reason]);
      }
    }
    if (state.attempt) censors.push([state.attempt.firstMotionMs, frames.at(-1).timestampMs, 'incomplete']);
    const result = { id, annotated: { cycles, censored, finalCount },
      actual: { cycles: observed, censored: censors, finalCount: state.reps } };
    t.diagnostic(JSON.stringify(result));
    assert.deepEqual(observed, cycles, 'emitted boundaries in source-clock milliseconds');
    assert.deepEqual(censors, censored, 'censored intervals and reasons');
    assert.equal(state.reps, finalCount);
    if (id === 'reset' || !observed.length) assert.equal(state.lastCycle, null, 'no stale or inferred timing');
  });
}

test('Chair rise: posture without current near-side observation is not accepted from provided angles', () => {
  const exercise = new SitToStandExercise({ observationSide: 'left' });
  const full = chairTraces.find(trace => trace.id === 'full');
  let state = exercise.createState();
  for (const frame of full.frames.slice(0, 16)) {
    state = exercise.update(state, { timestampMs: frame.timestampMs,
      angles: /seated/.test(frame.pose) ? { leftKnee: 90, leftHip: 90 } : { leftKnee: 170, leftHip: 170 } });
  }
  assert.equal(state.status, 'observation-unavailable');
  assert.equal(state.lastCycle, null);
});

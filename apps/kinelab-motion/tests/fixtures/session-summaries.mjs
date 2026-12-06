// Authored telemetry only: 100 ms samples of one returning knee excursion.
const knee = [170, 170, 170, 160, 150, 140, 130, 120, 110, 100, 95, 100, 110, 120, 130, 140, 150, 160, 170, 170, 170];
const landmarks = Array.from({ length: 33 }, () => [0.5, 0.5, 0, 0.95]);
const cycle = (offset = 0) => knee.map((angle, i) => ({
  timeMs: offset + i * 100,
  angles: { leftKnee: angle, rightKnee: null },
  landmarks,
  status: i < 3 ? 'ready' : i < 10 ? 'descending' : i < 17 ? 'rise' : 'completed',
  reps: i < 17 ? 0 : 1,
  observation: { view: 'side', counterEligible: true },
}));

// These sentinel fields must never be included in the resulting summary.
const session = (name, frames) => ({
  id: `pt26-${name}`, exerciseId: 'squat', recordedAt: '2026-01-01T00:00:00Z',
  frames, frameCount: frames.length, finalReps: frames.at(-1)?.reps ?? 0,
  durationMs: frames.at(-1)?.timeMs ?? 0, hasVideo: false,
  privateNote: 'SYNTHETIC_IDENTIFIER_NOT_FOR_SUMMARY', videoBlob: 'RAW_MEDIA_NOT_FOR_SUMMARY',
});

export function summarySessions() {
  const valid = cycle();
  const second = cycle(2100);
  second[5] = { ...second[5], angles: { leftKnee: null, rightKnee: null },
    observation: { view: null, counterEligible: false } };
  return {
    empty: session('empty', []),
    partial: session('partial', [...valid, ...second]),
    valid: session('valid', valid),
    zero: session('zero', valid.slice(0, 3)),
    truncated: session('truncated', valid.slice(0, 18).map((f, i) => i === 17
      ? { ...f, angles: { leftKnee: 155, rightKnee: null } } : f)),
    legacy: session('legacy', valid.map(({ observation, ...frame }) => frame)),
  };
}

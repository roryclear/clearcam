import { buildSessionAlignment } from './session-alignment.mjs';

export function compareSessions(a, b, angleKey, mode = 'time') {
  return {
    angleKey, mode,
    ...buildSessionAlignment(a, b, angleKey, mode),
    repDelta: (b?.finalReps ?? 0) - (a?.finalReps ?? 0),
    durationDeltaMs: (b?.durationMs ?? 0) - (a?.durationMs ?? 0),
    frameCountA: a?.frames?.length ?? 0,
    frameCountB: b?.frames?.length ?? 0,
  };
}

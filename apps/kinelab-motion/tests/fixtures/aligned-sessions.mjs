// Original synthetic chair-squat-shaped angle traces; no pose data or participant media.
export function alignedSessions(mode = 'time', { missing = [], rateA = 25, rateB = 40 } = {}) {
  return [0, 1].map(i => {
    const start = i ? 200 : 100;
    const turn = mode === 'phase' && i ? 600 : 400;
    const end = mode === 'phase' && i ? 1040 : 800;
    const rate = i ? rateB : rateA;
    const durationMs = start + end;
    const frames = [];
    for (let t = 0; t <= end; t += rate) {
      if (i && missing.some(([from, to, kind]) => t >= from && t <= to && kind === 'omitted')) continue;
      const lost = i && missing.some(([from, to]) => t >= from && t <= to);
      const phase = t <= turn ? t / turn : 1 - (t - turn) / (end - turn);
      frames.push({ timeMs: start + t, angles: { leftKnee: lost ? null : 160 - 80 * phase + 6 * i } });
    }
    return {
      id: `pt25-synthetic-${i ? 'b' : 'a'}`, exerciseId: 'squat', frameCount: frames.length,
      durationMs, finalReps: 1, frames, hasVideo: true,
      alignment: {
        version: 1,
        measurement: { side: 'left', view: 'side', source: 'synthetic-geometry', convention: 'interior', config: 'pt25-fixture-v1', joint: 'leftKnee' },
        time: { clockId: 'pt25-common-trigger', anchors: [[start, 500], [start + end / 2, 500 + end / 2], [durationMs, 500 + end]] },
        phase: { source: 'independent-annotation', cycle: 'squat', anchors: { start, turn: start + turn, end: durationMs } },
        videoAnchors: [[start, start + 100 * i], [start + end / 2, start + end / 2 + 100 * i], [durationMs, durationMs + 100 * i]],
      },
    };
  });
}

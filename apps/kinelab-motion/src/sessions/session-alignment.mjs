import { frameIndexAtOrBefore } from './timeline-player.mjs';

const MAX_GAP_MS = 50;
const MIN_COVERAGE = 0.9;
const EPSILON = 1e-7;
const SIDES = ['a', 'b'];
const known = value => typeof value === 'string' && !!value.trim() && !/^(unknown|unspecified|auto)$/i.test(value.trim());
const time = value => Number.isFinite(value) && value >= 0;
const angle = value => Number.isFinite(value) && value >= 0 && value <= 180 ? value : null;

// Fit only the two outer clock markers. An independent interior marker must
// check the map (PT 08 §4); never fit to motion or extrapolate.
function verifiedClock(anchors) {
  if (!Array.isArray(anchors) || anchors.length < 3 || !anchors.every((p, i) =>
    Array.isArray(p) && p.length === 2 && time(p[0]) && time(p[1]) &&
    (!i || (p[0] > anchors[i - 1][0] && p[1] > anchors[i - 1][1])))) return null;
  const [lo, first] = anchors[0], [hi, last] = anchors.at(-1);
  const firstOffset = first - lo, lastOffset = last - hi;
  const offsetOnly = Math.abs(firstOffset - lastOffset) <= 10;
  const rate = offsetOnly ? 1 : (last - first) / (hi - lo);
  const origin = offsetOnly ? lo + (firstOffset + lastOffset) / 2 : first;
  const map = t => origin + (t - lo) * rate;
  if (!time(origin) || !Number.isFinite(map(hi)) || map(hi) - origin <= EPSILON ||
      !anchors.every(([t, observed]) => Math.abs(map(t) - observed) <= 20)) return null;
  return {
    lo: origin, hi: map(hi),
    toVideoMs: t => t >= lo - EPSILON && t <= hi + EPSILON ? map(Math.max(lo, Math.min(hi, t))) : null,
    toSessionMs: t => lo + (t - origin) / rate,
  };
}

function sample(frames, joint, t) {
  const i = frameIndexAtOrBefore(frames, t + EPSILON);
  if (i < 0) return null;
  const p = frames[i], v = angle(p.angles?.[joint]);
  if (Math.abs(p.timeMs - t) <= EPSILON || v === null) return v;
  const q = frames[i + 1], w = angle(q?.angles?.[joint]);
  if (w === null || q.timeMs - p.timeMs > MAX_GAP_MS) return null;
  return v + (w - v) * (t - p.timeMs) / (q.timeMs - p.timeMs);
}

function phaseAxis(session, joint) {
  const { source, cycle, anchors } = session.alignment.phase ?? {};
  if (source !== 'independent-annotation' || !known(cycle) || !anchors) return null;
  const { start, turn, end } = anchors;
  if (![start, turn, end].every(t => time(t) && sample(session.frames, joint, t) !== null) ||
      !(start < turn && turn < end)) return null;
  return {
    cycle,
    toSessionMs: p => p <= 50 ? start + (turn - start) * p / 50 : turn + (end - turn) * (p - 50) / 50,
    fromSessionMs: t => t <= turn ? (t - start) * 50 / (turn - start) : 50 + (t - turn) * 50 / (end - turn),
  };
}

/**
 * Shared chart/seek axis: ms from the common window start, or % of one
 * independently annotated cycle. A missing angle need not prevent a verified
 * video seek. Raw angle samples stay in recorded interior degrees.
 */
export function buildSessionAlignment(a, b, angleKey, mode) {
  const reject = (reason, support) => ({ reason, meanDeltaDeg: null, maxDeltaDeg: null, ...support });
  const sessions = { a, b };
  const pair = fn => ({ a: fn(a, 'a'), b: fn(b, 'b') });
  const meta = pair(s => s?.alignment?.version === 1 ? s.alignment.measurement : null);
  if (a?.id && a.id === b?.id) return reject('same-session');
  if (!known(a?.exerciseId) || a.exerciseId !== b?.exerciseId || !meta.a || !meta.b ||
      meta.a.convention !== 'interior' || meta.a.joint !== angleKey ||
      !['left', 'right'].includes(meta.a.side) || !known(angleKey) || !angleKey.startsWith(meta.a.side) ||
      !['side', 'view', 'source', 'convention', 'config', 'joint'].every(key =>
        known(meta.a[key]) && meta.a[key] === meta.b[key])) return reject('incompatible-measurement');
  if (!SIDES.every(side => {
    const frames = sessions[side].frames;
    return Array.isArray(frames) && frames.length >= 2 && frames.every((f, i) =>
      time(f?.timeMs) && (!i || f.timeMs > frames[i - 1].timeMs));
  })) return reject('invalid-timeline');

  let axes, extent, overlap = 1;
  if (mode === 'time') {
    const clocks = pair(s => verifiedClock(s.alignment.time?.anchors));
    const clockId = a.alignment.time?.clockId;
    if (!clocks.a || !clocks.b || !known(clockId) || clockId !== b.alignment.time?.clockId) return reject('unverified-time');
    const start = Math.max(clocks.a.lo, clocks.b.lo);
    extent = Math.min(clocks.a.hi, clocks.b.hi) - start;
    overlap = Math.max(0, extent) / Math.min(clocks.a.hi - clocks.a.lo, clocks.b.hi - clocks.b.lo);
    if (overlap + EPSILON < MIN_COVERAGE) return reject('low-overlap', { overlap });
    axes = pair((_, side) => ({
      toSessionMs: p => clocks[side].toSessionMs(start + p),
      fromSessionMs: t => (clocks[side].toVideoMs(t) ?? NaN) - start,
    }));
  } else if (mode === 'phase') {
    axes = pair(s => phaseAxis(s, angleKey));
    if (!axes.a || !axes.b || axes.a.cycle !== axes.b.cycle) return reject('unverified-phase');
    extent = 100;
  } else return reject('unsupported-method');

  const videoClocks = pair(s => s.hasVideo ? verifiedClock(s.alignment.videoAnchors) : null);
  const at = position => {
    if (!Number.isFinite(position) || position < 0 || position > extent) return null;
    return { position, ...pair((s, side) => {
      const timeMs = axes[side].toSessionMs(position);
      return { timeMs, videoTimeMs: videoClocks[side]?.toVideoMs(timeMs) ?? null, angle: sample(s.frames, angleKey, timeMs) };
    }) };
  };

  // Include every native sample and the phase turn on the shared axis. Between
  // knots curves are linear or wholly unsupported. Checking interior support
  // preserves even a gap between finite endpoints and excludes it from deltas.
  const knots = new Set(mode === 'phase' ? [0, 50, extent] : [0, extent]);
  for (const side of SIDES) {
    for (const frame of sessions[side].frames) {
      const p = axes[side].fromSessionMs(frame.timeMs);
      if (p > EPSILON && p < extent - EPSILON) knots.add(p);
    }
  }
  const charts = { a: [], b: [] };
  const push = (side, p, v) => charts[side].push({ timeMs: p, angles: { [angleKey]: v } });
  let previous = null, covered = 0, area = 0, peak = 0;
  for (const position of [...knots].sort((x, y) => x - y)) {
    const point = at(position);
    if (previous) {
      const width = position - previous.position;
      const middle = at(previous.position + width / 2);
      for (const side of SIDES) if (middle[side].angle === null) push(side, middle.position, null);
      if (SIDES.every(side => [previous, middle, point].every(p => p[side].angle !== null))) {
        covered += width;
        if (mode === 'time') {
          const d0 = previous.b.angle - previous.a.angle, d1 = point.b.angle - point.a.angle;
          const u = Math.abs(d0), v = Math.abs(d1);
          area += width * (d0 * d1 < 0 ? (u * u + v * v) / (u + v) : u + v) / 2;
          peak = Math.max(peak, u, v);
        }
      }
    }
    for (const side of SIDES) push(side, position, point[side].angle);
    previous = point;
  }
  const coverage = Math.min(1, covered / extent);
  if (coverage + EPSILON < MIN_COVERAGE) return reject('low-coverage', { coverage, overlap });
  const round = value => Math.round(value * 100) / 100;
  return {
    reason: null, extent, overlap, coverage, charts, at, videoClocks,
    meanDeltaDeg: mode === 'time' ? round(area / covered) : null,
    maxDeltaDeg: mode === 'time' ? round(peak) : null,
  };
}

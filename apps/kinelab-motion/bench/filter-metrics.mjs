const mean = values => values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
const rms = values => values.length ? Math.sqrt(mean(values.map(x => x ** 2))) : null;
const ratio = (a, b) => b ? a / b : null;
export function median(values) {
  const sorted = values.toSorted((a, b) => a - b);
  const m = Math.floor(sorted.length / 2);
  return sorted.length ? (sorted.length % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2) : null;
}

function bracket(rows, time) {
  const right = rows.findIndex(row => row.timeMs >= time);
  const b = rows[right];
  const a = b?.timeMs === time ? b : rows[right - 1];
  return a && b && b.timeMs - a.timeMs <= 50 && !a.unsupported && !b.unsupported;
}

function crossing(rows, lo, hi, target, descending) {
  for (let i = 1; i < rows.length; i++) {
    const a = rows[i - 1], b = rows[i];
    if (a.timeMs < lo || b.timeMs > hi || b.timeMs - a.timeMs > 50 ||
        a.unsupported || b.unsupported || !Number.isFinite(a.value) || !Number.isFinite(b.value)) continue;
    const spans = descending ? a.value > target && b.value <= target : a.value < target && b.value >= target;
    if (spans) return a.timeMs + (b.timeMs - a.timeMs) * (target - a.value) / (b.value - a.value);
  }
  return null;
}

function supportsPeak(window, start, end, valid) {
  const times = window.filter(valid).map(r => r.timeMs);
  if (!times.length || times.length / window.length < 0.9) return false;
  const boundaries = [start, ...times, end];
  return boundaries.slice(1).every((time, i) => time - boundaries[i] <= 80);
}

export function scoreFilterTrial(trace, estimates) {
  if (trace.frames.length !== estimates.length) throw new Error('Missing scheduled rows');
  const rows = trace.frames.map((r, i) => {
    const { value, reason, reset } = estimates[i];
    return { ...r, value, reason, reset };
  });
  const coverage = { scheduled: rows.length, observable: 0, observableValid: 0, unsupported: 0, falseValid: 0 };
  const rejections = {}, unsupportedReasons = {};
  const errors = [], jitter = [], holds = [];
  rows.forEach((r, i) => {
    if (r.reason) rejections[r.reason] = (rejections[r.reason] ?? 0) + 1;
    const valid = Number.isFinite(r.value);
    if (r.unsupported) {
      coverage.unsupported++;
      unsupportedReasons[r.unsupported] = (unsupportedReasons[r.unsupported] ?? 0) + 1;
      if (valid) coverage.falseValid++;
      return;
    }
    coverage.observable++;
    if (!valid) return;
    coverage.observableValid++;
    errors.push(r.value - r.truthDeg);
    if (r.hold) {
      holds.push(r.value);
      const prev = rows[i - 1];
      if (prev?.hold && !prev.unsupported && Number.isFinite(prev.value) && r.timeMs - prev.timeMs <= 50) {
        jitter.push(r.value - prev.value);
      }
    }
  });
  const peaks = { attempted: trace.cycles.length, eligible: 0, errorsDeg: [] };
  const crossings = { attempted: trace.cycles.length * 2, eligible: 0, delaysMs: [] };
  for (const { startMs, turnMs, endMs, restDeg, peakDeg } of trace.cycles) {
    const window = rows.filter(r => r.timeMs >= startMs && r.timeMs <= endMs);
    if (bracket(rows, startMs) && bracket(rows, endMs) && bracket(rows, turnMs) &&
        supportsPeak(window, startMs, endMs, r => !r.unsupported)) {
      peaks.eligible++;
      const valid = r => !r.unsupported && Number.isFinite(r.value);
      if (supportsPeak(window, startMs, endMs, valid)) {
        peaks.errorsDeg.push(Math.abs(Math.min(...window.filter(valid).map(r => r.value)) - peakDeg));
      }
    }
    for (const [lo, hi, descending] of [[startMs, turnMs, true], [turnMs, endMs, false]]) {
      const referenceMs = (lo + hi) / 2;
      if (!bracket(rows, referenceMs)) continue;
      crossings.eligible++;
      const time = crossing(rows, lo, hi, (restDeg + peakDeg) / 2, descending);
      if (time !== null) crossings.delaysMs.push(time - referenceMs);
    }
  }
  const center = mean(holds);
  return { seed: trace.seed, coverage, unsupportedReasons, rejections,
    resets: rows.filter(r => r.reset).length, errors, jitter, holdSamples: holds.length,
    holdSdDeg: holds.length >= 2 ? Math.sqrt(holds.reduce((s, x) => s + (x - center) ** 2, 0) / (holds.length - 1)) : null,
    peaks, crossings };
}

const combine = dicts => {
  const out = {};
  for (const dict of dicts) for (const [key, value] of Object.entries(dict)) out[key] = (out[key] ?? 0) + value;
  return out;
};

export function summarizeTrials(trials) {
  const errors = trials.flatMap(t => t.errors), jitter = trials.flatMap(t => t.jitter);
  const coverage = combine(trials.map(t => t.coverage));
  const sds = trials.map(t => t.holdSdDeg).filter(Number.isFinite);
  const peakErrors = trials.flatMap(t => t.peaks.errorsDeg);
  const delays = trials.flatMap(t => t.crossings.delaysMs);
  const absolute = delays.map(Math.abs).sort((a, b) => a - b);
  const peakCounts = combine(trials.map(t => ({ attempted: t.peaks.attempted, eligible: t.peaks.eligible })));
  const crossingCounts = combine(trials.map(t => ({ attempted: t.crossings.attempted, eligible: t.crossings.eligible })));
  return {
    trials: trials.length,
    coverage: { ...coverage, allValid: coverage.observableValid + coverage.falseValid,
      observableFraction: ratio(coverage.observableValid, coverage.observable),
      allFraction: ratio(coverage.observableValid + coverage.falseValid, coverage.scheduled) },
    unsupportedReasons: combine(trials.map(t => t.unsupportedReasons)),
    rejections: combine(trials.map(t => t.rejections)), resets: trials.reduce((s, t) => s + t.resets, 0),
    error: { n: errors.length, biasDeg: mean(errors), maeDeg: mean(errors.map(Math.abs)), rmseDeg: rms(errors) },
    stationary: { samples: trials.reduce((s, t) => s + t.holdSamples, 0), pairs: jitter.length,
      rmsJitterDeg: rms(jitter), maxTrialSdDeg: sds.length ? Math.max(...sds) : null },
    peaks: { ...peakCounts, matched: peakErrors.length, maeDeg: mean(peakErrors) },
    crossings: { ...crossingCounts, matched: delays.length, medianSignedMs: median(delays),
      medianAbsoluteMs: median(absolute), p95AbsoluteMs: absolute[Math.ceil(absolute.length * 0.95) - 1] ?? null },
  };
}

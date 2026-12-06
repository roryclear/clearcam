/** PT 17 causal 2D comparison. The legacy accuracy-bench.mjs stays unchanged. */
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { angleAt } from '../src/biomechanics/angle-calculations.mjs';
import { JOINTS } from '../src/biomechanics/landmark-indices.mjs';
import { PoseFilter, SMOOTHING_PRESETS } from '../src/filters/pose-filter.mjs';
import { OneEuroPoint2D } from '../src/filters/one-euro-filter.mjs';
import { createMeasurementFilterExperiment } from '../src/filters/measurement-filter-experiment.mjs';
import { ExtensionManager, FEATURE_FLAGS } from '../src/integrations/extension-contracts.mjs';
import { imageLandmarkIssue, MeasurementGate } from '../src/tracking/measurement-gate.mjs';
import { FILTER_CONDITIONS, FILTER_SPLITS, makeFilterTrace } from './filter-fixtures.mjs';
import { median, scoreFilterTrial, summarizeTrials } from './filter-metrics.mjs';

export { scoreFilterTrial } from './filter-metrics.mjs';
const RIGHT_KNEE = [JOINTS.rightHip, JOINTS.rightKnee, JOINTS.rightAnkle];
const THRESHOLD = 0.55;
const GRID = {
  kalman: [2, 6, 12].flatMap(accelerationSd => [0.002, 0.004].map(measurementSd => ({ accelerationSd, measurementSd }))),
  adaptive: [80, 160, 240].flatMap(restMs => [12, 24].map(motionMs => ({ restMs, motionMs }))),
};

/** Precompute the actual app's confidence, jump and temporal admission once per trace. */
export function prepareObservations(trace) {
  const admission = new PoseFilter({ preset: 'off', minVisibility: THRESHOLD });
  const gate = new MeasurementGate();
  return trace.frames.map((frame, i) => {
    const context = { timeMs: frame.timeMs, frameId: i + 1, streamEpoch: 1, width: trace.width, height: trace.height };
    let raw = null;
    if (frame.points) {
      raw = Array(33).fill(null);
      RIGHT_KNEE.forEach((index, j) => { raw[index] = frame.points[j]; });
    }
    const usable = raw?.map(point => imageLandmarkIssue(point, THRESHOLD) ? null : point);
    const filtered = admission.filter(gate.timingIssue(context) ? null : usable, context.timeMs);
    const { reason } = gate.update({ context, observedLandmarks: raw, landmarks: filtered,
      quality: raw ? 'good' : 'lost', mode: '2d', threshold: THRESHOLD }).joints.rightKnee;
    // An accepted observation can initialize a smoother before the gate has recovered.
    // Never pass held outlier coordinates to any experimental or control filter.
    return { reason, points: !reason || reason === 'recovering' ? frame.points : null };
  });
}

export function replayFilter(trace, observations, algorithm, options) {
  if (trace.frames.length !== observations.length) throw new Error('Expected one observation slot per frame');
  const flags = new ExtensionManager();
  flags.setFeatureEnabled(FEATURE_FLAGS.PT_FILTER_EXPERIMENT, true); // not the app's manager or a setting
  const create = () => algorithm === 'oneEuro' ? new OneEuroPoint2D(SMOOTHING_PRESETS.medium)
    : createMeasurementFilterExperiment(flags, algorithm, options);
  let filters = null;
  return observations.map(({ points, reason }, i) => {
    if (!points) {
      const reset = filters !== null;
      filters = null;
      return { value: null, reason, reset };
    }
    if (algorithm !== 'raw') filters ??= RIGHT_KNEE.map(create);
    const current = filters ? points.map((p, j) => filters[j].filter(p.x, p.y, trace.frames[i].timeMs)) : points;
    if (reason) return { value: null, reason };
    const value = angleAt(...current, trace.width, trace.height, THRESHOLD);
    return { value, reason: value === null ? 'geometry' : null };
  });
}

const digest = data => createHash('sha256').update(data).digest('hex');
const hashJson = value => digest(JSON.stringify(value));
function recipeSha256() {
  // Bind the freeze record to the declared protocol and code that selects/scores.
  const paths = ['./filter-bench.mjs', './filter-fixtures.mjs', './filter-metrics.mjs',
    './synthetic-pose.mjs', '../src/filters/measurement-filter-experiment.mjs',
    '../src/filters/one-euro-filter.mjs', '../src/filters/pose-filter.mjs', '../src/filters/outlier-filter.mjs',
    '../src/tracking/measurement-gate.mjs', '../src/integrations/extension-contracts.mjs',
    '../src/biomechanics/angle-calculations.mjs', '../src/biomechanics/frame-angles.mjs',
    '../src/biomechanics/landmark-indices.mjs', '../src/biomechanics/view-orientation.mjs',
    '../src/biomechanics/angle-reliability.mjs', '../docs/clearcam-upgrade/evidence/pt17/PROTOCOL.md'];
  // Normalize Git's platform newline conversion, not content.
  return hashJson(paths.map(p => [p, digest(readFileSync(new URL(p, import.meta.url), 'utf8').replaceAll('\r\n', '\n'))]));
}

const byCondition = fn => Object.fromEntries(FILTER_CONDITIONS.map(condition => [condition, fn(condition)]));
const atMost = (a, max) => Number.isFinite(a) && a <= max;
const atLeast = (a, min) => Number.isFinite(a) && a >= min;
const noIncrease = (a, control, delta) => Number.isFinite(control) && atMost(a, control + delta);

function screen(candidate, control, arms, baseline) {
  const ratios = arms.still.map((trial, i) => {
    const measured = summarizeTrials([trial]).stationary.rmsJitterDeg;
    const reference = summarizeTrials([baseline.still[i]]).stationary.rmsJitterDeg;
    return Number.isFinite(measured) && reference > 0 ? measured / reference : null;
  });
  const jitterRatio = ratios.every(Number.isFinite) ? median(ratios) : null;
  const conditions = byCondition(condition => {
    const a = candidate[condition], b = control[condition];
    const { coverage: c, stationary: s, error: e, peaks: p, crossings: t } = a;
    const checks = {
      jitter: atMost(s.rmsJitterDeg, 2) && atMost(s.maxTrialSdDeg, 3),
      coverage: atLeast(c.observableFraction, 0.9) && Number.isFinite(b.coverage.observableFraction) &&
        atLeast(c.observableFraction, b.coverage.observableFraction - 0.02),
      suppression: c.falseValid === 0,
    };
    if (condition !== 'still') Object.assign(checks, {
      frameError: atMost(e.maeDeg, 7) && atMost(e.rmseDeg, 10) && noIncrease(e.maeDeg, b.error.maeDeg, 1),
      peakCoverage: p.eligible > 0 && p.matched / p.eligible >= 0.9,
      peakError: atMost(p.maeDeg, 8) && noIncrease(p.maeDeg, b.peaks.maeDeg, 1),
      crossingCoverage: t.eligible > 0 && t.matched / t.eligible >= 0.9,
      lag: atMost(t.medianAbsoluteMs, 150) && noIncrease(t.medianAbsoluteMs, b.crossings.medianAbsoluteMs, 20),
    });
    return checks;
  });
  const primary = atMost(jitterRatio, 0.9);
  const failures = Object.entries(conditions).flatMap(([condition, checks]) => Object.keys(checks)
    .filter(key => !checks[key]).map(key => `${condition}:${key}`));
  if (!primary) failures.unshift('still:pairedJitterGain');
  return { pass: failures.length === 0, jitterRatio, primary, failures, conditions };
}

function evaluate(split, freeze = null) {
  const recipe = recipeSha256();
  if (split === 'held-out') {
    if (freeze?.schema !== 1 || freeze.recipeSha256 !== recipe || freeze.sourceSplit !== 'development') {
      throw new Error('Held-out run requires the development freeze record for this exact recipe');
    }
    for (const [algorithm, choices] of Object.entries(GRID)) {
      if (!choices.some(options => hashJson(options) === hashJson(freeze.selected?.[algorithm]))) {
        throw new Error(`Frozen ${algorithm} configuration is not in the declared grid`);
      }
    }
  }
  const traces = byCondition(condition => FILTER_SPLITS[split].map(seed => makeFilterTrace(split, condition, seed)));
  const inputSha256 = byCondition(condition => hashJson(traces[condition]));
  const observations = byCondition(condition => traces[condition].map(prepareObservations));
  const run = (name, options) => byCondition(condition => traces[condition].map((trace, i) => {
    const estimates = replayFilter(trace, observations[condition][i], name, options);
    return scoreFilterTrial(trace, estimates);
  }));
  const cells = trials => byCondition(condition => summarizeTrials(trials[condition]));
  const result = (trials, options, gates) => ({ options, gates, conditions: cells(trials),
    perSeed: byCondition(condition => trials[condition].map(t => ({ seed: t.seed, ...summarizeTrials([t]) }))) });
  const baseline = run('oneEuro');
  const control = cells(baseline);
  const arms = { raw: result(run('raw'), null, null), oneEuro: result(baseline, SMOOTHING_PRESETS.medium, null) };
  const grid = {}, selected = {};
  for (const [name, optionsGrid] of Object.entries(GRID)) {
    const configs = split === 'development' ? optionsGrid : [freeze.selected[name]];
    const candidates = configs.map(options => {
      const trials = run(name, options);
      const conditions = cells(trials);
      const gates = screen(conditions, control, trials, baseline);
      return { options, trials, conditions, gates };
    });
    const chosen = candidates.toSorted((a, b) => a.gates.failures.length - b.gates.failures.length ||
      (a.gates.jitterRatio ?? Infinity) - (b.gates.jitterRatio ?? Infinity))[0];
    if (split === 'development') grid[name] = candidates.map(({ options, conditions, gates }) => ({ options, conditions, gates }));
    selected[name] = chosen.options;
    arms[name] = result(chosen.trials, chosen.options, chosen.gates);
  }
  return { schema: 1, split, recipeSha256: recipe, seeds: FILTER_SPLITS[split], inputSha256, selected,
    ...(split === 'development' ? { grid } : { configSha256: hashJson(freeze) }), arms };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { values } = parseArgs({ options: { split: { type: 'string' }, freeze: { type: 'string' }, config: { type: 'string' } } });
  const { split, freeze, config } = values;
  if (!((split === 'development' && !config) || (split === 'held-out' && config && !freeze))) {
    throw new Error('Usage: filter-bench.mjs --split development [--freeze NEW.json] | --split held-out --config FROZEN.json');
  }
  const result = evaluate(split, config ? JSON.parse(readFileSync(config, 'utf8')) : null);
  if (freeze) {
    const record = { schema: 1, sourceSplit: split, recipeSha256: result.recipeSha256,
      inputSha256: result.inputSha256, selected: result.selected };
    writeFileSync(freeze, `${JSON.stringify(record, null, 2)}\n`, { flag: 'wx' });
  }
  console.log(JSON.stringify(result));
}

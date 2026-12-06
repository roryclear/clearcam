// Reproduce PT 18's synthetic checks with the unchanged, frozen inputs.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { SquatExercise } from '../../../../src/exercises/squat-exercise.mjs';

const [directory] = process.argv.slice(2);
assert.ok(directory, 'Usage: node accuracy.mjs OUTPUT_DIR');
const out = resolve(directory);
mkdirSync(out);
const app = resolve(import.meta.dirname, '../../../..');
const evidence = resolve(import.meta.dirname, '..');
const commands = [];
const save = (value) => writeFileSync(join(out, 'checks.json'), JSON.stringify({ commands, ...value }, null, 2) + '\n');
const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');
function execute(label, argv, failure = null) {
  const expected = failure ? 1 : 0;
  const result = spawnSync(process.execPath, argv, { maxBuffer: 8 * 1024 ** 2 });
  const stdout = result.stdout ?? Buffer.alloc(0);
  const stderr = result.stderr ?? Buffer.alloc(0);
  if (stdout.length || !expected) writeFileSync(join(out, `${label}.json`), stdout);
  if (stderr.length || expected) writeFileSync(join(out, `${label}.log`), stderr);
  commands.push({ label, argv, exit: result.status, expected, sha256: hash(stdout) });
  save();
  assert.equal(result.status, expected, result.error?.message ?? stderr.toString());
  if (!expected) return stdout;
  assert.match(stderr.toString(), failure);
}

const parse = (bytes) => JSON.parse(bytes);
const legacy = execute('legacy', [join(app, 'bench/accuracy-bench.mjs'), '--json']);
assert.deepEqual(parse(legacy), parse(readFileSync(join(evidence, 'pt17/legacy-accuracy-bench.json'))));
const original = (name) => parse(readFileSync(join(evidence, 'pt17', `${name}.json`)));
const filter = join(app, 'bench/filter-bench.mjs');
const heldArgs = [filter, '--split', 'held-out', '--config'];
const oldFreeze = original('frozen-config');
execute('old-freeze-rejected', [...heldArgs, join(evidence, 'pt17/frozen-config.json')], /development freeze record for this exact recipe/u);
// PT 26's MeasurementGate output metadata changes the recipe digest. Rebind
// exclusively on the original development split; abort before holdout if any
// dev data, scores, or selected option differs. Do not edit the frozen record.
const reboundPath = join(out, 'rebound-config.json');
const development = parse(execute('development', [filter, '--split', 'development', '--freeze', reboundPath]));
const rebound = parse(readFileSync(reboundPath));
assert.notEqual(rebound.recipeSha256, oldFreeze.recipeSha256);
assert.deepEqual({ ...rebound, recipeSha256: oldFreeze.recipeSha256 }, oldFreeze);
assert.deepEqual({ ...development, recipeSha256: oldFreeze.recipeSha256 }, original('development'));
const held = parse(execute('held-out', [...heldArgs, reboundPath]));
const oldHeld = original('held-out');
assert.equal(held.recipeSha256, rebound.recipeSha256);
assert.equal(held.configSha256, hash(JSON.stringify(rebound)));
assert.deepEqual({ ...held, recipeSha256: oldHeld.recipeSha256, configSha256: oldHeld.configSha256 }, oldHeld);
const stops = join(evidence, 'pt18/projected-stops.mjs');
execute('wrong-aspect', [stops, '--wrong-aspect-control'], /absolute error/u);
const ideal = parse(execute('projected-stops', [stops]));
assert.deepEqual([ideal.finite, ideal.invalid, ideal.wrongSide], [336, 192, 0]);
assert.ok(ideal.maxAbsDeg <= 0.02);

// Exact runnable control from the validation plan, §6. No external reference input.
const exercise = new SquatExercise();
let state = exercise.createState();
const frames = [];
const reference = ['synthetic', 'inDegrees=yes', 'endheader', 'time\tknee_angle_r'];
for (let i = 0; i <= 350; i++) {
  const timeMs = i * 40;
  const step = i - 25;
  const cycle = Math.floor(step / 100);
  const phase = step % 100;
  const flex = cycle >= 0 && cycle < 3 ? [75, 85, 95][cycle] * Math.min(phase, 100 - phase) / 50 : 0;
  const knee = Number((177 - flex).toFixed(2));
  const angles = { rightKnee: knee };
  state = exercise.update(state, { angles, landmarks: null, timestampMs: timeMs, trackingQuality: 'good' });
  frames.push({ timeMs, angles, status: state.status, reps: state.reps });
  reference.push(`${((timeMs - 300) / 1000).toFixed(3)}\t${flex.toFixed(2)}`);
}
const session = join(out, 'synthetic-session.json');
const mot = join(out, 'synthetic-reference.mot');
writeFileSync(session, JSON.stringify({ exerciseId: 'squat', frames }) + '\n');
writeFileSync(mot, reference.join('\n') + '\n');
const comparison = execute('synthetic-comparison', [join(app, 'bench/validate.mjs'), '--session', session, '--ref', mot,
  '--joint', 'knee_angle_r:rightKnee:flexion', '--exercise', 'squat', '--source', 'live', '--lag-ms', '300']);
const { trials: [trial] } = parse(comparison);
assert.deepEqual([trial.alignment, trial.lagMs, trial.frameLevel.n, trial.frameLevel.bias, trial.frameLevel.mae, trial.frameLevel.rmse,
  trial.repLevel.reps.length, trial.repLevel.excluded], ['fixed', 300, 1401, -3, 3, 3, 3, 0]);
save({ verification: 'passed', legacyDeepEqual: true, heldOutEqualExceptDigests: true,
  originalRecipe: oldFreeze.recipeSha256, candidateRecipe: rebound.recipeSha256, ideal });
console.log(`PT 18 synthetic checks reproduced: ${join(out, 'checks.json')}`);

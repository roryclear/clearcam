import { JOINTS, LANDMARKS } from '../src/biomechanics/landmark-indices.mjs';
import { SitToStandExercise } from '../src/exercises/sit-to-stand-exercise.mjs';
import { chairPath, chairTraces } from './sit-to-stand-traces.mjs';

const exercise = new SitToStandExercise({ observationSide: 'left' });
const $ = id => document.getElementById(`chair-${id}`);
const selector = $('example'), slider = $('frame');
const chain = [JOINTS.nose, JOINTS.leftShoulder, JOINTS.leftHip, JOINTS.leftKnee, JOINTS.leftAnkle,
  LANDMARKS.LEFT_HEEL, LANDMARKS.LEFT_FOOT_INDEX];
const issues = {
  landmarks: 'A required near-side landmark is obscured.', crop: 'A required landmark is clipped.',
  'wrong-view': 'This frame is not from the supported side view.',
  'side-conflict': 'The view cue conflicts with the selected near side.', roll: 'The camera view is not level.',
  'frame-gap': 'A gap in source frames interrupted observation.', 'invalid-time': 'The source timestamp is not increasing.',
  partial: 'Partial rise: no held upright posture.', 'return-reversed': 'The return reversed before a seated hold.',
  'unresolved-return': 'No lowering frame was observed.', reset: 'Reset: counter and timing cleared.',
};
const statuses = {
  'sit-to-begin': 'Waiting for a held seated start.', 'seated-ready': 'Seated start confirmed.',
  rising: 'Rising; upright hold not yet confirmed.', 'standing-hold': 'Upright hold confirmed; return still needed.',
  lowering: 'Lowering; seated return not yet confirmed.', completed: 'Complete cycle counted.',
};

$('outline').setAttribute('d', chairPath);
for (const { id, label } of chairTraces) selector.add(new Option(label, id));

function svg(tag, attributes) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
}

function draw(frame) {
  // The front-view example injects conflicting view evidence into a lateral fixture.
  // Do not draw it as though its geometry were an actual front-view image.
  const points = chain.map(i => frame.issue === 'front' ? null : frame.landmarks[i])
    .map(p => p && p.x < 0.97 ? { x: p.x * frame.width, y: p.y * frame.height } : null);
  const marks = [];
  for (const [i, p] of points.entries()) {
    if (!p) continue;
    const prev = points[i - 1];
    if (prev) marks.push(svg('line', { x1: prev.x, y1: prev.y, x2: p.x, y2: p.y, stroke: '#93f1d1', 'stroke-width': 6 }));
    marks.push(svg('circle', { cx: p.x, cy: p.y, r: 7, fill: '#edf1fa' }));
  }
  $('pose').replaceChildren(...marks);
}

function render() {
  const { frames } = chairTraces.find(trace => trace.id === selector.value);
  const index = Number(slider.value);
  let state = exercise.createState(), discarded = null;
  for (const frame of frames.slice(0, index + 1)) {
    if (frame.reset) {
      discarded = state.attempt ? { reason: 'reset', timeMs: frame.timestampMs } : null;
      state = exercise.reset(state);
    }
    const prev = state;
    state = exercise.update(state, frame);
    if (state.interruption && state.interruption !== prev.interruption) {
      discarded = { reason: state.interruption.reason, timeMs: frame.timestampMs };
    }
  }

  const frame = frames[index];
  const label = `Frame ${index + 1} of ${frames.length} · source time ${frame.timestampMs} ms`;
  $('frame-label').textContent = label;
  slider.setAttribute('aria-valuetext', label);
  draw(frame);
  $('count').textContent = state.reps;
  $('status').textContent = frame.reset ? issues.reset
    : index === frames.length - 1 && state.attempt ? 'Trace ended with seated return not confirmed. No count or timing for this attempt.'
      : state.observationIssue ? issues[state.observationIssue] ?? 'This observation is unavailable.'
        : statuses[state.status] ?? 'Waiting for a visible seated start.';
  $('censor').textContent = discarded
    ? `Attempt discarded at source time ${discarded.timeMs} ms. ${issues[discarded.reason] ?? 'Observation was interrupted.'}` : '';
  const timing = $('timing');
  timing.textContent = 'No completed cycle to time.';
  if (state.lastCycle) {
    const { riseStartMs, uprightMs, loweringMs, seatedMs, confirmedMs } = state.lastCycle;
    const list = document.createElement('dl');
    for (const [name, from, to] of [['Rise', riseStartMs, uprightMs], ['Upright to lowering', uprightMs, loweringMs],
      ['Return', loweringMs, seatedMs]]) {
      const term = document.createElement('dt'), value = document.createElement('dd');
      term.textContent = name;
      value.textContent = `${to - from} ms`;
      list.append(term, value);
    }
    const confirmation = document.createElement('p');
    confirmation.className = 'note';
    confirmation.textContent = `Seated return first visible at ${seatedMs} ms; cycle confirmed at ${confirmedMs} ms.`;
    timing.replaceChildren(list, confirmation);
  }
}

function selectTrace() {
  const { frames } = chairTraces.find(trace => trace.id === selector.value);
  slider.max = frames.length - 1;
  slider.value = slider.max;
  render();
}

selector.addEventListener('change', selectTrace);
slider.addEventListener('input', render);
selectTrace();

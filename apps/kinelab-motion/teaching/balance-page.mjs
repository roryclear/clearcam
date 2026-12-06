import { SKELETON_CONNECTIONS } from '../src/biomechanics/landmark-indices.mjs';
import { SingleLegBalanceExercise } from '../src/exercises/balance-exercise.mjs';
import { balanceTraces } from './balance-traces.mjs';

const $ = id => document.getElementById(`balance-${id}`);
const select = $('example');
const scrub = $('frame');
const exercise = new SingleLegBalanceExercise();
const frames = Object.fromEntries(Object.entries(balanceTraces).map(([id, trace]) => {
  select.add(new Option(trace.label, id));
  let state = exercise.createState();
  return [id, trace.frames.map(frame => {
    state = frame.reset ? exercise.reset(state) : exercise.update(state, frame);
    return { frame, state };
  })];
}));
const messages = {
  waiting: 'Trace reset. The previous attempt was cleared.',
  'ready-to-lift': 'Both feet are visible at the start.',
  'awaiting-start': 'A new two-foot start must be visible before a lift can count.',
  'foot-return': 'Visible foot return ends the interval.',
  'landmarks-unusable': 'A required landmark is obscured or outside the frame.',
  'support-unobserved': 'Possible support cannot be seen.',
  'support-touch': 'Hand touches the support in this example.',
  'camera-tilt': 'Camera tilt makes the view unusable.',
  'camera-view': 'A fixed front view is required; the annotation marks this view as oblique.',
};

function svg(tag, attrs) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  $('pose').append(node);
}
function draw(frame) {
  const group = $('pose');
  group.replaceChildren();
  group.setAttribute('transform', `rotate(${frame.annotation?.tilt?.rollDeg ?? 0} 320 240)`);
  if (!frame.landmarks) return;
  svg('path', { d: 'M 130 428 H 515', stroke: '#8096ae', 'stroke-width': 4 });
  if (frame.annotation.support !== 'clear') {
    svg('path', { d: 'M 486 428 V 245 H 548', fill: 'none', stroke: '#eccf9c', 'stroke-width': 5,
      'stroke-dasharray': frame.annotation.support === 'unknown' ? '8 8' : 'none' });
  }
  for (const [a, b] of SKELETON_CONNECTIONS) {
    const p = frame.landmarks[a], q = frame.landmarks[b];
    if (p && q) svg('line', { x1: p.x * 640, y1: p.y * 480, x2: q.x * 640, y2: q.y * 480,
      stroke: '#8096ae', 'stroke-width': 5, 'stroke-linecap': 'round' });
  }
  for (const p of frame.landmarks.filter(Boolean)) {
    svg('circle', { cx: p.x * 640, cy: p.y * 480, r: 6, fill: '#adbed0' });
  }
}
function render() {
  const trace = frames[select.value];
  const index = Number(scrub.value);
  const { frame, state } = trace[index];
  draw(frame);
  $('frame-label').textContent = `Frame ${index + 1} of ${trace.length} · ${balanceTraces[select.value].label}`;
  scrub.setAttribute('aria-valuetext', $('frame-label').textContent);
  $('status').textContent = state.status === 'holding'
    ? `Visible lift, anatomical ${state.stanceLeg} side down.`
    : messages[state.status] ?? 'The evidence at this frame is unusable.';
  $('interval').textContent = state.currentHoldSec > 0 ? 'This sample extends the observable interval.'
    : state.currentHoldSec === 0 ? 'The first raised-foot sample starts the interval but adds no time.'
      : state.status === 'foot-return' && state.lastHoldSec > 0 ? 'Only the preceding raised-foot span counts.'
        : 'No observable stance interval is shown at this frame.';
}
function openTrace() {
  scrub.max = frames[select.value].length - 1;
  scrub.value = 0;
  render();
}
select.addEventListener('change', openTrace);
scrub.addEventListener('input', render);
openTrace();

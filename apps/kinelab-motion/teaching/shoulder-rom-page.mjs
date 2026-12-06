import { ShoulderAbductionExercise } from '../src/exercises/shoulder-abduction-exercise.mjs';
import { shoulderTriplet } from '../src/exercises/shoulder-rom.mjs';

const exercise = new ShoulderAbductionExercise();
const WIDTH = 640, HEIGHT = 480;
const SIDES = ['left', 'right'];
const PHASES = ['Rest', 'Rest', 'Rest', 'Raising', 'Peak', 'Peak', 'Lowering', 'Return', 'Return', 'Return'];
const sideLabel = side => side === 'left' ? 'Left' : 'Right';
const byId = id => document.getElementById(id);
const example = byId('rom-example'), scrubber = byId('rom-frame'), mirror = byId('rom-mirror');
const pose = byId('rom-pose'), rays = byId('rom-rays'), caption = byId('rom-frame-label');
const result = byId('rom-result'), trunk = byId('rom-trunk'), comparison = byId('rom-comparison');

// Original, idealized image/world rays; no SDK, camera or saved session inputs.
function makeTrial(side, peak, variant = '') {
  const posture = ['seated', 'supine'].includes(variant) ? variant : 'standing';
  const view = variant === 'side' ? 'side' : 'front';
  const frames = posture !== 'standing' || view !== 'front' ? [] :
    [10, 10, 10, 45, peak, peak, 55, 10, 10, 10].map((angle, i) => {
      const landmarks = Array(33).fill(null), worldLandmarks = Array(33).fill(null);
      const put = (id, x, y, z = 0) => {
        landmarks[id] = { x: x / WIDTH, y: y / HEIGHT, visibility: 1 };
        worldLandmarks[id] = { x: x / 300, y: y / 300, z, visibility: 1 };
      };
      for (const arm of SIDES) {
        const direction = arm === 'left' ? 1 : -1;
        const x = 320 + direction * 60;
        const active = arm === side;
        const rad = (active ? angle : 5) * Math.PI / 180;
        const [elbow, shoulder, hip] = shoulderTriplet(arm);
        const atPeak = i === 4 || i === 5;
        const depth = active && atPeak && variant === 'plane' ? 0.25 : 0;
        const projectedLength = Math.sqrt(105 ** 2 - (depth * 300) ** 2);
        const shiftedHip = x + (atPeak && variant === 'trunk' ? 32 : 0);
        put(shoulder, x, 190);
        put(hip, shiftedHip, 350);
        const elbowX = active && i === 4 && variant === 'crop' ? WIDTH + 4
          : x + direction * projectedLength * Math.sin(rad);
        put(elbow, elbowX, 190 + projectedLength * Math.cos(rad), depth);
      }
      return { landmarks, worldLandmarks, timeMs: i * 100 };
    });
  if (variant === 'truncated') frames.length = 8;
  return { side, posture, view, width: WIDTH, height: HEIGHT, setupId: 'teaching-front-1', frames };
}

const reference = { left: makeTrial('left', 105), right: makeTrial('right', 80) };
const referenceResults = Object.fromEntries(SIDES.map(side => [side, exercise.observeTeachingTrial(reference[side])]));
let trial, observation;

const notes = {
  clipped: 'An elbow went out of frame. The missing observation breaks the trial.',
  'return-unobserved': 'The return to rest was not observed long enough before the trace ended.',
  'out-of-plane': 'The arm moved out of the frontal plane in the synthetic depth trace. The front projection alone cannot show this.',
  'view-unverified': 'A frontal view was not verified. The side view does not qualify for this lesson.',
};

function renderReadout() {
  const { side, summary, reason } = observation;
  const sideName = `Anatomical ${side}`;
  if (summary) {
    const values = [['Rest elevation', summary.restDeg], ['Peak elevation', summary.peakDeg], ['Rest-to-peak excursion', summary.excursionDeg]];
    const list = document.createElement('dl');
    for (const [label, value] of values) {
      const term = document.createElement('dt'), definition = document.createElement('dd');
      term.textContent = label;
      definition.textContent = `${value}°`;
      list.append(term, definition);
    }
    const selected = document.createElement('p');
    selected.textContent = `${sideName} · Projected front view. Rest, peak and return were observed.`;
    result.replaceChildren(selected, list);
  } else {
    const note = reason === 'posture-unverified'
      ? (trial.posture === 'seated' ? 'Seated is unverified.' : 'Supine is deferred.')
      : notes[reason] ?? 'The required landmarks or phases were not observed.';
    result.textContent = `${sideName} · ROM withheld. ${note}`;
  }
  trunk.textContent = summary ? observation.trunkMotionObserved
    ? 'Separate observation: Projected trunk tilt changed. This does not show why it changed.'
    : 'Separate observation: No clear change in projected trunk tilt in this trace.' : '';

  const pair = exercise.compareTeachingTrials(observation, referenceResults[side === 'left' ? 'right' : 'left']);
  comparison.replaceChildren();
  if (!pair) {
    comparison.textContent = 'Comparison withheld. Both sides need complete observations in the same setup without a clear trunk tilt change.';
    return;
  }
  const table = document.createElement('table');
  const header = table.createTHead().insertRow();
  for (const title of ['Anatomical side', 'Rest', 'Peak', 'Excursion']) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = title;
    header.append(th);
  }
  const rows = table.createTBody();
  for (const arm of SIDES) {
    const row = rows.insertRow();
    const sideHeading = document.createElement('th');
    sideHeading.scope = 'row';
    sideHeading.textContent = sideLabel(arm);
    row.append(sideHeading);
    for (const metric of ['restDeg', 'peakDeg', 'excursionDeg']) row.insertCell().textContent = `${pair[arm][metric]}°`;
  }
  comparison.append(table);
}

function draw(tag, node, attrs, text = '') {
  const shape = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) shape.setAttribute(key, value);
  shape.textContent = text;
  node.append(shape);
}

function renderFrame() {
  pose.replaceChildren();
  rays.replaceChildren();
  const index = Number(scrubber.value);
  const frame = trial.frames[index];
  if (!frame) {
    caption.textContent = 'No qualifying trace for this setup.';
    scrubber.setAttribute('aria-valuetext', caption.textContent);
    return;
  }
  let phase = PHASES[index];
  if (index === observation.frameIndex) {
    phase = { clipped: 'Gap: elbow out of frame', 'return-unobserved': 'Trace ends: return not confirmed',
      'out-of-plane': 'Peak withheld: arm out of plane' }[observation.reason] ?? 'Frame withheld';
  }
  caption.textContent = `${phase} · frame ${index + 1} of ${trial.frames.length}`;
  scrubber.setAttribute('aria-valuetext', caption.textContent);
  const at = id => {
    const p = frame.landmarks[id];
    return p && p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1
      ? { x: (mirror.checked ? 1 - p.x : p.x) * WIDTH, y: p.y * HEIGHT } : null;
  };
  const line = (group, a, b) => {
    if (a && b) draw('line', group, { x1: a.x, y1: a.y, x2: b.x, y2: b.y });
  };
  const dot = (group, p) => {
    if (p) draw('circle', group, { cx: p.x, cy: p.y, r: 7 });
  };
  const triplets = SIDES.map(side => shoulderTriplet(side).map(at));
  line(pose, triplets[0][1], triplets[1][1]);
  line(pose, triplets[0][2], triplets[1][2]);
  for (const [i, [elbow, shoulder, hip]] of triplets.entries()) {
    line(pose, shoulder, elbow);
    line(pose, shoulder, hip);
    for (const pt of triplets[i]) dot(pose, pt);
    draw('text', pose, { x: shoulder.x, y: shoulder.y - 18 }, sideLabel(SIDES[i])[0]);
    if (observation.summary && trial.side === SIDES[i]) {
      line(rays, shoulder, elbow);
      line(rays, shoulder, hip);
      dot(rays, shoulder);
    }
  }
}

function selectExample() {
  const key = example.value;
  trial = reference[key] ?? makeTrial('left', 105, key);
  observation = referenceResults[key] ?? exercise.observeTeachingTrial(trial);
  scrubber.disabled = mirror.disabled = trial.frames.length === 0;
  scrubber.max = String(Math.max(0, trial.frames.length - 1));
  scrubber.value = String(observation.summary?.peakIndex ?? observation.frameIndex ?? 0);
  renderReadout();
  renderFrame();
}

example.addEventListener('change', selectExample);
scrubber.addEventListener('input', renderFrame);
mirror.addEventListener('change', renderFrame);
selectExample();

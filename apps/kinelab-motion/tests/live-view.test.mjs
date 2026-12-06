import assert from 'node:assert/strict';
import test from 'node:test';
import * as charts from '../src/sessions/chart-renderer.mjs';
import { OverlayRenderer } from '../src/overlays/overlay-renderer.mjs';

// Canvas is browser IO; observe the drawing commands of the real renderers.
function drawingSurface(width = 600, height = 160) {
  const paths = [], labels = [], markers = [], boxes = [];
  let path;
  const ctx = {
    clearRect() {}, save() {}, restore() {}, fill() {}, closePath() {}, setLineDash() {},
    createLinearGradient: () => ({ addColorStop() {} }),
    measureText(text) { return { width: text.length * parseFloat(this.font.split(' ')[1]) * .6 }; },
    beginPath() { path = []; },
    moveTo(x, y) { path.push(['M', x, y]); },
    lineTo(x, y) { path.push(['L', x, y]); },
    stroke() { paths.push({ path, width: this.lineWidth, paint: this.strokeStyle }); },
    fillText(text, x, y) { labels.push({ text, x, y, font: this.font }); },
    arc(x, y, radius) { markers.push({ x, y, radius }); },
    roundRect(x, y, width, height) { boxes.push({ x, y, width, height }); },
  };
  return { canvas: { width, height, getContext: () => ctx }, paths, labels, markers, boxes };
}
const frame = (timeMs, value) => ({ timeMs, angles: { leftKnee: value } });
const trace = paths => paths.find(({ paint }) => paint === '#81fbe0')?.path ?? [];

test('replay breaks the trace at a withheld observation instead of connecting across it', () => {
  const { canvas, paths } = drawingSurface();
  new charts.ChartRenderer(canvas).render({ frames: [100, 82, null, 61, 20].map((value, i) => frame(i * 100, value)) });
  assert.deepEqual(trace(paths).map(([op]) => op), ['M', 'L', 'M', 'L']);
});

test('live chart keeps a fixed ten-second scale and breaks lines across quiet intervals', () => {
  const { canvas, paths, labels, markers } = drawingSurface();
  new charts.ChartRenderer(canvas).render({ windowEndMs: 10_000, angleConvention: 'clinical',
    frames: [frame(9080, 90), frame(9130, 100), frame(9850, 180), frame(9900, -1)] });
  const axis = labels.filter(({ text }) => text === '−10 s' || text === 'Now');
  assert.equal(axis.length, 2, 'Origins stay ten seconds apart for a short burst of samples');
  const [left, right] = axis.map(({ x }) => x);
  const midline = labels.find(({ text }) => text === '90°').y - 3;
  const baseline = labels.find(({ text }) => text === '0°').y - 3;
  const line = trace(paths);
  assert.deepEqual(line.map(([op]) => op), ['M', 'L']);
  assert.ok(line[0][1] > left + (right - left) * 0.9 && line[0][1] < right);
  assert.equal(line[0][2], midline);
  assert.ok(line[1][2] > midline, 'An increasing interior knee angle produces decreasing displayed flexion');
  assert.deepEqual(markers.map(({ y }) => y), [baseline], 'The isolated true 0° is shown; the out-of-range observation is not');
});

test('live history evicts old samples by time and count without keeping them after reset', () => {
  assert.equal(typeof charts.LiveAngleHistory, 'function', 'There is a bounded history distinct from recording');
  const history = new charts.LiveAngleHistory();
  const append = (timeMs, value, reason = null) => history.push({ context: { timeMs }, angles: frame(timeMs, value).angles, reason });
  append(0, 180);
  append(100, 90);
  append(10_001, 0);
  append(10_033, 120, 'stale-frame');
  const samples = history.recent(10_033);
  assert.deepEqual(samples.map(sample => sample.timeMs), [100, 10_001, 10_033]);
  assert.equal(samples[1].angles.leftKnee, 0);
  assert.equal(samples[2].angles, null, 'Global interruption wins over a finite reading');
  for (let i = 0; i < 900; i++) append(10_034 + i, 75);
  assert.equal(history.recent(10_933).length, 600);
  assert.deepEqual(history.recent(21_000), [], 'A stalled stream still ages out');
  append(21_033, 80);
  history.clear();
  assert.deepEqual(history.recent(21_033), []);
});

test('a mirrored degree label remains legible beside its joint on a narrow preview', () => {
  const { canvas, labels, boxes } = drawingSurface(1280, 720);
  const renderer = new OverlayRenderer(canvas);
  const elbow = { x: .25, y: .5, visibility: 1 };
  const landmarks = Object.assign(Array(33).fill(null), { 13: elbow });
  renderer.render({ landmarks, angles: { leftElbow: 105 } }, {
    mirrored: true, displayRatio: .25, showSkeleton: false, showJointMarkers: false, showAngleArcs: false,
  });
  assert.equal(labels[0].text, '75°');
  assert.ok(parseFloat(labels[0].font.split(' ')[1]) * .25 >= 12, 'Text is at least 12 CSS pixels at a quarter-size display');
  assert.ok(boxes[0].x > 960 && boxes[0].x + boxes[0].width <= 1280, 'Badge stays outside the joint after mirroring');
});

test('accepted skeleton connections use a dark outline beneath a solid line on mixed video', () => {
  const { canvas, paths } = drawingSurface();
  const landmarks = Object.assign(Array(33).fill(null), {
    11: { x: .25, y: .2, visibility: .6 }, 12: { x: .75, y: .2, visibility: .6 },
  });
  new OverlayRenderer(canvas).render({ landmarks }, { showJointMarkers: false });
  assert.deepEqual(paths.map(({ path }) => path), [[['M', 150, 32], ['L', 450, 32]], [['M', 150, 32], ['L', 450, 32]]]);
  assert.ok(paths[0].width > paths[1].width);
  assert.match(paths[0].paint, /^#[0-2][0-9a-f][0-2][0-9a-f][0-3][0-9a-f]$/i);
  assert.match(paths[1].paint, /^#[0-9a-f]{6}$/i);
});

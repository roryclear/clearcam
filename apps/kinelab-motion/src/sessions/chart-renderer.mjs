import { displayAngle } from '../biomechanics/angle-convention.mjs';
import { MAX_MEASUREMENT_GAP_MS } from '../tracking/measurement-gate.mjs';

const LIVE_WINDOW_MS = 10_000;
const LIVE_SAMPLE_LIMIT = 600;

/** Transient, unpredicted observations; this buffer is never part of a recording. */
export class LiveAngleHistory {
  #frames = [];

  push({ context: { timeMs }, angles, reason }) {
    const lastTime = this.#frames.at(-1)?.timeMs ?? -Infinity;
    if (!Number.isFinite(timeMs) || timeMs <= lastTime) return;
    this.#frames.push({ timeMs, angles: reason ? null : angles });
    this.recent(timeMs);
  }

  recent(now) {
    let discard = Math.max(0, this.#frames.length - LIVE_SAMPLE_LIMIT);
    while (this.#frames[discard]?.timeMs < now - LIVE_WINDOW_MS) discard++;
    if (discard) this.#frames.splice(0, discard);
    return this.#frames;
  }

  clear() { this.#frames.length = 0; }
}

/** Native Canvas joint-angle renderer. Replay keeps its original interior angles and scrubber. */
export class ChartRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
  }

  render({ frames = [], jointKey = 'leftKnee', currentFrameIdx = 0, windowEndMs, angleConvention = 'interior', pixelRatio = 1, alignedAxis } = {}) {
    const width = this.canvas.width / pixelRatio;
    const height = this.canvas.height / pixelRatio;
    const { ctx } = this;
    ctx.clearRect(0, 0, width, height);
    const live = Number.isFinite(windowEndMs);
    if (!live && (!Array.isArray(frames) || frames.length < 2)) {
      ctx.fillStyle = '#afbdd0';
      ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Record or load a session to view motion graph', width / 2, height / 2);
      return;
    }

    const left = 39, right = width - 28, top = 14, bottom = height - 23;
    const end = live ? windowEndMs : alignedAxis?.extent ?? Math.max(1, frames.at(-1).timeMs);
    const start = live ? end - LIVE_WINDOW_MS : 0;
    const x = time => left + (time - start) / (end - start) * (right - left);
    const y = angle => bottom - angle / 180 * (bottom - top);
    ctx.strokeStyle = '#3b4b61';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#b8c7da';
    ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'right';
    for (const deg of [0, 45, 90, 135, 180]) {
      ctx.beginPath();
      ctx.moveTo(left, y(deg));
      ctx.lineTo(right, y(deg));
      ctx.stroke();
      ctx.fillText(`${deg}°`, left - 6, y(deg) + 3);
    }

    ctx.textAlign = 'center';
    if (live) {
      ctx.fillText('−10 s', left, height - 5);
      ctx.fillText('−5 s', (left + right) / 2, height - 5);
      ctx.fillText('Now', right, height - 5);
    } else if (alignedAxis) {
      const labels = alignedAxis.mode === 'phase' ? ['Start · 0%', 'Turn · 50%', 'End · 100%']
        : [0, end / 2, end].map(t => `${+(t / 1000).toFixed(3)} s`);
      labels.forEach((label, i) => {
        ctx.textAlign = ['left', 'center', 'right'][i];
        ctx.fillText(label, [left - 10, x(end / 2), width - 6][i], height - 5);
      });
    } else {
      // Bound tick density on long recordings; all labels remain within the axis.
      const seconds = Math.floor(end / 1000);
      const step = Math.max(1, Math.ceil(seconds / Math.max(1, Math.floor((right - left) / 54))));
      for (let s = 0; s <= seconds; s += step) ctx.fillText(`${s}s`, x(s * 1000), height - 5);
    }

    // A missing value ends a run. An unobserved live interval also ends a run even
    // if no null sample was published between its edges. Draw singleton runs as dots.
    const isolated = [];
    let previous = null, runLength = 0, hasLine = false;
    const endRun = () => {
      if (runLength === 1) isolated.push(previous);
      previous = null;
      runLength = 0;
    };
    ctx.beginPath();
    for (const frame of frames) {
      const time = frame.timeMs;
      const angle = displayAngle(jointKey, frame.angles?.[jointKey], angleConvention);
      if (angle === null || angle < 0 || angle > 180 || !Number.isFinite(time) || time < start || time > end) {
        endRun();
        continue;
      }
      if (previous && (time <= previous.time || (live && time - previous.time > MAX_MEASUREMENT_GAP_MS))) endRun();
      if (runLength) {
        if (runLength === 1) ctx.moveTo(x(previous.time), y(previous.angle));
        ctx.lineTo(x(time), y(angle));
        hasLine = true;
      }
      previous = { time, angle };
      runLength++;
    }
    endRun();
    ctx.strokeStyle = '#81fbe0';
    ctx.fillStyle = '#81fbe0';
    ctx.lineWidth = 2;
    if (hasLine) ctx.stroke();
    for (const point of isolated) {
      ctx.beginPath();
      ctx.arc(x(point.time), y(point.angle), 2, 0, Math.PI * 2);
      ctx.fill();
    }

    if (!live) {
      const cursor = x(alignedAxis?.position ?? frames[currentFrameIdx]?.timeMs ?? 0);
      ctx.strokeStyle = '#f2bfd0';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cursor, top);
      ctx.lineTo(cursor, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
}

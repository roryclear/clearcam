import { compareSessions } from './session-compare.mjs';
import { TimelinePlayer } from './timeline-player.mjs';
import { ChartRenderer } from './chart-renderer.mjs';

const idle = 'Choose two saved sessions and a matching method. Older sessions can still be replayed individually.';
const percent = n => `${Math.floor((n + 1e-10) * 1000) / 10}%`;
const reasons = {
  'same-session': 'Choose two different sessions.',
  'incompatible-measurement': 'Missing or incompatible measurement provenance (movement, side, view, source, convention, settings or selected joint).',
  'invalid-timeline': 'Recorded timestamps are missing, duplicated or out of order.',
  'unverified-time': 'The sessions do not have consistent, independently checked anchors to the same clock.',
  'unverified-phase': 'Both sessions need matching, observed start, turn and end annotations for one complete cycle.',
  'unsupported-method': 'This matching method is unavailable.',
};

export class SessionComparisonView {
  constructor(root, { storage, videoStore, jointSelect }) {
    const find = id => root.querySelector(`#compare-${id}`);
    this.a = find('a');
    this.b = find('b');
    this.method = find('method');
    this.status = find('result');
    this.slider = find('position');
    this.views = find('views');
    this.videoStore = videoStore;
    this.current = null;
    this.panes = ['a', 'b'].map(side => ({ side, video: find(`video-${side}`), note: find(`media-${side}`),
      reading: find(`reading-${side}`), chart: new ChartRenderer(find(`chart-${side}`)), player: new TimelinePlayer() }));

    for (const control of [this.a, this.b, this.method, jointSelect]) {
      control.addEventListener('change', () => this.clear());
    }
    this.slider.addEventListener('input', () => this.render());
    find('btn').addEventListener('click', () => this.open(storage.getSession(this.a.value), storage.getSession(this.b.value), jointSelect.value));
    root.hidden = false;
  }

  clear() {
    this.current = null;
    this.views.hidden = true;
    this.status.textContent = idle;
    for (const { video, player } of this.panes) {
      player.detachVideoElement();
      player.loadSession(null);
      video.onloadedmetadata = video.onerror = null;
      const src = video.getAttribute('src');
      if (src) {
        video.removeAttribute('src');
        video.load();
        URL.revokeObjectURL(src);
      }
      video.hidden = true;
    }
  }

  open(a, b, joint) {
    this.clear();
    if (!a || !b) return;
    const r = compareSessions(a, b, joint, this.method.value);
    if (r.reason) {
      const reason = r.reason === 'low-overlap' ? `Common time window is too short (${percent(r.overlap)} overlap; need 90%).`
        : r.reason === 'low-coverage' ? `Paired coverage is too low (${percent(r.coverage)}; need 90%).` : reasons[r.reason];
      this.status.textContent = `No aligned match. ${reason} Use individual replay to inspect either session.`;
      return;
    }
    this.current = r;
    this.status.textContent = r.mode === 'phase'
      ? `Independent start, turn and end annotations · ${percent(r.coverage)} paired phase coverage. The two halves are stretched separately; this can hide tempo differences. Illustration only, not a timing or angle-delta score.`
      : `Verified shared-clock time · ${percent(r.overlap)} common-window overlap · ${percent(r.coverage)} paired coverage. Offline absolute differences on supported intervals: mean ${r.meanDeltaDeg}°, max ${r.maxDeltaDeg}°.`;
    this.views.hidden = false;
    this.slider.max = String(r.extent);
    this.slider.value = '0';
    for (const pane of this.panes) {
      const { side, player, video } = pane;
      const session = side === 'a' ? a : b;
      player.loadSession(session);
      const clock = r.videoClocks[side];
      pane.mediaState = !session.hasVideo ? 'Telemetry only.' : !clock ? 'Video clock unverified; use individual replay.' : 'Loading local video…';
      if (!clock) continue;
      void this.videoStore.getVideo(session.id).then(blob => {
        if (this.current !== r) return; // selection changed or sessions were deleted/evicted
        if (!blob) {
          pane.mediaState = 'Local video unavailable.';
          this.render();
          return;
        }
        video.onerror = () => {
          pane.mediaState = 'Local video could not be opened.';
          player.detachVideoElement();
          this.render();
        };
        video.onloadedmetadata = () => {
          pane.mediaState = '';
          player.attachVideoElement(video, clock);
          this.render();
        };
        video.src = URL.createObjectURL(blob);
      });
    }
    this.render();
  }

  render() {
    const r = this.current;
    const anchor = r?.at(Number(this.slider.value));
    if (!anchor) return;
    const position = r.mode === 'phase' ? `${+anchor.position.toFixed(1)} percent of the annotated cycle`
      : `${(anchor.position / 1000).toFixed(3)} seconds into the common window`;
    const descriptions = this.panes.map(({ side, video, note, reading, chart, player, mediaState }) => {
      const point = anchor[side];
      const value = point.angle === null ? 'angle unavailable (gap)' : `${point.angle.toFixed(1)}° interior angle`;
      reading.textContent = `${(point.timeMs / 1000).toFixed(3)} s in recording · ${value}`;
      note.textContent = mediaState || (point.videoTimeMs === null || !Number.isFinite(video.duration) || point.videoTimeMs / 1000 >= video.duration
        ? 'No verified video at this position.' : '');
      video.hidden = Boolean(note.textContent);
      if (!video.hidden && Math.abs(video.currentTime - point.videoTimeMs / 1000) > 1e-6) player.seekTime(point.timeMs);
      chart.render({ frames: r.charts[side], jointKey: r.angleKey, alignedAxis: { extent: r.extent, position: anchor.position, mode: r.mode } });
      return `Session ${side.toUpperCase()}: ${value}.`;
    });
    this.slider.setAttribute('aria-valuetext', [position, ...descriptions].join(' '));
  }
}

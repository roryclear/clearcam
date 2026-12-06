// Original schematic inputs. Contact, floor, support and camera annotations are
// authored with the scene; they are not inferred from the pose or taken from video.
export function stanceFrame(timestampMs, pose = 'down', { landmarks: edited, trackingQuality = 'good', ...annotations } = {}) {
  const liftLeft = pose === 'left-up' ? 0.12 : 0;
  const liftRight = pose === 'right-up' ? 0.12 : 0;
  const landmarks = Array(33).fill(null);
  for (const [id, x, y] of [
    [0, .50, .12], [11, .60, .24], [12, .40, .24],
    [13, .66, .39], [14, .34, .39], [15, .69, .51], [16, .31, .51],
    [23, .56, .50], [24, .44, .50], [25, .58, .70 - liftLeft / 2], [26, .42, .70 - liftRight / 2],
    [27, .60, .86 - liftLeft], [28, .40, .86 - liftRight],
    [29, .61, .89 - liftLeft], [30, .39, .89 - liftRight],
    [31, .65, .89 - liftLeft], [32, .35, .89 - liftRight],
  ]) landmarks[id] = { x, y, visibility: .99, presence: .99 };
  if (edited) edited(landmarks);
  return { timestampMs, landmarks, trackingQuality, annotation: {
    view: 'front', fixed: true, tilt: { rollDeg: 0, pitchDeg: 0 }, floorVisible: true,
    support: 'clear', feet: pose, ...annotations,
  } };
}

const interrupted = changes => [stanceFrame(0), stanceFrame(100, 'left-up'), stanceFrame(200, 'left-up'),
  stanceFrame(300, 'left-up', changes), stanceFrame(400, 'left-up'), stanceFrame(500),
  stanceFrame(600, 'right-up'), stanceFrame(700, 'right-up'), stanceFrame(800)];

export const balanceTraces = {
  'foot-return': { label: 'Visible lift and foot return', frames: [stanceFrame(0),
    ...Array.from({ length: 31 }, (_, i) => stanceFrame((i + 1) * 100, 'left-up')), stanceFrame(3200)] },
  occlusion: { label: 'Hidden foot', frames: interrupted({ landmarks: points => { points[31] = null; } }) },
  'hidden-support': { label: 'Unseen hand support', frames: interrupted({ support: 'unknown' }) },
  'support-touch': { label: 'Visible hand support', frames: interrupted({ support: 'touch', landmarks: points => { points[15].x = .76; } }) },
  tilt: { label: 'Tilted camera', frames: interrupted({ tilt: { rollDeg: 12, pitchDeg: 0 } }) },
  'wrong-view': { label: 'View changes to oblique', frames: interrupted({ view: 'oblique' }) },
  reset: { label: 'Reset during the lift', frames: [stanceFrame(0), stanceFrame(100, 'right-up'),
    stanceFrame(200, 'right-up'), { reset: true }, stanceFrame(400, 'right-up'), stanceFrame(500),
    stanceFrame(600, 'right-up'), stanceFrame(700, 'right-up'), stanceFrame(800)] },
};

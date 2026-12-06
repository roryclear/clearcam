import { createExtensionIfEnabled, FEATURE_FLAGS } from '../integrations/extension-contracts.mjs';

const MAX_GAP_MS = 400;
const MAX_SPEED = 4.5;
const MAX_INNOVATION = 0.10;
const MAX_OFFSET = 0.06;
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

// Each axis has a constant-velocity state and a symmetric 2×2 covariance.
function kalmanAxis(position, variance, accelerationSd) {
  let speed = 0;
  let p00 = variance, p01 = 0, p11 = accelerationSd ** 2;
  const q = p11;
  return (observed, dtMs) => {
    const dt = dtMs / 1000;
    const dt2 = dt * dt;
    const pp00 = p00 + 2 * dt * p01 + dt2 * p11 + q * dt2 ** 2 / 4;
    const pp01 = p01 + dt * p11 + q * dt2 * dt / 2;
    const pp11 = p11 + q * dt2;
    const denominator = pp00 + variance;
    const k0 = pp00 / denominator, k1 = pp01 / denominator;
    p00 = k0 * variance;
    p01 = k1 * variance;
    p11 = Math.max(0, pp11 - k1 * pp01);

    const prediction = position + speed * dt;
    const innovation = clamp(observed - prediction, -MAX_INNOVATION, MAX_INNOVATION);
    position = clamp(prediction + k0 * innovation, observed - MAX_OFFSET, observed + MAX_OFFSET);
    speed = clamp(speed + k1 * innovation, -MAX_SPEED, MAX_SPEED);
    return position;
  };
}

function initializeKalman(x, y, { accelerationSd, measurementSd }) {
  const fx = kalmanAxis(x, measurementSd ** 2, accelerationSd);
  const fy = kalmanAxis(y, measurementSd ** 2, accelerationSd);
  return (x, y, dt) => ({ x: fx(x, dt), y: fy(y, dt) });
}

function initializeAdaptive(x, y, { restMs, motionMs }) {
  let prev = { x, y };
  return (x, y, dt) => {
    const dx = x - prev.x, dy = y - prev.y;
    const motion = clamp((Math.hypot(dx, dy) - 0.003) / (0.025 - 0.003), 0, 1);
    const tau = restMs + motion * (motionMs - restMs);
    const alpha = -Math.expm1(-dt / tau);
    prev = { x: prev.x + alpha * dx, y: prev.y + alpha * dy };
    return { ...prev };
  };
}

/** Benchmark-only candidate factory. Consume accepted image observations, never rendered poses. */
export function createMeasurementFilterExperiment(manager, algorithm, options) {
  return createExtensionIfEnabled(manager, FEATURE_FLAGS.PT_FILTER_EXPERIMENT, () => {
    const initialize = algorithm === 'kalman' ? initializeKalman
      : algorithm === 'adaptive' ? initializeAdaptive : null;
    if (!initialize) throw new RangeError(`Unknown measurement filter: ${algorithm}`);
    const positive = (value, max) => Number.isFinite(value) && value > 0 && value <= max;
    if (algorithm === 'kalman' ? !positive(options?.accelerationSd, 100) || !positive(options?.measurementSd, 1)
      : !positive(options?.motionMs, options?.restMs) || !positive(options?.restMs, 1000)) {
      throw new RangeError(`Invalid ${algorithm} measurement filter configuration`);
    }
    const config = { ...options };
    let lastTime = null, update = null;
    function reset() {
      lastTime = null;
      update = null;
    }
    return {
      reset,
      filter(x, y, timeMs) {
        if (![x, y, timeMs].every(Number.isFinite) || timeMs < 0 || (lastTime !== null && timeMs <= lastTime)) {
          reset();
          return null;
        }
        const dt = timeMs - lastTime;
        lastTime = timeMs;
        if (!update || dt > MAX_GAP_MS) {
          update = initialize(x, y, config);
          return { x, y };
        }
        return update(x, y, dt);
      },
    };
  });
}

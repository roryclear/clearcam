/**
 * KineLab Motion 2.0 — Motion Intelligence Studio
 * Main application orchestrator connecting tracking, filtering, biomechanics,
 * modular exercise recognition, real-time overlays, settings, and session analytics.
 */

import { subjectBounds, followTransform } from './tracking/auto-frame.mjs';
import { ANGLE_DEFINITIONS, SKELETON_CONNECTIONS } from './pose-math.mjs';
import {
  trackingStatus,
  calculateTrunkAngle,
  calculateTrunkAngle3D,
  calculateShankAngle,
  calculateShankAngle3D,
  evaluateSquatBiomechanics,
  selectBilateralAngle,
  bilateralSide,
} from './biomechanics/angle-calculations.mjs';
import { ViewOrientationEstimator, SAGITTAL_ANGLE_KEYS } from './biomechanics/view-orientation.mjs';
import { computeFrameAngles } from './biomechanics/frame-angles.mjs';
import { WorldPoseFilter } from './filters/world-pose-filter.mjs';
import { cameraSetupProfile, defaultFramingAssistant } from './tracking/framing-assistant.mjs';
import { analyzeSymmetry } from './biomechanics/symmetry-analyzer.mjs';
import { PoseFilter } from './filters/pose-filter.mjs';
import { KinematicBoneFilter } from './filters/kinematic-filter.mjs';
import { PoseInterpolator } from './filters/pose-interpolator.mjs';
import { PerformanceMonitor } from './tracking/performance-monitor.mjs';
import { supportsVideoFrameCallback, selectFrameTime, missedFrames, FrameSampler } from './tracking/frame-clock.mjs';
import { MeasurementGate, MAX_MEASUREMENT_GAP_MS, imageLandmarkIssue, measurementReasonText, observedWorldLandmarks } from './tracking/measurement-gate.mjs';
import { isLikelyMobile, resolveModelChoice, modelPreferenceAfterFallback } from './tracking/device-profile.mjs';
import { DeviceLevel, correctImageRoll, correctWorldRoll } from './tracking/device-level.mjs';
import { setAngleConvention, getAngleConvention, formatAngle, angleLabel, angleSpaceLabel } from './biomechanics/angle-convention.mjs';
import { angleReliability } from './biomechanics/angle-reliability.mjs';
import { AdaptiveController } from './tracking/adaptive-controller.mjs';
import { MediaPipeRunner } from './tracking/mediapipe-runner.mjs';
import { OverlayRenderer } from './overlays/overlay-renderer.mjs';
import { defaultExerciseRegistry } from './exercises/exercise-registry.mjs';
import { advanceMeasuredExercise } from './exercises/measured-exercise.mjs';
import { renderMotionEducation } from './education/education-panel.mjs';
import { defaultSettingsManager } from './settings/settings-manager.mjs';
import { SessionRecorder } from './sessions/session-recorder.mjs';
import { defaultSessionStorage } from './sessions/session-storage.mjs';
import { TimelinePlayer } from './sessions/timeline-player.mjs';
import { ChartRenderer, LiveAngleHistory } from './sessions/chart-renderer.mjs';
import { exportToCSV, exportToJSON, exportRepsToCSV, downloadFile } from './sessions/export-helpers.mjs';
import { summarizeObservation } from './sessions/session-summary.mjs';
import { RepTracker, analyzeReps, summarizeSession, profileFor, countedReps } from './exercises/rep-analysis.mjs';
import { offlineSessionFrames, stripRawAngles } from './sessions/offline-analysis.mjs';
import { SessionComparisonView } from './sessions/session-comparison-view.mjs';
import { defaultAudioSynthesizer } from './integrations/audio-cues.mjs';
import { defaultVideoStore } from './sessions/video-store.mjs';

const el = id => document.getElementById(id);

// DOM Elements
const nodes = {
  // Stage & Video
  video: el('camera-video'),
  canvas: el('pose-canvas'),
  stage: el('video-stage'),
  followLayer: el('follow-layer'),
  empty: el('stage-empty'),
  startBtn: el('start-button'),
  stopBtn: el('stop-button'),
  flipBtn: el('switch-button'),
  recordBtn: el('record-button'),
  includeVideo: el('include-video'),
  recordingKind: el('recording-kind'),
  recIndicator: el('recording-indicator'),
  recTimer: el('rec-timer'),
  captureLabel: el('capture-label'),
  trackingGuidance: el('tracking-guidance'),
  message: el('app-message'),
  liveGraph: el('live-motion-chart'),
  liveJoint: el('live-motion-joint'),
  liveValue: el('live-motion-value'),

  // HUD
  hudState: el('hud-state'),
  hudAngleMode: el('hud-angle-mode'),
  inferenceFps: el('inference-fps'),
  modelName: el('model-name'),
  latencyDisplay: el('latency-display'),
  renderFps: el('render-fps'),
  droppedFrames: el('dropped-frames'),
  e2eLatency: el('e2e-latency'),

  // Quick Controls
  analysisMode: el('analysis-mode'),
  educationContent: el('motion-education-content'),
  educationFallback: el('motion-education-fallback'),
  setupControls: el('camera-setup-controls'),
  setupCue: el('camera-setup-cue'),
  setupSide: el('camera-setup-side'),
  setupConfirm: el('camera-setup-confirm'),
  setupStatus: el('camera-setup-status'),
  modelChoice: el('model-choice'),
  showAngles: el('show-angles'),
  showArcs: el('show-arcs'),

  // Telemetry & Insight
  angleDimToggle: el('angle-dim-toggle'),
  dimAuto: el('dim-auto'),
  dim3d: el('dim-3d'),
  dim2d: el('dim-2d'),
  telemetryNote: el('telemetry-note'),
  angleConventionNote: el('angle-convention-note'),
  angleList: el('angle-list'),
  insightTitle: el('insight-title'),
  exerciseBadge: el('exercise-badge'),
  repCount: el('rep-count'),
  repUnitLabel: el('rep-unit-label'),
  dynamicTelemetry: el('dynamic-telemetry'),
  feedback: el('squat-feedback'),
  resetReps: el('reset-reps'),
  symmetryGrid: el('symmetry-grid'),
  overallSymBadge: el('overall-sym-badge'),

  // Settings Modal
  openSettingsBtn: el('open-settings'),
  closeSettingsBtn: el('close-settings'),
  settingsDialog: el('settings-dialog'),
  resetDefaultsBtn: el('reset-defaults-btn'),
  clearAllSessionsBtn: el('clear-all-sessions-btn'),
  storageEstimateLabel: el('storage-estimate-label'),

  // Settings Inputs
  cfgCameraFacing: el('cfg-camera-facing'),
  cfgCameraMirror: el('cfg-camera-mirror'),
  cfgCameraRes: el('cfg-camera-res'),
  cfgTrackModel: el('cfg-track-model'),
  cfgTrackAutoFallback: el('cfg-track-autofallback'),
  cfgTrackSmoothing: el('cfg-track-smoothing'),
  cfgTrackConfidence: el('cfg-track-confidence'),
  cfgTrackAngleDim: el('cfg-track-angledim'),
  cfgTrackLevel: el('cfg-track-level'),
  cfgTrackTiltFix: el('cfg-track-tiltfix'),
  cfgOverlaySkeleton: el('cfg-overlay-skeleton'),
  cfgOverlayJoints: el('cfg-overlay-joints'),
  cfgOverlayLabels: el('cfg-overlay-labels'),
  cfgOverlayArcs: el('cfg-overlay-arcs'),
  cfgOverlayTrails: el('cfg-overlay-trails'),
  cfgOverlayPredict: el('cfg-overlay-predict'),
  cfgOverlayConvention: el('cfg-overlay-convention'),
  cfgOverlayDirection: el('cfg-overlay-direction'),
  cfgOverlaySymHud: el('cfg-overlay-symhud'),
  cfgOverlayGhost: el('cfg-overlay-ghost'),
  cfgExerciseSensitivity: el('cfg-exercise-sensitivity'),
  cfgExerciseAudio: el('cfg-exercise-audio'),
  cfgExerciseVoice: el('cfg-exercise-voice'),

  // Segment Metrics
  valTrunkLean: el('val-trunk-lean'),
  valShankTilt: el('val-shank-tilt'),
  valSquatAlign: el('val-squat-align'),

  // Analytics & Replay Drawer
  openRecordingsBtn: el('open-recordings'),
  closeAnalyticsBtn: el('close-analytics'),
  analyticsDrawer: el('analytics-drawer'),
  sessionCountBadge: el('session-count-badge'),
  activeSessionTitle: el('active-session-title'),
  sessionSelectTop: el('session-select-top'),
  workoutResultsCard: el('workout-results-card'),
  resExerciseTag: el('res-exercise-tag'),
  resTimestamp: el('res-timestamp'),
  resRepCount: el('res-rep-count'),
  resDuration: el('res-duration'),
  resPeakAngle: el('res-peak-angle'),
  resSymmetry: el('res-symmetry'),
  replayVideo: el('replay-video'),
  replayCanvas: el('replay-canvas'),
  replayNoVideo: el('replay-no-video'),
  playPauseBtn: el('play-pause-btn'),
  stepBackBtn: el('step-back-btn'),
  stepFwdBtn: el('step-fwd-btn'),
  timelineTime: el('timeline-time'),
  timelineScrubber: el('timeline-scrubber'),
  chartCanvas: el('analytics-chart'),
  chartJointSelect: el('chart-joint'),
  savedSessionsList: el('saved-sessions-list'),
  exportJsonBtn: el('export-json-btn'),
  exportCsvBtn: el('export-csv-btn'),
  exportRepsBtn: el('export-reps-btn'),
  repLog: el('rep-log'),
  repLogLast: el('rep-log-last'),
  repLogSummary: el('rep-log-summary'),
  resAvgRom: el('res-avg-rom'),
  resTempo: el('res-tempo'),
  resTempoLabel: el('res-tempo-label'),
  resQuality: el('res-quality'),
  setGhostBtn: el('set-ghost-btn'),
  deleteSessionBtn: el('delete-session-btn'),
};

// Subsystem Instances
const settings = defaultSettingsManager;
const filter = new PoseFilter();
const worldFilter = new WorldPoseFilter();
const kinematicFilter = new KinematicBoneFilter();
// Separate bone-length state for the unfiltered angles recorded for offline re-analysis.
const rawKinematicFilter = new KinematicBoneFilter();
const viewEstimator = new ViewOrientationEstimator();
const repTracker = new RepTracker();
const interpolator = new PoseInterpolator({ lambda: 32.0 });
const measurementGate = new MeasurementGate();
const perf = new PerformanceMonitor();
const adaptive = new AdaptiveController();
const runner = new MediaPipeRunner();
const deviceLevel = new DeviceLevel();
// A/B switch for the inference input: ?input=direct feeds the <video> straight to the GPU
// delegate (no 2D-canvas downscale); compare the E2E figure in the HUD against the default.
{
  const inputPreset = new URLSearchParams(globalThis.location?.search ?? '').get('input');
  if (inputPreset) runner.setInferencePreset(inputPreset);
}
const overlay = new OverlayRenderer(nodes.canvas);
const replayOverlay = new OverlayRenderer(nodes.replayCanvas);
const recorder = new SessionRecorder();
const storage = defaultSessionStorage;
const videoStore = defaultVideoStore;
const player = new TimelinePlayer();
const chart = new ChartRenderer(nodes.chartCanvas);
const liveChart = new ChartRenderer(nodes.liveGraph);
const liveHistory = new LiveAngleHistory();
const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)');
const audio = defaultAudioSynthesizer;

// Application State
const appState = {
  stream: null,
  streamEvents: null,
  cameraFacing: null,
  previewMirrored: false,
  active: false,
  starting: false,
  sessionToken: 0,
  raf: 0,
  lastVideoTime: -1,
  lastInferenceAt: -Infinity,
  FRAME_INTERVAL_MS: 28, // High-throughput ~35 FPS real-time motion tracking
  lastMeasurement: null,
  frameId: 0,
  lastFraming: null,
  setupProfile: null,
  lastTilt: null, // { rollDeg, pitchDeg } from the gravity sensor, or null
  activeExerciseInstance: null,
  exerciseState: null,
  currentSessionViewing: null,
  recStartTime: 0,
  recTimerInterval: 0,
  stoppingRecording: null,
  videoRequested: false,
  deletingSessions: false,
  ghostSessionId: null,
  fallbackSessionToken: null, // camera session whose faster-model fallback is loading
  lastUiAt: -Infinity, // DOM telemetry is throttled; pose math still runs every frame
  useVideoFrameCallback: false, // inference runs per camera frame via requestVideoFrameCallback
  vfcHandle: 0,
  lastPresentedFrames: null,
  frameSampler: null, // FrameSampler: inference cap on camera cadence (set in startCamera)
  lastFrameTime: -Infinity, // MediaPipe VIDEO timestamps must strictly increase, across sessions too
  pendingOverlay: null, // { timeMs, clock } of the newest landmarks not yet drawn
};

/** Overlay extrapolation cap; prediction is reliable only over short horizons. */
const OVERLAY_PREDICTION_MS = 40;

const KNEE_EXERCISES = new Set(['squat', 'sit_to_stand', 'lunge']);
const SHOULDER_EXERCISES = new Set(['shoulder_abduction', 'shoulder_flexion']);
const normalizeExerciseId = id => String(id || '').replace(/-/g, '_');
const UI_INTERVAL_MS = 80; // ~12 Hz is plenty for numbers; avoids rebuilding DOM at inference rate

let lastSubjectAt = -Infinity;
let previewRatio = null;
let graphMeasurement = null;
let lastGraphDraw = -Infinity;
let graphHasHistory = false;

function updateAutoFrame(bounds, now, video) {
  const aspect = nodes.stage.clientWidth / nodes.stage.clientHeight;
  const transform = followTransform(bounds, video.videoWidth / video.videoHeight, aspect, appState.previewMirrored);
  if (transform) {
    lastSubjectAt = now;
    if (nodes.followLayer.style.transform !== transform) nodes.followLayer.style.transform = transform;
  } else if (now - lastSubjectAt > 650) {
    nodes.followLayer.style.transform = '';
  }
}

function updatePreviewScale() {
  const { videoWidth, videoHeight } = nodes.video;
  previewRatio = videoWidth && videoHeight
    ? Math.min(nodes.stage.clientWidth / videoWidth, nodes.stage.clientHeight / videoHeight) : null;
}

function syncPreviewSize() {
  const { videoWidth, videoHeight } = nodes.video;
  if (!videoWidth || !videoHeight) return;
  nodes.stage.style.aspectRatio = `${videoWidth} / ${videoHeight}`;
  if (nodes.canvas.width !== videoWidth) nodes.canvas.width = videoWidth;
  if (nodes.canvas.height !== videoHeight) nodes.canvas.height = videoHeight;
  updatePreviewScale();
}

function syncPreviewMirror(cfg) {
  const mirrored = cfg.camera.mirroring === 'on' ||
    (cfg.camera.mirroring === 'auto' && appState.cameraFacing === 'user');
  if (appState.previewMirrored !== mirrored) {
    nodes.followLayer.style.transform = '';
    overlay.clear();
  }
  appState.previewMirrored = mirrored;
  nodes.video.style.transform = mirrored ? 'scaleX(-1)' : 'none';
}

function renderLiveGraph(now = performance.now()) {
  const key = nodes.liveJoint.value || 'leftKnee';
  const label = ANGLE_DEFINITIONS.find(def => def.key === key);
  const value = graphMeasurement?.angles?.[key];
  const reason = measurementReasonText(graphMeasurement?.joints[key]?.reason);
  const source = angleSpaceLabel(graphMeasurement?.sources?.[key], graphMeasurement?.yawAdjusted2D && SAGITTAL_ANGLE_KEYS.includes(key));
  const reading = !appState.active ? 'Waiting for camera.' : Number.isFinite(value)
    ? `${formatAngle(key, value)}${source ? ` · ${source}` : ''}`
    : `Reading unavailable${reason ? ` · ${reason}` : ''}`;
  const text = appState.active && label ? `${angleLabel(label)}: ${reading}` : reading;
  if (nodes.liveValue.textContent !== text) nodes.liveValue.textContent = text;
  const { clientWidth, clientHeight } = nodes.liveGraph;
  if (!(clientWidth > 70 && clientHeight > 40)) return;
  const pixelRatio = window.devicePixelRatio || 1;
  const width = Math.round(clientWidth * pixelRatio), height = Math.round(clientHeight * pixelRatio);
  if (nodes.liveGraph.width !== width) nodes.liveGraph.width = width;
  if (nodes.liveGraph.height !== height) nodes.liveGraph.height = height;
  liveChart.ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  const windowEndMs = Math.max(now, graphMeasurement?.context.timeMs ?? 0);
  const frames = liveHistory.recent(windowEndMs);
  graphHasHistory = frames.length > 0;
  liveChart.render({ frames, jointKey: key,
    windowEndMs, angleConvention: getAngleConvention(), pixelRatio });
  lastGraphDraw = now;
}

function clearLiveGraph() {
  graphMeasurement = null;
  liveHistory.clear();
  renderLiveGraph();
}

// UI Angle Row Cache
const angleRows = new Map();
for (const def of ANGLE_DEFINITIONS) {
  const row = document.createElement('div');
  row.className = 'angle-row';
  const label = document.createElement('span');
  label.className = 'angle-label';
  label.textContent = def.label;
  const value = document.createElement('span');
  value.className = 'angle-value unavailable';
  value.textContent = '—';
  const reading = document.createElement('span');
  reading.className = 'angle-reading';
  const space = document.createElement('span');
  space.className = 'angle-space';
  reading.append(value, space);
  row.append(label, reading);
  nodes.angleList.append(row);
  angleRows.set(def.key, { row, label, value, space });
}

/**
 * Applies the angle display convention: row labels and the open results card's peak are
 * reformatted now. A paused replay re-emits its current frame (without seeking, so the
 * video position is kept), so the replay canvas and telemetry redraw together from the
 * selected recording; live values and a running replay follow on their next frame.
 */
function applyAngleConvention(convention) {
  setAngleConvention(convention);
  for (const def of ANGLE_DEFINITIONS) angleRows.get(def.key).label.textContent = angleLabel(def);
  nodes.angleConventionNote.textContent = (getAngleConvention() === 'interior'
    ? 'Interior angles: 180° at straight for knee and elbow.'
    : 'Flexion display: 0° at straight for knee and elbow.') +
    ' Hip uses trunk–thigh; shoulder uses arm-to-trunk (0° with arm at side). Preview numbers use this convention; arcs are image guides.';
  const peak = appState.resultsPeak;
  if (peak && nodes.resPeakAngle) nodes.resPeakAngle.textContent = peak.deg !== null ? formatAngle(peak.joint, peak.deg) : '—';
  if (player.session && !player.isPlaying) player.notify();
  renderLiveGraph();
}

/** Recorded [x, y, z, conf] landmarks → objects the reliability checks read. */
function recordedLandmarks(landmarks) {
  if (!Array.isArray(landmarks)) return null;
  return landmarks.map(p => (Array.isArray(p) ? { x: p[0], y: p[1], z: p[2], visibility: p[3] ?? 1 } : p));
}

/** Replay telemetry: recorded confidence feeds the reliability flags; no live view estimate. */
function renderReplayTelemetry(frame) {
  renderTelemetry(frame.angles, null, null, true, 640, 480, {
    reliabilityLandmarks: recordedLandmarks(frame.landmarks),
    replay: true,
  });
  renderSymmetry(frame.angles);
}
applyAngleConvention(settings.get().overlays.angleConvention);
settings.subscribe(cfg => {
  if (cfg?.overlays?.angleConvention && cfg.overlays.angleConvention !== getAngleConvention()) {
    applyAngleConvention(cfg.overlays.angleConvention);
  }
});

function announce(message, isError = false) {
  nodes.message.textContent = message;
  nodes.message.classList.toggle('is-error', isError);
}

function updateTrackingHUD(status, framing = null, reason = null) {
  const adjust = framing?.status && framing.status !== 'optimal' ? framing.guidance : '';
  const confidence = reason === 'recovering' || status === 'searching' ? 'checking'
    : status === 'lost' || status === 'waiting' ? 'not available'
    : reason || adjust || status === 'partial' ? 'limited' : 'usable';
  const detail = measurementReasonText(reason) || adjust || (status === 'good' ? 'Body is visible.'
    : status === 'partial' ? 'Part of the body is out of view. Some angles may be missing.'
    : status === 'lost' ? 'Step into camera view.'
    : status === 'searching' ? 'Looking for a pose.' : 'Waiting for camera.');
  const heading = `Tracking confidence: ${confidence}`;
  if (nodes.hudState.textContent !== heading) nodes.hudState.textContent = heading;
  if (nodes.trackingGuidance.textContent !== detail) nodes.trackingGuidance.textContent = detail;
}

const ANGLE_MODES = ['auto', '3d', '2d'];

function updateAngleDimUI(dimension = 'auto') {
  const mode = ANGLE_MODES.includes(dimension) ? dimension : 'auto';
  if (nodes.hudAngleMode) {
    nodes.hudAngleMode.textContent = mode === 'auto' ? 'AUTO SOURCES' : mode === '3d' ? 'EST. 3D PREFERRED' : 'PROJECTED 2D';
  }
  nodes.dimAuto?.classList.toggle('active', mode === 'auto');
  nodes.dim3d?.classList.toggle('active', mode === '3d');
  nodes.dim2d?.classList.toggle('active', mode === '2d');
  if (nodes.telemetryNote) {
    nodes.telemetryNote.textContent = mode === 'auto'
      ? 'Auto can select projected 2D, adjust it for estimated yaw, use model-estimated 3D, or blend the estimates. See each joint’s source.'
      : mode === '3d'
        ? 'Model-estimated 3D uses inferred depth, not calibrated measurements. A joint falls back to projected 2D when 3D is unavailable.'
        : 'Projected 2D uses source-image pixels, without depth or yaw correction. Preview mirroring does not swap anatomical left and right.';
  }
  if (nodes.cfgTrackAngleDim) {
    nodes.cfgTrackAngleDim.value = mode;
  }
}

function renderTelemetry(angles, smoothedLandmarks = null, worldLandmarks = null, use3DSegments = true, width = 640, height = 480, {
  measurement = null,
  reliabilityLandmarks = null,
  sources = null,
  yawAdjusted2D = false,
  replay = false,
} = {}) {
  const replayReliability = replay ? angleReliability(angles, reliabilityLandmarks, null) : null;
  for (const def of ANGLE_DEFINITIONS) {
    const { row, value, space } = angleRows.get(def.key);
    const measured = angles?.[def.key];
    const available = Number.isFinite(measured);
    value.textContent = formatAngle(def.key, measured);
    value.classList.toggle('unavailable', !available);
    const reason = measurement?.joints[def.key]?.reason;
    const sourceLabel = !available ? measurementReasonText(reason) : replay ? 'Source not recorded'
      : angleSpaceLabel(sources?.[def.key], yawAdjusted2D && SAGITTAL_ANGLE_KEYS.includes(def.key));
    if (space.textContent !== sourceLabel) space.textContent = sourceLabel;
    const warning = measurementReasonText(reason) || replayReliability?.[def.key]?.reason || '';
    row.classList.toggle('is-uncertain', Boolean(warning));
    row.title = warning;
  }

  // Segment angles (Trunk & Shank) and Squat Alignment Evaluation. Phone roll adds 1:1 to
  // angles measured against the image vertical; optionally undo it (beta).
  const cfg = settings.get();
  const roll = cfg.tracking.tiltCorrection ? appState.lastTilt?.rollDeg : null;
  if (Number.isFinite(roll)) {
    smoothedLandmarks = correctImageRoll(smoothedLandmarks, roll, width, height, cfg.camera.facingMode);
    worldLandmarks = correctWorldRoll(worldLandmarks, roll, cfg.camera.facingMode);
  }
  const trunk = use3DSegments && worldLandmarks
    ? calculateTrunkAngle3D(worldLandmarks)
    : calculateTrunkAngle(smoothedLandmarks, width, height);
  // Measure the shank on the more visible side; the occluded leg is unreliable side-on.
  const kneeSide = bilateralSide(angles, smoothedLandmarks, 'Knee');
  const shankSide = kneeSide === 'right' ? 'right' : 'left';
  const shank = !kneeSide ? null : use3DSegments && worldLandmarks
    ? calculateShankAngle3D(worldLandmarks, shankSide)
    : calculateShankAngle(smoothedLandmarks, width, height, shankSide);

  if (nodes.valTrunkLean) {
    nodes.valTrunkLean.textContent = Number.isFinite(trunk) ? `${Math.round(trunk)}°` : '—';
  }
  if (nodes.valShankTilt) {
    nodes.valShankTilt.textContent = Number.isFinite(shank) ? `${Math.round(shank)}°` : '—';
  }
  if (nodes.valSquatAlign) {
    const knee = selectBilateralAngle(angles, smoothedLandmarks, 'Knee');
    const evalResult = evaluateSquatBiomechanics({ kneeAngle: knee, trunkAngle: trunk, shankAngle: shank });
    nodes.valSquatAlign.textContent = evalResult.alignmentScore;
    nodes.valSquatAlign.classList.toggle('warn', evalResult.alignmentScore === 'TORSO LEAN');
  }
  const baselineEl = document.getElementById('baseline-deviation');
  if (baselineEl) {
    const baseline = settings.get().exercise.baseline;
    const knee = [angles?.leftKnee, angles?.rightKnee].filter(Number.isFinite);
    const hip = [angles?.leftHip, angles?.rightHip].filter(Number.isFinite);
    if (baseline && knee.length && hip.length) {
      // Flexion runs opposite to the interior angle, so its deltas flip sign.
      const k = getAngleConvention() === 'clinical' ? -1 : 1;
      const dKnee = Math.round(k * (knee.reduce((s, v) => s + v, 0) / knee.length - baseline.standingKneeDeg) * 10) / 10;
      const dHip = Math.round(k * (hip.reduce((s, v) => s + v, 0) / hip.length - baseline.standingHipDeg) * 10) / 10;
      baselineEl.textContent = `Baseline Δ knee ${dKnee > 0 ? '+' : ''}${dKnee}° · hip ${dHip > 0 ? '+' : ''}${dHip}°`;
    } else {
      baselineEl.textContent = baseline ? 'Baseline Δ — (angles unavailable)' : '';
    }
  }
}

function renderSymmetry(angles) {
  const cfg = settings.get();
  if (!cfg.overlays.showSymmetryHUD) return;

  const report = analyzeSymmetry(angles);
  nodes.symmetryGrid.innerHTML = '';

  for (const [id, data] of Object.entries(report.pairs)) {
    const row = document.createElement('div');
    row.className = 'sym-row';
    const label = document.createElement('span');
    label.className = 'sym-label';
    label.textContent = data.label;

    const valGroup = document.createElement('span');
    valGroup.className = 'sym-vals';

    const lText = formatAngle(id, data.left);
    const rText = formatAngle(id, data.right);
    valGroup.textContent = `L: ${lText} / R: ${rText}`;

    if (Number.isFinite(data.diffDeg)) {
      const diffSpan = document.createElement('span');
      diffSpan.className = `sym-diff ${data.isSymmetric ? '' : 'asym'}`;
      diffSpan.textContent = `Δ${data.diffDeg}°`;
      valGroup.appendChild(diffSpan);
    }

    row.append(label, valGroup);
    nodes.symmetryGrid.append(row);
  }

  if (report.overallAsymmetryDeg !== null) {
    const isGood = report.overallAsymmetryDeg <= 10.0;
    nodes.overallSymBadge.textContent = isGood ? 'BALANCED' : `ASYM ±${report.overallAsymmetryDeg}°`;
    nodes.overallSymBadge.classList.toggle('is-asym', !isGood);
  } else {
    nodes.overallSymBadge.textContent = 'NO DATA';
    nodes.overallSymBadge.classList.remove('is-asym');
  }
}

function renderDynamicTelemetry(items) {
  nodes.dynamicTelemetry.innerHTML = '';
  for (const item of items) {
    const div = document.createElement('div');
    div.className = 'dyn-item';
    const lbl = document.createElement('span');
    lbl.className = 'dyn-label';
    lbl.textContent = item.label;
    const val = document.createElement('span');
    val.className = 'dyn-val';
    val.textContent = item.value;
    div.append(lbl, val);
    nodes.dynamicTelemetry.append(div);
  }
}

const fmtSec = ms => (Number.isFinite(ms) ? `${(ms / 1000).toFixed(1)}s` : '--');

function resetRepLog(exerciseId) {
  repTracker.reset(exerciseId);
  if (nodes.repLog) {
    nodes.repLog.hidden = true;
    nodes.repLogLast.textContent = '';
    nodes.repLogSummary.textContent = '';
  }
}

/** Live per-rep line: ROM, tempo and confidence of the rep that just finished. */
function renderRepLog(rep) {
  const profile = repTracker.profile;
  if (!nodes.repLog || !profile || !rep) return;
  const [p1, p2] = profile.phases;
  nodes.repLogLast.replaceChildren();
  nodes.repLogLast.append(`Rep ${rep.index} · ROM ${Math.round(rep.romDeg)}° · ${p1} ${fmtSec(rep.phase1Ms)} / ${p2} ${fmtSec(rep.phase2Ms)} `);
  const flag = document.createElement('span');
  flag.className = rep.quality === 'ok' ? 'rep-ok' : 'rep-flag';
  flag.textContent = rep.quality === 'ok' ? '✓' : '⚠ low confidence';
  nodes.repLogLast.append(flag);
  const s = repTracker.summary();
  nodes.repLogSummary.textContent = s.reliable
    ? `Avg ROM ${Math.round(s.avgRomDeg)}°${s.romCvPct !== null ? ` (±${Math.round(s.romCvPct)}%)` : ''} · ${p1} ${fmtSec(s.avgPhase1Ms)} / ${p2} ${fmtSec(s.avgPhase2Ms)}${s.repsPerMin !== null ? ` · ${Math.round(s.repsPerMin)}/min` : ''} · ${s.reliable}/${s.total} reliable`
    : `${s.lowConfidence} low-confidence rep${s.lowConfidence === 1 ? '' : 's'} excluded · improve lighting or framing`;
  nodes.repLog.hidden = false;
}

const SETUP_RECHECK = new Set(['oblique', 'wrong-view', 'view-uncertain', 'side-uncertain', 'side-conflict', 'roll', 'pitch']);

function renderCameraSetup(setup = null, reason = null) {
  const supported = Boolean(appState.setupProfile);
  const state = !supported ? 'unsupported' : setup?.state ?? 'unavailable';
  const text = !supported ? 'No setup check for this exercise.'
    : setup?.guidance ?? (reason ? measurementReasonText(reason)
      : appState.active ? 'Waiting for a new source frame.' : 'Start the camera to check setup.');
  if (nodes.setupStatus.dataset.state !== state) nodes.setupStatus.dataset.state = state;
  if (nodes.setupStatus.textContent !== text) nodes.setupStatus.textContent = text;
}

function resetCameraSetup(clearSide = false) {
  if (clearSide) nodes.setupSide.value = '';
  nodes.setupConfirm.checked = false;
  nodes.setupControls.hidden = !appState.setupProfile;
  nodes.setupCue.textContent = appState.setupProfile?.cue ?? '';
  nodes.setupSide.disabled = !appState.active || !appState.setupProfile;
  nodes.setupConfirm.disabled = nodes.setupSide.disabled || !nodes.setupSide.value;
  measurementGate.resetSetup();
  renderCameraSetup();
}

function switchExercise(exerciseId) {
  const cfg = settings.update({ exercise: { activeExercise: exerciseId } });
  resetRepLog(exerciseId);
  measurementGate.reset();
  clearLiveGraph();
  if (appState.active) updateTrackingHUD('searching');
  appState.setupProfile = cameraSetupProfile(exerciseId);
  resetCameraSetup(true);
  if (nodes.analysisMode.value !== exerciseId) nodes.analysisMode.value = exerciseId;
  renderMotionEducation(nodes.educationContent, nodes.educationFallback, exerciseId);

  if (exerciseId === 'free') {
    appState.activeExerciseInstance = null;
    appState.exerciseState = null;
    nodes.insightTitle.textContent = 'Free Tracking';
    nodes.exerciseBadge.textContent = 'EXPLORATION';
    nodes.repCount.textContent = '—';
    nodes.repUnitLabel.textContent = 'FREE MODE';
    nodes.feedback.textContent = 'Free tracking active. Joint angles and skeleton stream live.';
    nodes.dynamicTelemetry.innerHTML = '';
    return;
  }

  const ex = defaultExerciseRegistry.get(exerciseId);
  if (ex) {
    ex.setSensitivity(cfg.exercise.sensitivity);
    appState.activeExerciseInstance = ex;
    appState.exerciseState = ex.createState();
    const stance = ex.id === 'single_leg_balance';
    nodes.insightTitle.textContent = `${ex.name} Monitor`;
    nodes.exerciseBadge.textContent = stance ? 'TEACHING' : ex.type.toUpperCase();
    nodes.repCount.textContent = stance ? '—' : '00';
    nodes.repUnitLabel.textContent = stance ? 'LIVE TIMING OFF' : 'REPETITIONS';
    nodes.feedback.textContent = ex.getFeedback(appState.exerciseState);
    renderDynamicTelemetry(ex.getTelemetry(appState.exerciseState));
  }
}

function handleExerciseFrame(measurement) {
  if (!appState.activeExerciseInstance) return;

  const prevState = appState.exerciseState;
  const result = advanceMeasuredExercise(appState.activeExerciseInstance, prevState, measurement);
  const nextState = result.state;
  appState.exerciseState = nextState;

  const finishedRep = repTracker.update({ angles: result.angles, landmarks: result.landmarks,
    timestampMs: measurement.context.timeMs, reps: nextState.reps, status: nextState.status });
  if (finishedRep) renderRepLog(finishedRep);
  if (result.paused) {
    nodes.feedback.textContent = result.guidance;
    nodes.dynamicTelemetry.replaceChildren();
    if (appState.activeExerciseInstance.type === 'hold') nodes.repCount.textContent = '—';
    return;
  }

  // Sound cues on rep completion, depth target, or milestone
  if (settings.get().exercise.audioCues) {
    if (nextState.reps > (prevState?.reps ?? 0)) {
      audio.playRepCount();
      audio.speakRep(nextState.reps);
    } else if (nextState.justHitDepth) {
      audio.playDepthTarget();
    } else if (nextState.phase === 'holding' && Math.floor(nextState.currentHoldSec) > Math.floor(prevState?.currentHoldSec ?? 0)) {
      audio.playHoldTick();
    }
  }

  // Update Telemetry Display (throttled, but always on a rep change)
  const repChanged = nextState.reps !== prevState?.reps;
  if (!appState.uiDue && !repChanged && prevState.status !== 'tracking-lost') return;
  if (appState.activeExerciseInstance.type === 'hold') {
    nodes.repCount.textContent = String(Math.floor(nextState.currentHoldSec)).padStart(2, '0');
  } else {
    nodes.repCount.textContent = String(nextState.reps ?? 0).padStart(2, '0');
  }

  nodes.feedback.textContent = appState.activeExerciseInstance.getFeedback(nextState);
  renderDynamicTelemetry(appState.activeExerciseInstance.getTelemetry(nextState));
}

// Display loop (requestAnimationFrame): draws the overlay at the display rate. Inference
// runs once per camera frame in onVideoFrame(), or here by polling when the browser
// lacks requestVideoFrameCallback.
function frameLoop() {
  if (!appState.active) return;
  appState.raf = window.requestAnimationFrame(frameLoop);
  perf.recordRenderFrame();

  const video = nodes.video;
  const now = performance.now();
  const cfg = settings.get();

  if (appState.lastMeasurement && appState.lastMeasurement.reason !== 'stale-frame' &&
      now - appState.lastMeasurement.context.receivedAt > MAX_MEASUREMENT_GAP_MS) {
    resetMeasurementFilters();
    measurementGate.reset();
    appState.uiDue = true;
    const context = { streamEpoch: appState.sessionToken, frameId: null, timeMs: now, receivedAt: now,
      clock: 'callback', issue: 'stale-frame', width: video.videoWidth, height: video.videoHeight };
    appState.lastFraming = null;
    publishMeasurement(measurementGate.update({ context, exerciseId: cfg.exercise.activeExercise }), 'lost');
  }
  if (appState.lastMeasurement?.reason === 'stale-frame' && graphHasHistory && now - lastGraphDraw >= 200) {
    renderLiveGraph(now);
  }

  // 1. Decoupled 60/120 FPS High-Fluidity Overlay Rendering
  interpolator.setPrediction(cfg.overlays.predictiveOverlay ? OVERLAY_PREDICTION_MS : 0);
  const renderedLandmarks = interpolator.step(now);
  if (!renderedLandmarks) {
    // No pose in view: clear the last skeleton instead of leaving it frozen on screen.
    overlay.render({ landmarks: null, measurement: appState.lastMeasurement }, {
      showGhost: cfg.overlays.showGhost,
      showFramingGuidance: false,
      mirrored: appState.previewMirrored,
    });
  } else if (appState.lastMeasurement) {
    overlay.render({
      landmarks: renderedLandmarks,
      measurement: appState.lastMeasurement,
      timestampMs: now,
      framing: appState.lastFraming,
    }, {
      showSkeleton: cfg.overlays.showSkeleton,
      showJointMarkers: cfg.overlays.showJointMarkers,
      showDegreeLabels: cfg.overlays.showDegreeLabels && nodes.showAngles.checked,
      showAngleArcs: cfg.overlays.showAngleArcs && nodes.showArcs.checked,
      showMotionTrails: cfg.overlays.showMotionTrails,
      showDirection: cfg.overlays.showDirection,
      showGhost: cfg.overlays.showGhost,
      showFramingGuidance: false,
      mirrored: appState.previewMirrored,
      reducedMotion: reducedMotion?.matches,
      displayRatio: previewRatio,
      minVisibility: cfg.tracking.confidenceThreshold,
    });
  }
  if (renderedLandmarks && appState.pendingOverlay) {
    // Capture → overlay drawn (the canvas is composited with this display frame).
    perf.recordPipelineLatency('overlay', performance.now() - appState.pendingOverlay.timeMs, appState.pendingOverlay.clock);
    appState.pendingOverlay = null;
  }

  // 2. Fallback inference scheduling: poll for a new video frame (bounded at ~35 FPS).
  if (appState.useVideoFrameCallback) return;
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      video.currentTime === appState.lastVideoTime ||
      now - appState.lastInferenceAt < appState.FRAME_INTERVAL_MS) {
    return;
  }
  appState.lastVideoTime = video.currentTime;
  processFrame(video, now, null);
}

/** requestVideoFrameCallback handler: runs once per new camera frame. */
function onVideoFrame(token, metadata) {
  // The token stops a callback chain from an earlier camera session.
  if (!appState.active || !appState.useVideoFrameCallback || token !== appState.sessionToken) return;
  const video = nodes.video;
  appState.vfcHandle = video.requestVideoFrameCallback((_, m) => onVideoFrame(token, m));
  const duplicate = Number.isFinite(appState.lastPresentedFrames) &&
    Number.isFinite(metadata?.presentedFrames) && metadata.presentedFrames <= appState.lastPresentedFrames;
  perf.recordDroppedFrame(missedFrames(appState.lastPresentedFrames, metadata?.presentedFrames));
  appState.lastPresentedFrames = metadata?.presentedFrames ?? null;
  const now = performance.now();
  // Cap on the camera's own cadence (60 fps cameras: every other frame), not callback spacing.
  const clock = selectFrameTime(now, metadata, appState.lastFrameTime);
  if (!duplicate && !clock.issue && !appState.frameSampler.due(metadata, clock.timeMs)) return;
  processFrame(video, now, metadata, duplicate);
}

function resetMeasurementFilters() {
  filter.reset();
  worldFilter.reset();
  kinematicFilter.reset();
  rawKinematicFilter.reset();
  viewEstimator.reset();
  interpolator.reset();
  overlay.clear();
  appState.pendingOverlay = null;
}

function publishMeasurement(measurement, quality, use3DSegments = false, rawAngles = null) {
  const before = appState.lastMeasurement;
  const { context, joints, angles, landmarks, worldLandmarks, sources, yawAdjusted2D } = measurement;
  appState.lastMeasurement = measurement;
  graphMeasurement = measurement;
  liveHistory.push(measurement);
  renderCameraSetup(measurement.setup, measurement.reason);
  const allJoints = Object.values(joints);
  const reason = measurement.reason ?? measurement.counterReason
    ?? (allJoints.every(joint => joint.value === null) ? allJoints[0].reason : null);
  // Throttle numeric updates, never delay invalidation/recovery behind the UI throttle.
  appState.uiDue ||= before?.reason !== measurement.reason || before?.counterReason !== measurement.counterReason ||
    ANGLE_DEFINITIONS.some(({ key }) => before?.joints[key].reason !== joints[key].reason);
  if (appState.uiDue) {
    renderTelemetry(angles, landmarks, worldLandmarks, use3DSegments, context.width, context.height,
      { measurement, sources, yawAdjusted2D });
    renderSymmetry(angles);
    updateTrackingHUD(quality, appState.lastFraming, reason);
    renderLiveGraph();
  }
  handleExerciseFrame(measurement);
  if (recorder.isRecording) {
    recorder.recordFrame({ measurement, rawAngles,
      phase: appState.exerciseState?.phase ?? 'tracking',
      status: measurement.reason ? 'tracking-lost' : (appState.exerciseState?.status ?? 'active'),
      reps: appState.exerciseState?.reps ?? 0,
    });
  }
}

/**
 * Runs pose inference and analysis on the current video frame.
 * @param {HTMLVideoElement} video
 * @param {number} callNow performance.now() when processing started (UI throttling)
 * @param {Object|null} metadata VideoFrameCallbackMetadata, or null when polling
 */
function processFrame(video, callNow, metadata, duplicate = false) {
  const cfg = settings.get();
  appState.lastInferenceAt = callNow;
  // Pipeline time is the frame's capture time when the browser reports it, so filter dt,
  // rep timing and latency all refer to when the movement happened.
  const frame = selectFrameTime(callNow, metadata, appState.lastFrameTime);
  appState.lastFrameTime = frame.timeMs;
  const now = frame.timeMs;
  const context = { ...frame, streamEpoch: appState.sessionToken, frameId: ++appState.frameId,
    width: video.videoWidth, height: video.videoHeight, receivedAt: callNow };
  if (duplicate) context.issue = 'invalid-time';

  const tStart = perf.startInference();
  try {
    const rawResult = runner.detectForVideo(video, now);
    if (performance.now() - now > MAX_MEASUREMENT_GAP_MS) context.issue = 'stale-frame';
    perf.endInference(tStart);
    perf.recordPipelineLatency('landmarks', performance.now() - now, frame.clock);

    const metrics = perf.getMetrics();
    appState.uiDue = callNow - appState.lastUiAt >= UI_INTERVAL_MS;
    if (appState.uiDue) {
      appState.lastUiAt = callNow;
      nodes.inferenceFps.textContent = String(metrics.inferenceFps);
      nodes.latencyDisplay.textContent = `${Math.round(metrics.lastLatencyMs)}ms`;
      if (nodes.e2eLatency && metrics.captureToOverlayP50 !== null) {
        nodes.e2eLatency.textContent = `${Math.round(metrics.captureToOverlayP50)}ms`;
        nodes.e2eLatency.title = `Camera → overlay p50 ${metrics.captureToOverlayP50} ms, p95 ${metrics.captureToOverlayP95} ms; ` +
          `camera → landmarks p50 ${metrics.captureToLandmarksP50} ms (clock: ${metrics.latencyClock}). ` +
          'Excludes sensor exposure and display scan-out.';
      }
      if (nodes.renderFps) nodes.renderFps.textContent = String(metrics.renderFps);
      if (nodes.droppedFrames) nodes.droppedFrames.textContent = String(metrics.droppedFrames);
    }

    // Adaptive Performance Check
    adaptive.autoFallbackEnabled = cfg.tracking.autoFallback;
    // Don't let evaluate() consume its one-shot fallback while this session's switch is loading.
    if (appState.fallbackSessionToken !== appState.sessionToken) {
      const adaptEval = adaptive.evaluate(metrics);
      if (adaptEval.shouldFallback) {
        switchToFallbackModel(adaptEval.reason, adaptEval.nextModel);
      }
    }

    const activeExerciseId = cfg.exercise.activeExercise || 'squat';
    const threshold = cfg.tracking.confidenceThreshold;
    const observedImage = rawResult.landmarks?.map(p => imageLandmarkIssue(p, threshold) ? null : p) ?? null;
    const quality = trackingStatus(observedImage, threshold, activeExerciseId);
    const interrupted = measurementGate.timingIssue(context) || quality === 'lost' || !context.width || !context.height;
    if (interrupted) resetMeasurementFilters();

    // A point held by the image filter can still be drawn, but cannot be measured.
    filter.setVisibilityThreshold(threshold);
    const smoothedLandmarks = interrupted ? null : filter.filter(observedImage, now);
    const bounds = subjectBounds(smoothedLandmarks, threshold);
    runner.setSubjectExtent(bounds ? bounds.bottom - bounds.top : null);
    updateAutoFrame(bounds, now, video);

    // 3D world landmarks: temporal smoothing (depth is the noisiest axis), then
    // the bone-length constraint.
    worldFilter.setVisibilityThreshold(threshold);
    const observedWorld = interrupted ? null : observedWorldLandmarks(rawResult.worldLandmarks,
      observedImage?.map((p, i) => smoothedLandmarks?.[i]?.wasOutlier ? null : p), threshold);
    let constrainedWorldLandmarks = null;
    if (observedWorld?.some(Boolean)) {
      constrainedWorldLandmarks = kinematicFilter.filter(worldFilter.filter(observedWorld, now), now);
    } else {
      worldFilter.reset();
      kinematicFilter.reset();
      rawKinematicFilter.reset();
    }
    const view = viewEstimator.update(observedWorld, now);

    const tilt = deviceLevel.tilt();
    appState.lastTilt = tilt;
    const recommendedView = appState.activeExerciseInstance?.recommendedCamera;
    const profile = appState.setupProfile;
    const previousFrame = appState.lastMeasurement?.context;
    if (previousFrame?.width && previousFrame?.height && context.width && context.height &&
        (previousFrame.width !== context.width || previousFrame.height !== context.height)) resetCameraSetup();
    const confirmation = profile && nodes.setupConfirm.checked ? { view: profile.view, side: nodes.setupSide.value } : null;
    const framing = defaultFramingAssistant.evaluate(observedImage, activeExerciseId, {
      // Supported setups have one guidance panel. Legacy counter/view gating is unchanged.
      yawDeg: profile ? null : view.yawDeg,
      recommendedView,
      tilt: cfg.tracking.levelGuidance ? tilt : null,
      setupGuidance: cfg.tracking.levelGuidance && !profile,
      aspect: video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 1,
      width: context.width, height: context.height, orientation: view.setupView, confirmation, threshold,
      sourceLandmarks: profile ? rawResult.landmarks?.map((p, i) =>
        observedImage?.[i] && smoothedLandmarks?.[i]?.wasOutlier ? null : p) ?? null : null,
    });
    if (!interrupted && SETUP_RECHECK.has(framing.readiness.reason)) nodes.setupConfirm.checked = false;
    appState.lastFraming = framing;

    // Select on intrinsic source coordinates. Preview transforms are render-only.
    const mode = cfg.tracking.angleDimension;
    const measurement = measurementGate.update({ context, landmarks: smoothedLandmarks, observedLandmarks: rawResult.landmarks,
      worldLandmarks: constrainedWorldLandmarks, observedWorld, quality, framing, view, recommendedView, mode, threshold, exerciseId: activeExerciseId });
    const use3DSegments = mode === '3d' || (mode === 'auto' && view.sagittal2DWeight < 0.5);

    // Supply target pose to 60/120 FPS interpolator (null clears it when the person leaves frame)
    interpolator.setTarget(smoothedLandmarks, now);
    appState.pendingOverlay = smoothedLandmarks ? { timeMs: now, clock: frame.clock } : null;

    const rawAngles = recorder.isRecording && !measurement.reason
      ? rawJointAngles({ landmarks: observedImage, worldLandmarks: observedWorld }, video, cfg, view, now) : null;
    publishMeasurement(measurement, quality, use3DSegments, rawAngles);
  } catch (error) {
    console.error('Pose inference failed:', error);
    stopCamera();
    announce('Inference stopped due to an error. Select Full model and restart.', true);
  }
}

function switchToFallbackModel(reason, nextModel = 'full') {
  const token = appState.sessionToken;
  if (appState.fallbackSessionToken === token) return;
  appState.fallbackSessionToken = token;
  const label = nextModel.charAt(0).toUpperCase() + nextModel.slice(1);
  announce(`Performance notice: ${reason} Switching to ${label} model for responsiveness.`);
  // The current landmarker keeps running until the faster model is ready, then is replaced.
  runner.initialize(nextModel, () => {})
    .then(result => {
      // The runner discards a stale load itself; also ignore results from an older camera session.
      if (result?.stale || token !== appState.sessionToken) return;
      adaptive.setCurrentModel(runner.activeModel);
      perf.resetInferenceStats(); // measure the new model on its own samples
      // An Auto preference stays Auto; the HUD shows the model actually running.
      const saved = modelPreferenceAfterFallback(settings.get().tracking.model, runner.activeModel);
      settings.update({ tracking: { model: saved } });
      nodes.modelChoice.value = saved;
      nodes.modelName.textContent = runner.activeModel.toUpperCase();
      announce(`Switched to ${runner.activeModel.toUpperCase()} model for responsiveness.`);
    })
    .catch(error => {
      console.warn('Fallback model initialization failed:', error);
    })
    .finally(() => {
      if (appState.fallbackSessionToken === token) appState.fallbackSessionToken = null;
    });
}

// Camera Lifecycle
function syncRecordingControls() {
  nodes.recordBtn.disabled = !appState.active || Boolean(appState.stoppingRecording) || appState.deletingSessions;
  nodes.includeVideo.disabled = nodes.recordBtn.disabled || recorder.isRecording;
}

function setLiveUI(isLive) {
  const focused = document.activeElement;
  nodes.startBtn.disabled = isLive || appState.starting;
  nodes.stopBtn.disabled = !isLive && !appState.starting;
  // Keep a usable camera control focused when its counterpart is disabled.
  if (focused === nodes.startBtn && nodes.startBtn.disabled) nodes.stopBtn.focus();
  if (focused === nodes.stopBtn && nodes.stopBtn.disabled) nodes.startBtn.focus();
  nodes.flipBtn.disabled = !isLive;
  syncRecordingControls();
  nodes.modelChoice.disabled = isLive || appState.starting;
  nodes.captureLabel.classList.toggle('is-live', isLive);
  nodes.captureLabel.lastElementChild.textContent = isLive ? 'LIVE' : (appState.starting ? 'STARTING' : 'OFFLINE');
  nodes.empty.hidden = isLive;
}

function clearMetricsUI() {
  for (const { row, value, space } of angleRows.values()) {
    value.textContent = '—';
    value.classList.add('unavailable');
    space.textContent = '';
    row.classList.remove('is-uncertain');
    row.title = '';
  }
  nodes.inferenceFps.textContent = '--';
  nodes.latencyDisplay.textContent = '--ms';
  updateTrackingHUD('waiting');
}

function stopCamera() {
  appState.sessionToken++;
  appState.active = false;
  nodes.includeVideo.checked = false;
  appState.starting = false;
  appState.streamEvents?.abort();
  appState.streamEvents = null;
  window.cancelAnimationFrame(appState.raf);
  appState.raf = 0;
  if (appState.vfcHandle && typeof nodes.video.cancelVideoFrameCallback === 'function') {
    nodes.video.cancelVideoFrameCallback(appState.vfcHandle);
  }
  appState.vfcHandle = 0;
  appState.useVideoFrameCallback = false;
  appState.lastPresentedFrames = null;
  appState.pendingOverlay = null;

  // Report a rep that was still settling when the camera stopped.
  const pendingRep = repTracker.flush();
  if (pendingRep) renderRepLog(pendingRep);
  if (recorder.isRecording) {
    stopRecording();
  }

  for (const track of appState.stream?.getTracks() ?? []) {
    track.stop();
  }
  appState.stream = null;
  appState.cameraFacing = null;

  nodes.followLayer.style.transform = '';
  lastSubjectAt = -Infinity;
  nodes.video.pause();
  nodes.video.srcObject = null;
  runner.close();
  resetMeasurementFilters();
  measurementGate.reset();
  runner.setSubjectExtent(null);
  perf.reset();
  adaptive.reset();
  appState.lastMeasurement = null;
  clearLiveGraph();
  appState.frameId = 0;
  appState.lastFraming = null;
  appState.lastTilt = null;
  deviceLevel.stop();
  appState.lastVideoTime = -1;
  appState.lastInferenceAt = -Infinity;
  appState.fallbackSessionToken = null;

  clearMetricsUI();
  setLiveUI(false);
  resetCameraSetup(true);
}

async function startCamera() {
  if (appState.starting || appState.active) return;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    announce('Camera access requires HTTPS or localhost and a supported browser.', true);
    return;
  }

  // Create/resume the AudioContext inside the click gesture; browsers (notably iOS
  // Safari) keep contexts created later from the render loop suspended.
  if (settings.get().exercise.audioCues) audio.ensureContext();
  // iOS only grants motion sensors from a user gesture, so ask before the first await.
  if (settings.get().tracking.levelGuidance || settings.get().tracking.tiltCorrection) deviceLevel.start();

  appState.starting = true;
  const currentToken = ++appState.sessionToken;
  setLiveUI(false);
  announce('Requesting camera permission…');

  const cfg = settings.get();
  const resolutionMap = {
    '480p': { width: { ideal: 640 }, height: { ideal: 480 } },
    '720p': { width: { ideal: 1280 }, height: { ideal: 720 } },
    '1080p': { width: { ideal: 1920 }, height: { ideal: 1080 } },
  };
  const res = resolutionMap[cfg.camera.resolution] || resolutionMap['720p'];

  let loadingModel = false;
  try {
    const constraints = {
      audio: false,
      video: {
        facingMode: { ideal: cfg.camera.facingMode },
        ...res,
        frameRate: { ideal: 30, max: 60 },
      },
    };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    if (appState.sessionToken !== currentToken) {
      stream.getTracks().forEach(t => t.stop());
      return;
    }

    appState.stream = stream;
    appState.streamEvents = new AbortController();
    const onCameraEnded = () => {
      if (currentToken !== appState.sessionToken) return;
      stopCamera();
      announce('Camera disconnected. Reconnect it or enable camera access, then select Start Camera.', true);
    };
    for (const track of stream.getVideoTracks()) {
      track.addEventListener('ended', onCameraEnded, { signal: appState.streamEvents.signal });
    }
    nodes.video.srcObject = stream;
    appState.cameraFacing = stream.getVideoTracks()[0]?.getSettings?.().facingMode || cfg.camera.facingMode;
    syncPreviewMirror(settings.get());

    await nodes.video.play();
    if (appState.sessionToken !== currentToken) return;

    syncPreviewSize();

    filter.setPreset(cfg.tracking.smoothing);
    filter.setVisibilityThreshold(cfg.tracking.confidenceThreshold);
    loadingModel = true;
    await runner.initialize(resolveModelChoice(cfg.tracking.model, { mobile: isLikelyMobile() }), statusStr => announce(statusStr));
    if (appState.sessionToken !== currentToken) return;
    loadingModel = false;
    // initialize() may itself fall back from Heavy to Full if Heavy fails to load.
    adaptive.setCurrentModel(runner.activeModel);
    adaptive.autoFallbackEnabled = cfg.tracking.autoFallback;

    nodes.modelName.textContent = runner.activeModel.toUpperCase();
    appState.starting = false;
    appState.active = true;
    setLiveUI(true);

    switchExercise(cfg.exercise.activeExercise);
    appState.useVideoFrameCallback = supportsVideoFrameCallback(nodes.video);
    if (appState.useVideoFrameCallback) {
      const token = appState.sessionToken;
      appState.frameSampler = new FrameSampler(appState.FRAME_INTERVAL_MS);
      appState.vfcHandle = nodes.video.requestVideoFrameCallback((_, m) => onVideoFrame(token, m));
    }
    frameLoop();
  } catch (error) {
    if (currentToken !== appState.sessionToken) return;
    console.error('Camera startup failed:', error);
    stopCamera();
    if (loadingModel) {
      announce('Pose model could not load. Check your network connection or choose a different model, then select Start Camera.', true);
      return;
    }
    const name = error?.name;
    announce(
      name === 'NotAllowedError' || name === 'PermissionDeniedError'
        ? 'Camera permission denied. Enable camera access in browser settings and retry.'
        : name === 'NotFoundError'
          ? 'No camera found on this device.'
          : 'Unable to start. Verify camera connection, network access for model, then retry.',
      true
    );
  }
}

// Recording & Sessions
/** Recorded frames re-smoothed offline for results and exports (cached per session). */
const analysisCache = new WeakMap();
function analysisFrames(session) {
  if (!session?.frames) return [];
  if (!analysisCache.has(session)) analysisCache.set(session, offlineSessionFrames(session.frames).frames);
  return analysisCache.get(session);
}

/**
 * Joint angles from unfiltered landmarks (same 2D/3D/view blend as the live angles,
 * no temporal smoothing), recorded so the session can be re-analysed with a
 * zero-phase filter that has no lag.
 */
function rawJointAngles(rawResult, video, cfg, view, now) {
  if (!rawResult?.landmarks) return null;
  const mode = cfg.tracking.angleDimension;
  return computeFrameAngles({
    landmarks: rawResult.landmarks,
    worldLandmarks: mode !== '2d' && rawResult.worldLandmarks
      ? rawKinematicFilter.filter(rawResult.worldLandmarks, now) : null,
    width: video.videoWidth,
    height: video.videoHeight,
    threshold: cfg.tracking.confidenceThreshold,
    mode,
    view,
    includeSources: false,
  }).angles;
}

function startRecording() {
  // Wait for the previous recording to finish saving; otherwise its pending stop
  // would swallow the stop request for the new recording.
  if (!appState.active || appState.stoppingRecording || appState.deletingSessions || recorder.isRecording) return;
  rawKinematicFilter.reset();
  const cfg = settings.get();
  const includeVideo = nodes.includeVideo.checked;
  nodes.includeVideo.checked = false; // a new opt-in is required for the next recording
  appState.videoRequested = includeVideo;
  recorder.start({ exerciseId: cfg.exercise.activeExercise, mediaStream: appState.stream, includeVideo });
  syncRecordingControls();
  nodes.recordBtn.classList.add('is-recording');
  nodes.recordBtn.querySelector('span:last-child').textContent = 'Stop REC';
  nodes.recordingKind.textContent = recorder.isRecordingVideo ? 'REC · VIDEO + TELEMETRY' : 'REC · TELEMETRY';
  nodes.recIndicator.hidden = false;

  appState.recStartTime = performance.now();
  nodes.recTimer.textContent = '00:00';
  appState.recTimerInterval = setInterval(() => {
    const elapsedSec = Math.floor((performance.now() - appState.recStartTime) / 1000);
    const m = String(Math.floor(elapsedSec / 60)).padStart(2, '0');
    const s = String(elapsedSec % 60).padStart(2, '0');
    nodes.recTimer.textContent = `${m}:${s}`;
  }, 500);

  announce(recorder.isRecordingVideo ? 'Recording telemetry and camera video locally (no audio).'
    : includeVideo ? 'Camera video is not available. Recording telemetry only.'
      : 'Recording telemetry only. No camera video.');
}

function stopRecording() {
  if (appState.stoppingRecording) return appState.stoppingRecording;
  appState.stoppingRecording = finishRecording(appState.videoRequested).finally(() => {
    appState.stoppingRecording = null;
    syncRecordingControls();
  });
  syncRecordingControls();
  return appState.stoppingRecording;
}

async function finishRecording(videoRequested) {
  clearInterval(appState.recTimerInterval);
  nodes.recIndicator.hidden = true;
  nodes.recordBtn.classList.remove('is-recording');
  nodes.recordBtn.querySelector('span:last-child').textContent = 'Record session';

  const sessionData = await recorder.stop();
  if (!sessionData || sessionData.frameCount === 0) {
    announce('Recording stopped. No frames were captured, so nothing was saved.');
    return;
  }

  const { videoBlob, ...telemetry } = sessionData;
  const videoSaved = Boolean(videoBlob && await videoStore.saveVideo(telemetry.id, videoBlob));
  telemetry.hasVideo = videoSaved;
  telemetry.videoMimeType = videoSaved ? videoBlob.type : null;
  const evicted = [];
  let saved = false;
  try {
    saved = storage.saveSession(telemetry, { onEvict: id => evicted.push(id), compact: stripRawAngles });
  } catch {
    // Storage can be restricted as well as full.
  }
  if (!saved) {
    const cleanupFailed = videoSaved && !(await videoStore.deleteVideo(telemetry.id));
    announce(cleanupFailed
      ? 'Session could not be saved, and its video could not be removed. Use Settings → Privacy to delete all sessions and videos.'
      : 'Session could not be saved. Check browser storage access or free space and try a shorter recording.', true);
    return;
  }
  if (evicted.length) forgetSessionReferences(new Set(evicted));
  const evictedVideosRemoved = (await Promise.all(evicted.map(id => videoStore.deleteVideo(id)))).every(Boolean);
  await loadSessionForPlayback(telemetry.id);
  const outcome = videoSaved ? `Telemetry and camera video saved (${videoBlob.type || 'format not reported'}, no audio).`
    : videoRequested ? 'Telemetry saved. Camera video could not be saved. Check browser video support or storage and try again.'
      : 'Telemetry saved. No camera video recorded.';
  announce(evictedVideosRemoved ? outcome : `${outcome} Some older videos could not be removed. Retry under Settings → Privacy.`,
    (videoRequested && !videoSaved) || !evictedVideosRemoved);
}

function fillSelect(select, items, placeholder = null) {
  select.replaceChildren();
  if (placeholder !== null) select.append(new Option(placeholder, ''));
  for (const [value, label] of items) select.append(new Option(label, value));
}

function updateSessionsList() {
  const index = storage.getIndex();
  nodes.sessionCountBadge.textContent = String(index.length);
  nodes.savedSessionsList.innerHTML = '';

  if (nodes.sessionSelectTop) {
    const curId = appState.currentSessionViewing?.id || '';
    fillSelect(nodes.sessionSelectTop, index.map(item => [
      item.id,
      `${String(item.exerciseId).toUpperCase()} · ${item.recordedAt ? new Date(item.recordedAt).toLocaleTimeString() : item.id} (${item.finalReps} reps)`,
    ]), '-- Choose a session --');
    if (curId && index.some(item => item.id === curId)) {
      nodes.sessionSelectTop.value = curId;
    }
  }

  for (const selId of ['compare-a', 'compare-b']) {
    const sel = document.getElementById(selId);
    if (sel) {
      const prev = sel.value;
      fillSelect(sel, index.map(item => [
        item.id,
        `${String(item.exerciseId).toUpperCase()} · ${item.recordedAt ? new Date(item.recordedAt).toLocaleString() : item.id}`,
      ]), 'Choose a session');
      if (index.some(item => item.id === prev)) sel.value = prev;
    }
  }

  if (index.length === 0) {
    nodes.savedSessionsList.innerHTML = '<div style="color: #6d7d93; font-size: 11px; padding: 10px;">No saved sessions yet. Select Record session to save movement telemetry.</div>';
    return;
  }

  for (const item of index) {
    const div = document.createElement('div');
    div.className = `session-item ${appState.currentSessionViewing?.id === item.id ? 'active' : ''}`;
    const info = document.createElement('div');
    info.className = 'session-info';

    const title = document.createElement('span');
    title.className = 'session-title';
    title.textContent = `${String(item.exerciseId).toUpperCase()} (${item.finalReps} reps)`;

    const meta = document.createElement('span');
    meta.className = 'session-meta';
    const durSec = (item.durationMs / 1000).toFixed(1);
    const label = `${durSec}s · ${item.frameCount} frames · Telemetry`;
    meta.textContent = item.hasVideo ? `${label} · Checking video…` : `${label} only`;
    if (item.hasVideo) {
      // The index describes what was saved; a later partial delete or browser
      // eviction can remove the blob independently.
      void videoStore.hasVideo(item.id).then(available => {
        meta.textContent = `${label} · ${available ? 'Video saved' : 'Video unavailable'}`;
      });
    }

    info.append(title, meta);

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'btn btn-ghost';
    btn.textContent = 'Load & Inspect';
    btn.addEventListener('click', () => loadSessionForPlayback(item.id));

    div.append(info, btn);
    nodes.savedSessionsList.append(div);
  }
}

function releaseReplayVideo() {
  const src = nodes.replayVideo.getAttribute('src');
  if (src && src.startsWith('blob:')) URL.revokeObjectURL(src);
  nodes.replayVideo.onloadedmetadata = null;
  // Assigning '' would resolve to the page URL and make the video element fetch it.
  nodes.replayVideo.removeAttribute('src');
  nodes.replayVideo.load();
}

function resetReplayView(title) {
  appState.currentSessionViewing = null;
  renderSessionSummary(null);
  player.stop();
  player.detachVideoElement();
  player.loadSession(null);
  releaseReplayVideo();
  nodes.replayVideo.hidden = true;
  nodes.replayNoVideo.hidden = false;
  nodes.timelineScrubber.max = '0';
  nodes.timelineScrubber.value = '0';
  nodes.timelineTime.textContent = '00:00.0 / 00:00.0';
  replayOverlay.clear();
  nodes.activeSessionTitle.textContent = title;
  if (nodes.workoutResultsCard) {
    nodes.resExerciseTag.textContent = 'SESSION RESULTS';
    nodes.resRepCount.textContent = '--';
    nodes.resDuration.textContent = '--:--';
    nodes.resPeakAngle.textContent = '--°';
    appState.resultsPeak = null;
    nodes.resSymmetry.textContent = '--';
    nodes.resTimestamp.textContent = 'No session selected';
    if (nodes.resAvgRom) {
      nodes.resAvgRom.textContent = '--';
      nodes.resTempo.textContent = '--';
      nodes.resTempoLabel.textContent = 'TEMPO';
      nodes.resQuality.textContent = '--';
    }
  }
  chart.render({ frames: [] });
  if (!appState.active) renderReplayTelemetry({ angles: {}, landmarks: null });
  syncSessionControls();
  updateSessionsList();
}

function syncSessionControls() {
  const disabled = !appState.currentSessionViewing || appState.deletingSessions;
  const controls = [nodes.deleteSessionBtn, nodes.exportJsonBtn, nodes.exportCsvBtn, nodes.exportRepsBtn,
    nodes.setGhostBtn, nodes.playPauseBtn, nodes.stepBackBtn, nodes.stepFwdBtn, nodes.timelineScrubber];
  for (const control of controls) {
    if (control) control.disabled = disabled;
  }
  nodes.clearAllSessionsBtn.disabled = appState.deletingSessions;
}

function forgetSessionReferences(ids = null) {
  if (!ids || ids.has(appState.ghostSessionId)) {
    overlay.setGhostPose(null);
    appState.ghostSessionId = null;
  }
  comparisonView?.clear();
  if (!ids || ids.has(appState.currentSessionViewing?.id)) resetReplayView('No session selected.');
  else updateSessionsList();
}

function renderRepResults(reps, profile) {
  if (!nodes.resAvgRom) return;
  const s = summarizeSession(reps);
  const [p1, p2] = profile?.phases ?? ['phase 1', 'phase 2'];
  nodes.resTempoLabel.textContent = `TEMPO (${p1.toUpperCase()} / ${p2.toUpperCase()})`;
  if (!s.total) {
    nodes.resAvgRom.textContent = '—';
    nodes.resTempo.textContent = '—';
    nodes.resQuality.textContent = profile ? '0 reps' : 'n/a';
    return;
  }
  nodes.resAvgRom.textContent = s.avgRomDeg !== null
    ? `${Math.round(s.avgRomDeg)}°${s.romCvPct !== null ? ` ±${Math.round(s.romCvPct)}%` : ''}`
    : '—';
  nodes.resTempo.textContent = s.avgPhase1Ms !== null
    ? `${fmtSec(s.avgPhase1Ms)} / ${fmtSec(s.avgPhase2Ms)}${s.repsPerMin !== null ? ` · ${Math.round(s.repsPerMin)}/min` : ''}`
    : '—';
  nodes.resQuality.textContent = `${s.reliable}/${s.total}`;
}

const summaryViewLabels = { side: 'Side view', front: 'Front view', oblique: 'Oblique view', mixed: 'Mixed views' };
const summaryLimitLabels = {
  empty: 'No frames were recorded.',
  'mixed-exercises': 'The movement mode changed during recording. Rep counts, timing, and ROM cannot be assigned to one movement.',
  'stance-teaching-only': 'Live single-leg stance timing is unavailable. The camera-free stance lesson uses authored observations.',
  'no-rep-profile': 'There is no repetition analysis for this movement mode.',
  'no-provenance': 'This recording does not contain the view and measurement checks needed to qualify observations.',
  'time-gap': 'Some frame times were missing, repeated, out of order, or too far apart. Timing does not bridge those gaps.',
  'frame-gaps': 'Some recorded frames did not have a usable view, angle, or tracking confidence for this movement.',
  'invalid-counter': 'The recorded counter was incomplete or invalid.',
  'unmeasured-reps': 'At least one counter step was left without a complete observation. It is not included in timing or ROM.',
};

function renderSessionSummary(result) {
  const section = el('session-summary');
  section.hidden = result === null;
  el('session-summary-limits').open = false;
  el('legacy-replay-metrics').open = false;
  const unavailable = 'Unavailable';
  const { movement, view, coverage, observedReps, counterSteps, meanDurationMs, meanRomDeg, limits } = result ?? {};
  const steps = counterSteps === 1 ? 'recorded counter step' : 'recorded counter steps';
  const reps = observedReps === 0 ? '0 new repetitions observed.'
    : observedReps != null ? `${observedReps} of ${counterSteps} ${steps} had a complete observation.`
      : `${unavailable}${counterSteps > 0 ? ` — no complete observation for ${counterSteps} ${steps}.` : ''}`;
  const values = {
    movement: movement ?? unavailable,
    view: view?.observed ? `${summaryViewLabels[view.kind]} · ${view.observed} of ${view.total} recorded frames with a view estimate` : 'View unknown',
    coverage: coverage ? `${coverage.joint} · ${coverage.usable} of ${coverage.total} recorded frames usable` : unavailable,
    reps,
    time: meanDurationMs != null ? `${(meanDurationMs / 1000).toFixed(3)} s` : unavailable,
    rom: meanRomDeg != null ? `${meanRomDeg.toFixed(1)}° (${coverage.joint.toLowerCase()} angle excursion)` : unavailable,
  };
  for (const [field, value] of Object.entries(values)) el(`summary-${field}`).textContent = result ? value : '';
  const notes = el('summary-limit-items');
  notes.hidden = !limits?.length;
  notes.replaceChildren(...(limits ?? []).map(key => {
    const item = document.createElement('li');
    item.textContent = summaryLimitLabels[key];
    return item;
  }));
}

async function loadSessionForPlayback(sessionId) {
  if (appState.deletingSessions) return;
  const fullSession = storage.getSession(sessionId);
  if (!fullSession) return;

  appState.currentSessionViewing = fullSession;
  player.detachVideoElement();
  releaseReplayVideo();
  nodes.replayVideo.hidden = true;
  nodes.replayNoVideo.hidden = true;
  player.loadSession(fullSession);
  syncSessionControls();
  nodes.activeSessionTitle.textContent = `${fullSession.exerciseId.toUpperCase()} · ${fullSession.frameCount} frames`;
  nodes.timelineScrubber.max = String(Math.max(0, fullSession.frameCount - 1));
  nodes.timelineScrubber.value = '0';

  if (nodes.sessionSelectTop) {
    nodes.sessionSelectTop.value = sessionId;
  }

  const analyzed = analysisFrames(fullSession);
  const reps = analyzeReps(analyzed, fullSession.exerciseId);
  renderSessionSummary(summarizeObservation(fullSession, { analysis: { frames: analyzed, reps } }));

  // Populate Workout Results Summary Card
  if (nodes.workoutResultsCard) {
    nodes.resExerciseTag.textContent = `${fullSession.exerciseId.toUpperCase()} SESSION RESULTS`;
    nodes.resTimestamp.textContent = fullSession.recordedAt ? new Date(fullSession.recordedAt).toLocaleString() : 'Recorded session';
    nodes.resRepCount.textContent = String(fullSession.finalReps ?? 0).padStart(2, '0');
    const durSec = (fullSession.durationMs / 1000).toFixed(1);
    const m = Math.floor(fullSession.durationMs / 60000);
    const s = Math.floor((fullSession.durationMs % 60000) / 1000);
    nodes.resDuration.textContent = `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')} (${durSec}s)`;

    // Calculate peak depth / angle from frames
    let peakDeg = null;
    let symSum = 0;
    let symCount = 0;
    for (const f of analyzed) {
      const a = f.angles || {};
      const knee = [a.leftKnee, a.rightKnee].filter(Number.isFinite);
      const shoulder = [a.leftShoulder, a.rightShoulder].filter(Number.isFinite);
      const exerciseKey = normalizeExerciseId(fullSession.exerciseId);
      if (KNEE_EXERCISES.has(exerciseKey)) {
        if (knee.length) {
          const minKnee = Math.min(...knee);
          if (peakDeg === null || minKnee < peakDeg) peakDeg = minKnee;
        }
      } else if (SHOULDER_EXERCISES.has(exerciseKey) && shoulder.length) {
        const maxArm = Math.max(...shoulder);
        if (peakDeg === null || maxArm > peakDeg) peakDeg = maxArm;
      }
      if (Number.isFinite(a.leftKnee) && Number.isFinite(a.rightKnee)) {
        symSum += Math.abs(a.leftKnee - a.rightKnee);
        symCount++;
      }
    }
    const repProfile = profileFor(fullSession.exerciseId);
    const reliableReps = reps.filter(r => r.quality === 'ok');
    // Peak from reliable reps where the rep extreme is the "peak" (squat/lunge depth,
    // shoulder elevation); per-frame minima can come from an occluded limb.
    if (repProfile && normalizeExerciseId(fullSession.exerciseId) !== 'sit_to_stand') {
      // No reliable rep means no trustworthy peak: show "—" rather than an ungated
      // frame minimum that may come from an occluded limb.
      const extremes = reliableReps.map(r => r.extremeAngle);
      peakDeg = extremes.length ? (repProfile.direction === 'min' ? Math.min(...extremes) : Math.max(...extremes)) : null;
    }
    const peakJoint = repProfile?.joint ?? (/shoulder/.test(normalizeExerciseId(fullSession.exerciseId)) ? 'Shoulder' : 'Knee');
    appState.resultsPeak = { joint: peakJoint, deg: peakDeg };
    nodes.resPeakAngle.textContent = peakDeg !== null ? formatAngle(peakJoint, peakDeg) : '—';
    // A counter reset mid-recording starts a new set; show reps across all sets.
    if (repProfile) nodes.resRepCount.textContent = String(countedReps(fullSession.frames)).padStart(2, '0');
    renderRepResults(reps, repProfile);
    if (symCount > 0) {
      const avgSym = Math.round((symSum / symCount) * 10) / 10;
      nodes.resSymmetry.textContent = `${avgSym}°`;
    } else {
      nodes.resSymmetry.textContent = 'Unavailable';
    }
  }

  // Load video if present in videoStore
  const videoBlob = fullSession.hasVideo ? await videoStore.getVideo(sessionId) : null;
  if (appState.deletingSessions || appState.currentSessionViewing !== fullSession) return;
  if (videoBlob) {
    nodes.replayVideo.src = URL.createObjectURL(videoBlob);
    nodes.replayVideo.hidden = false;
    nodes.replayNoVideo.hidden = true;
    nodes.replayVideo.onloadedmetadata = () => {
      nodes.replayCanvas.width = nodes.replayVideo.videoWidth || 640;
      nodes.replayCanvas.height = nodes.replayVideo.videoHeight || 480;
    };
    player.attachVideoElement(nodes.replayVideo);
  } else {
    // Telemetry-only session: the player must drive playback from its own clock.
    player.detachVideoElement();
    nodes.replayVideo.hidden = true;
    nodes.replayNoVideo.hidden = false;
  }

  chart.render({
    frames: fullSession.frames,
    jointKey: nodes.chartJointSelect.value,
    currentFrameIdx: 0,
  });

  updateSessionsList();
  nodes.analyticsDrawer.hidden = false;
  nodes.analyticsDrawer.scrollIntoView({ behavior: 'smooth' });
}

// Timeline Player subscription
player.subscribe((frame, isPlaying) => {
  nodes.playPauseBtn.textContent = isPlaying ? '⏸ Pause' : '▶ Play';
  if (!frame) return;

  nodes.timelineScrubber.value = String(frame.index);
  const curSec = (frame.timeMs / 1000).toFixed(1);
  const totSec = (appState.currentSessionViewing?.durationMs / 1000 || 0).toFixed(1);
  nodes.timelineTime.textContent = `${curSec}s / ${totSec}s [f:${frame.index}]`;

  const cfg = settings.get();

  // Render on replay canvas overlay
  replayOverlay.render({
    landmarks: frame.landmarks,
    angles: frame.angles,
    timestampMs: frame.timeMs,
  }, {
    showSkeleton: cfg.overlays.showSkeleton,
    showJointMarkers: cfg.overlays.showJointMarkers,
    showDegreeLabels: cfg.overlays.showDegreeLabels,
    showAngleArcs: cfg.overlays.showAngleArcs,
    mirrored: false,
  });

  // Playback can finish loading after Stop. It must never repaint the camera canvas.
  if (!appState.active) renderReplayTelemetry(frame);

  // Update chart scrubber line
  if (appState.currentSessionViewing) {
    chart.render({
      frames: appState.currentSessionViewing.frames,
      jointKey: nodes.chartJointSelect.value,
      currentFrameIdx: frame.index,
    });
  }
});

// UI Event Listeners
nodes.startBtn.addEventListener('click', startCamera);
nodes.liveJoint.addEventListener('change', () => renderLiveGraph());
nodes.video.addEventListener('resize', () => {
  if (appState.active || appState.starting) syncPreviewSize();
});
if (typeof ResizeObserver === 'function') {
  const observer = new ResizeObserver(() => {
    updatePreviewScale();
    renderLiveGraph();
  });
  observer.observe(nodes.stage);
  observer.observe(nodes.liveGraph);
}
nodes.setupSide.addEventListener('change', () => resetCameraSetup());
nodes.setupConfirm.addEventListener('change', () => {
  measurementGate.resetSetup();
  renderCameraSetup();
});
nodes.stopBtn.addEventListener('click', () => {
  stopCamera();
  announce(appState.stoppingRecording ? 'Camera stopped. Finishing the recording…' : 'Camera stopped.');
});
nodes.flipBtn.addEventListener('click', () => {
  const cfg = settings.get();
  const nextMode = cfg.camera.facingMode === 'environment' ? 'user' : 'environment';
  settings.update({ camera: { facingMode: nextMode } });
  stopCamera();
  startCamera();
});

nodes.recordBtn.addEventListener('click', () => {
  if (recorder.isRecording) {
    stopRecording();
  } else {
    startRecording();
  }
});

nodes.resetReps.addEventListener('click', () => {
  if (appState.activeExerciseInstance) {
    const stance = appState.activeExerciseInstance.id === 'single_leg_balance';
    appState.exerciseState = appState.activeExerciseInstance.createState();
    resetRepLog(repTracker.exerciseId);
    nodes.repCount.textContent = stance ? '—' : '00';
    nodes.feedback.textContent = appState.activeExerciseInstance.getFeedback(appState.exerciseState);
    renderDynamicTelemetry(appState.activeExerciseInstance.getTelemetry(appState.exerciseState));
    announce(stance ? 'Live stance timing is unavailable.' : 'Repetition counter reset.');
  }
});

const baselineBtn = document.getElementById('capture-baseline-btn');
if (baselineBtn) {
  baselineBtn.addEventListener('click', () => {
    const a = appState.lastMeasurement?.angles ?? {};
    const knees = [a.leftKnee, a.rightKnee].filter(Number.isFinite);
    const hips = [a.leftHip, a.rightHip].filter(Number.isFinite);
    const label = document.getElementById('baseline-status');
    if (!knees.length || !hips.length) {
      if (label) label.textContent = 'No valid standing angles yet - start the camera and stand in frame.';
      return;
    }
    const baseline = {
      standingKneeDeg: Math.round((knees.reduce((s, v) => s + v, 0) / knees.length) * 10) / 10,
      standingHipDeg: Math.round((hips.reduce((s, v) => s + v, 0) / hips.length) * 10) / 10,
    };
    settings.update({ exercise: { baseline } });
    if (label) label.textContent = `Baseline saved: knee ${baseline.standingKneeDeg}°, hip ${baseline.standingHipDeg}°.`;
    announce('Standing baseline saved.');
  });
}

// Experimental fixture inspection; never activate it by default or on a hosted build.
const alignedCompare = ['localhost', '127.0.0.1', '[::1]'].includes(globalThis.location?.hostname) &&
  new URLSearchParams(globalThis.location.search).get('PT_ALIGNED_COMPARE') === '1';
const comparisonView = alignedCompare ? new SessionComparisonView(el('session-comparison'), {
  storage, videoStore, jointSelect: nodes.chartJointSelect,
}) : null;

nodes.analysisMode.addEventListener('change', () => {
  switchExercise(nodes.analysisMode.value);
});

nodes.modelChoice.addEventListener('change', () => {
  const chosen = nodes.modelChoice.value;
  settings.update({ tracking: { model: chosen } });
  if (appState.active) {
    stopCamera();
    startCamera();
  }
});

nodes.showAngles.addEventListener('change', () => {
  settings.update({ overlays: { showDegreeLabels: nodes.showAngles.checked } });
});

nodes.showArcs.addEventListener('change', () => {
  settings.update({ overlays: { showAngleArcs: nodes.showArcs.checked } });
});

// Analytics Drawer Listeners
nodes.openRecordingsBtn.addEventListener('click', () => {
  nodes.analyticsDrawer.hidden = !nodes.analyticsDrawer.hidden;
  nodes.analyticsDrawer.classList.toggle('open', !nodes.analyticsDrawer.hidden);
  if (!nodes.analyticsDrawer.hidden) {
    updateSessionsList();
    nodes.analyticsDrawer.scrollIntoView({ behavior: 'smooth' });
  } else comparisonView?.clear();
});

nodes.closeAnalyticsBtn.addEventListener('click', () => {
  nodes.analyticsDrawer.hidden = true;
  nodes.analyticsDrawer.classList.remove('open');
  player.pause();
  comparisonView?.clear();
});

nodes.playPauseBtn.addEventListener('click', () => player.toggle());
nodes.stepBackBtn.addEventListener('click', () => player.step(-1));
nodes.stepFwdBtn.addEventListener('click', () => player.step(1));
nodes.timelineScrubber.addEventListener('input', e => player.seek(Number(e.target.value)));

document.querySelectorAll('.speed-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    player.setSpeed(Number(btn.dataset.speed));
  });
});

nodes.chartJointSelect.addEventListener('change', () => {
  if (appState.currentSessionViewing) {
    const cur = player.getCurrentFrame()?.index ?? 0;
    chart.render({
      frames: appState.currentSessionViewing.frames,
      jointKey: nodes.chartJointSelect.value,
      currentFrameIdx: cur,
    });
  }
});

nodes.exportJsonBtn.addEventListener('click', () => {
  if (!appState.currentSessionViewing) return;
  const jsonStr = exportToJSON(appState.currentSessionViewing);
  downloadFile(jsonStr, `${appState.currentSessionViewing.id}.json`, 'application/json');
});

nodes.exportRepsBtn?.addEventListener('click', () => {
  const session = appState.currentSessionViewing;
  if (!session) return;
  const reps = analyzeReps(analysisFrames(session), session.exerciseId);
  if (!reps.length) {
    announce('No repetitions with enough tracking data to export for this session.');
    return;
  }
  downloadFile(exportRepsToCSV(reps, profileFor(session.exerciseId)?.phases), `${session.id}-reps.csv`, 'text/csv');
});

nodes.exportCsvBtn.addEventListener('click', () => {
  if (!appState.currentSessionViewing) return;
  const csvStr = exportToCSV(appState.currentSessionViewing);
  downloadFile(csvStr, `${appState.currentSessionViewing.id}.csv`, 'text/csv');
});

nodes.setGhostBtn.addEventListener('click', () => {
  const curFrame = player.getCurrentFrame();
  if (appState.currentSessionViewing && curFrame?.landmarks) {
    overlay.setGhostPose(curFrame.landmarks);
    appState.ghostSessionId = appState.currentSessionViewing.id;
    settings.update({ overlays: { showGhost: true } });
    nodes.cfgOverlayGhost.checked = true;
    announce('Selected frame set as ghost reference skeleton overlay.');
  }
});

if (nodes.sessionSelectTop) {
  nodes.sessionSelectTop.addEventListener('change', (e) => {
    if (e.target.value) {
      loadSessionForPlayback(e.target.value);
    }
  });
}

nodes.deleteSessionBtn.addEventListener('click', async () => {
  const session = appState.currentSessionViewing;
  if (!session) return;
  await withSessionDeletion(async () => {
    // Keep the session indexed if IndexedDB fails so Delete can be retried.
    if (!(await videoStore.deleteVideo(session.id))) {
      announce('Camera video could not be deleted. The session was kept so you can retry Delete session.', true);
      return;
    }
    const removed = storage.deleteSession(session.id);
    forgetSessionReferences(new Set([session.id]));
    announce(removed ? 'Session deleted from this browser. Downloaded copies were not removed.'
      : 'Session data could not be fully deleted. Retry under Settings → Privacy.', !removed);
  });
});

async function withSessionDeletion(remove, report = announce) {
  if (appState.deletingSessions) return;
  if (recorder.isRecording || appState.stoppingRecording) {
    report('Finish saving the recording before deleting sessions.', true);
    return;
  }
  appState.deletingSessions = true;
  syncRecordingControls();
  syncSessionControls();
  try {
    await remove();
  } finally {
    appState.deletingSessions = false;
    syncRecordingControls();
    syncSessionControls();
  }
}

// Settings Modal Listeners
nodes.openSettingsBtn.addEventListener('click', () => {
  populateSettingsForm();
  el('privacy-action-status').textContent = '';
  nodes.settingsDialog.showModal();
});

nodes.closeSettingsBtn.addEventListener('click', () => {
  nodes.settingsDialog.close();
});

document.querySelectorAll('.tab-btn').forEach(tabBtn => {
  tabBtn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => {
      b.classList.remove('active');
      b.setAttribute('aria-selected', 'false');
    });
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

    tabBtn.classList.add('active');
    tabBtn.setAttribute('aria-selected', 'true');
    const targetContent = el(tabBtn.dataset.tab);
    if (targetContent) targetContent.classList.add('active');
  });
});

function populateSettingsForm() {
  const cfg = settings.get();
  nodes.cfgCameraFacing.value = cfg.camera.facingMode;
  nodes.cfgCameraMirror.value = cfg.camera.mirroring;
  nodes.cfgCameraRes.value = cfg.camera.resolution;

  nodes.cfgTrackModel.value = cfg.tracking.model;
  nodes.cfgTrackAutoFallback.checked = cfg.tracking.autoFallback;
  nodes.cfgTrackSmoothing.value = cfg.tracking.smoothing;
  nodes.cfgTrackConfidence.value = String(cfg.tracking.confidenceThreshold);
  nodes.cfgTrackLevel.checked = cfg.tracking.levelGuidance;
  nodes.cfgTrackTiltFix.checked = cfg.tracking.tiltCorrection;
  if (nodes.cfgTrackAngleDim) {
    nodes.cfgTrackAngleDim.value = cfg.tracking.angleDimension || 'auto';
  }

  nodes.cfgOverlaySkeleton.checked = cfg.overlays.showSkeleton;
  nodes.cfgOverlayJoints.checked = cfg.overlays.showJointMarkers;
  nodes.cfgOverlayLabels.checked = cfg.overlays.showDegreeLabels;
  nodes.cfgOverlayArcs.checked = cfg.overlays.showAngleArcs;
  nodes.cfgOverlayTrails.checked = cfg.overlays.showMotionTrails;
  nodes.cfgOverlayPredict.checked = cfg.overlays.predictiveOverlay;
  nodes.cfgOverlayConvention.value = cfg.overlays.angleConvention;
  applyAngleConvention(cfg.overlays.angleConvention);
  if (nodes.cfgOverlayDirection) nodes.cfgOverlayDirection.checked = cfg.overlays.showDirection;
  nodes.cfgOverlaySymHud.checked = cfg.overlays.showSymmetryHUD;
  nodes.cfgOverlayGhost.checked = cfg.overlays.showGhost;

  nodes.cfgExerciseSensitivity.value = cfg.exercise.sensitivity;
  nodes.cfgExerciseAudio.checked = cfg.exercise.audioCues;
  if (nodes.cfgExerciseVoice) {
    nodes.cfgExerciseVoice.checked = Boolean(cfg.exercise.voiceCoach);
  }

  const usage = storage.getStorageEstimate();
  const kb = Math.round(usage.bytes / 1024);
  nodes.storageEstimateLabel.textContent = `${usage.count} sessions · ~${kb} KB of telemetry (excludes video)`;
}

/**
 * Pushes persisted settings into quick controls and live subsystems so the UI
 * matches storage on load, after edits, and after a reset.
 */
function applySettingsToUI() {
  const cfg = settings.get();
  if (appState.stream) syncPreviewMirror(cfg);
  nodes.analysisMode.value = cfg.exercise.activeExercise;
  nodes.showAngles.checked = cfg.overlays.showDegreeLabels;
  nodes.showArcs.checked = cfg.overlays.showAngleArcs;
  if (!appState.active && !appState.starting) nodes.modelChoice.value = cfg.tracking.model;
  updateAngleDimUI(cfg.tracking.angleDimension);
  filter.setVisibilityThreshold(cfg.tracking.confidenceThreshold);
  if (filter.presetName !== cfg.tracking.smoothing) filter.setPreset(cfg.tracking.smoothing);
  if (worldFilter.presetName !== cfg.tracking.smoothing) worldFilter.setPreset(cfg.tracking.smoothing);
  adaptive.autoFallbackEnabled = cfg.tracking.autoFallback;
  audio.setEnabled(cfg.exercise.audioCues);
  audio.setVoiceCoachEnabled(cfg.exercise.voiceCoach);
  appState.activeExerciseInstance?.setSensitivity(cfg.exercise.sensitivity);
}

// Bind Settings Form Changes
function bindSettingsInputs() {
  const save = () => {
    settings.update({
      camera: {
        facingMode: nodes.cfgCameraFacing.value,
        mirroring: nodes.cfgCameraMirror.value,
        resolution: nodes.cfgCameraRes.value,
      },
      tracking: {
        model: nodes.cfgTrackModel.value,
        autoFallback: nodes.cfgTrackAutoFallback.checked,
        smoothing: nodes.cfgTrackSmoothing.value,
        confidenceThreshold: Number(nodes.cfgTrackConfidence.value),
        angleDimension: nodes.cfgTrackAngleDim ? nodes.cfgTrackAngleDim.value : 'auto',
        levelGuidance: nodes.cfgTrackLevel.checked,
        tiltCorrection: nodes.cfgTrackTiltFix.checked,
      },
      overlays: {
        showSkeleton: nodes.cfgOverlaySkeleton.checked,
        showJointMarkers: nodes.cfgOverlayJoints.checked,
        showDegreeLabels: nodes.cfgOverlayLabels.checked,
        showAngleArcs: nodes.cfgOverlayArcs.checked,
        showMotionTrails: nodes.cfgOverlayTrails.checked,
        predictiveOverlay: nodes.cfgOverlayPredict.checked,
        angleConvention: nodes.cfgOverlayConvention.value,
        showDirection: nodes.cfgOverlayDirection ? nodes.cfgOverlayDirection.checked : false,
        showSymmetryHUD: nodes.cfgOverlaySymHud.checked,
        showGhost: nodes.cfgOverlayGhost.checked,
      },
      exercise: {
        sensitivity: nodes.cfgExerciseSensitivity.value,
        audioCues: nodes.cfgExerciseAudio.checked,
        voiceCoach: nodes.cfgExerciseVoice ? nodes.cfgExerciseVoice.checked : false,
      },
    });

    applySettingsToUI();
  };

  const inputs = [
    nodes.cfgCameraFacing, nodes.cfgCameraMirror, nodes.cfgCameraRes,
    nodes.cfgTrackModel, nodes.cfgTrackAutoFallback, nodes.cfgTrackSmoothing,
    nodes.cfgTrackConfidence, nodes.cfgTrackLevel, nodes.cfgTrackTiltFix, nodes.cfgOverlaySkeleton, nodes.cfgOverlayJoints,
    nodes.cfgOverlayLabels, nodes.cfgOverlayArcs, nodes.cfgOverlayTrails, nodes.cfgOverlayPredict, nodes.cfgOverlayConvention, nodes.cfgOverlayDirection,
    nodes.cfgOverlaySymHud, nodes.cfgOverlayGhost,
    nodes.cfgExerciseSensitivity, nodes.cfgExerciseAudio,
  ];
  if (nodes.cfgExerciseVoice) inputs.push(nodes.cfgExerciseVoice);
  if (nodes.cfgTrackAngleDim) inputs.push(nodes.cfgTrackAngleDim);

  for (const input of inputs) {
    input.addEventListener('change', save);
  }
  // Enabling a sensor feature mid-capture starts motion sensing from this user gesture
  // (iOS grants DeviceMotion only from one); start() is a no-op when already listening.
  for (const input of [nodes.cfgTrackLevel, nodes.cfgTrackTiltFix]) {
    input.addEventListener('change', () => {
      if (input.checked && appState.active) deviceLevel.start();
    });
  }

  if (nodes.angleDimToggle) {
    nodes.angleDimToggle.addEventListener('click', () => {
      const cur = settings.get().tracking.angleDimension || 'auto';
      const next = ANGLE_MODES[(ANGLE_MODES.indexOf(cur) + 1) % ANGLE_MODES.length];
      settings.update({ tracking: { angleDimension: next } });
      updateAngleDimUI(next);
    });
  }
}

nodes.resetDefaultsBtn.addEventListener('click', () => {
  settings.reset();
  populateSettingsForm();
  applySettingsToUI();
  switchExercise(settings.get().exercise.activeExercise);
  announce('Settings reset to defaults.');
});

nodes.clearAllSessionsBtn.addEventListener('click', async () => {
  const report = (message, error = false) => {
    el('privacy-action-status').textContent = message;
    announce(message, error);
  };
  await withSessionDeletion(async () => {
    if (!(await videoStore.clearAll())) {
      report('Stored videos could not be cleared. Sessions were kept so you can retry.', true);
      return;
    }
    const removed = storage.clearAll();
    forgetSessionReferences();
    populateSettingsForm();
    report(removed ? 'All local sessions and videos cleared. Downloaded copies were not removed.'
      : 'Videos were cleared, but some session data could not be removed. Retry here or clear this site’s browser data.', !removed);
  }, report);
});

window.addEventListener('pagehide', stopCamera);
window.addEventListener('beforeunload', stopCamera);

// Initialize application on load
bindSettingsInputs();
clearMetricsUI();
nodes.includeVideo.checked = false;
setLiveUI(false);
updateSessionsList();
syncSessionControls();
applySettingsToUI();
switchExercise(settings.get().exercise.activeExercise);

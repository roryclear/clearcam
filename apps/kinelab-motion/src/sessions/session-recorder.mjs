/**
 * Session Recorder: Local, opt-in recording of movement telemetry, skeletal frames,
 * and synchronized native video stream via MediaRecorder.
 * Reference: Sports2D and Rerun data structures for human kinematics.
 */

import { landmarkConfidence } from '../exercises/rep-analysis.mjs';

export class SessionRecorder {
  constructor({ MediaRecorderClass = typeof MediaRecorder !== 'undefined' ? MediaRecorder : null } = {}) {
    this.MediaRecorderClass = MediaRecorderClass;
    this.isRecording = false;
    this.isRecordingVideo = false;
    this.sessionId = null;
    this.startTimeMs = null;
    this.exerciseId = 'free';
    this.frames = []; // Array of frame objects

    this.mediaRecorder = null;
    this.videoChunks = [];
    this.videoMimeType = null;
  }

  _pickMimeType() {
    if (!this.MediaRecorderClass || typeof this.MediaRecorderClass.isTypeSupported !== 'function') {
      return 'video/webm';
    }
    const candidates = [
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
      'video/mp4;codecs=avc1',
      'video/mp4',
    ];
    for (const type of candidates) {
      if (this.MediaRecorderClass.isTypeSupported(type)) {
        return type;
      }
    }
    return '';
  }

  start({ exerciseId = 'free', mediaStream = null, includeVideo = false } = {}) {
    this.isRecording = true;
    this.sessionId = `session_${Date.now()}`;
    this.startTimeMs = performance.now();
    this.exerciseId = exerciseId;
    this.mixedExercise = false;
    this.frames = [];
    this.videoChunks = [];
    this.videoMimeType = null;

    if (includeVideo === true && mediaStream && this.MediaRecorderClass) {
      try {
        const mimeType = this._pickMimeType();
        const options = mimeType ? { mimeType } : {};
        this.mediaRecorder = new this.MediaRecorderClass(mediaStream, options);

        this.mediaRecorder.ondataavailable = (event) => {
          if (event.data && event.data.size > 0) {
            this.videoChunks.push(event.data);
          }
        };

        this.mediaRecorder.start(250); // Timeslice chunks every 250ms
        this.videoMimeType = this.mediaRecorder.mimeType || mimeType || null;
        this.isRecordingVideo = true;
      } catch (err) {
        console.warn('[SessionRecorder] MediaRecorder initialization failed, falling back to telemetry-only:', err);
        this.mediaRecorder = null;
        this.isRecordingVideo = false;
      }
    } else {
      this.mediaRecorder = null;
      this.isRecordingVideo = false;
    }
  }

  recordFrame({
    landmarks,
    angles,
    measurement = null,
    rawAngles = null,
    timestampMs = performance.now(),
    phase = 'tracking',
    status = 'active',
    reps = 0,
  }) {
    if (!this.isRecording) return;
    let observation;
    if (measurement) {
      ({ landmarks, angles } = measurement);
      timestampMs = measurement.context.timeMs;
      if (typeof measurement.exerciseId === 'string') {
        this.mixedExercise ||= measurement.exerciseId !== this.exerciseId.replaceAll('-', '_');
        observation = {
          view: ['side', 'front', 'oblique'].includes(measurement.observedView) ? measurement.observedView : null,
          counterEligible: !measurement.reason && !measurement.counterReason && status !== 'tracking-lost',
        };
      }
    }

    // Compact landmark representation: array of [x, y, z, vis] or null
    let compactLandmarks = null;
    if (Array.isArray(landmarks)) {
      compactLandmarks = landmarks.map(p => {
        if (!p) return null;
        return [
          Math.round(p.x * 10000) / 10000,
          Math.round(p.y * 10000) / 10000,
          Math.round((p.z ?? 0) * 10000) / 10000,
          // Same quantized min(visibility, presence) the live gate uses.
          landmarkConfidence(p),
        ];
      });
    }

    // Clean angle values
    const clean = src => {
      const out = {};
      if (src && typeof src === 'object') {
        for (const [k, v] of Object.entries(src)) out[k] = Number.isFinite(v) ? Math.round(v * 10) / 10 : null;
      }
      return out;
    };
    const cleanAngles = clean(angles);
    // Angles from unfiltered landmarks, for zero-phase re-analysis (offline-analysis.mjs).
    const cleanRaw = rawAngles ? clean(measurement ? Object.fromEntries(Object.entries(angles)
      .map(([key, value]) => [key, Number.isFinite(value) ? rawAngles[key] : null])) : rawAngles) : null;

    // Frame times come from the camera's capture clock, which can precede start() slightly.
    const elapsedMs = Math.max(this.frames.at(-1)?.timeMs ?? 0, Math.round(timestampMs - this.startTimeMs));

    this.frames.push({
      timeMs: elapsedMs,
      landmarks: compactLandmarks,
      angles: cleanAngles,
      ...(cleanRaw ? { rawAngles: cleanRaw } : {}),
      ...(observation ? { observation } : {}),
      phase,
      status,
      reps,
    });
  }

  _buildSessionData(videoBlob = null) {
    const totalDurationMs = this.frames.length > 0 ? this.frames[this.frames.length - 1].timeMs : 0;
    const finalReps = this.frames.length > 0 ? this.frames[this.frames.length - 1].reps : 0;

    const session = {
      id: this.sessionId,
      recordedAt: new Date().toISOString(),
      exerciseId: this.exerciseId,
      ...(this.mixedExercise ? { mixedExercise: true } : {}),
      frameCount: this.frames.length,
      durationMs: totalDurationMs,
      finalReps,
      frames: this.frames,
      hasVideo: Boolean(videoBlob && videoBlob.size > 0),
      videoBlob: videoBlob,
      videoMimeType: videoBlob?.type || null,
    };
    this.frames = [];
    this.videoChunks = [];
    this.videoMimeType = null;
    return session;
  }

  stop() {
    if (!this.isRecording) return null;
    this.isRecording = false;

    const media = this.mediaRecorder;
    const finish = (keepVideo = true) => {
      if (media) {
        media.ondataavailable = null;
        media.onstop = null;
      }
      const firstChunk = this.videoChunks[0];
      const videoBlob = keepVideo && firstChunk
        ? new Blob(this.videoChunks, { type: firstChunk.type || media?.mimeType || this.videoMimeType || '' })
        : null;
      this.isRecordingVideo = false;
      this.mediaRecorder = null;
      return this._buildSessionData(videoBlob);
    };

    // Keep any chunks already delivered if the camera ended before Stop.
    if (!media || media.state === 'inactive') return finish();

    // Asynchronous path when finalizing video recording
    return new Promise((resolve) => {
      try {
        media.onstop = () => resolve(finish());
        media.stop();
      } catch {
        resolve(finish(false));
      }
    });
  }
}

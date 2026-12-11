import type {
  ArtifactStatus,
  BeaconMode,
  BeaconState,
  BeaconTarget,
  BenchmarkMetrics,
  BenchmarkSummary,
  CalibrationPhase,
  CalibrationStatus,
  EegChunk,
  HealthResponse,
  ReferenceScatter,
  ReplayStatus,
  SourceMode,
  TelemetryMessage,
  TelemetryMetrics,
} from "../types";

const BEACON_MODES = new Set<BeaconMode>([
  "PROTECTED_REST",
  "AWAKE",
  "CALL_ASSIST",
  "SIGNAL_LOOSE",
  "CALIBRATING",
]);

const SOURCE_MODES = new Set<SourceMode>([
  "live_udp",
  "sleep_replay_60x",
  "sim_silent_call",
]);

const CALIBRATION_PHASES = new Set<CalibrationPhase>([
  "idle",
  "calm",
  "effort",
  "fitting",
  "done",
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isStringTuple2(value: unknown): value is [string, string] {
  return (
    Array.isArray(value) &&
    value.length === 2 &&
    typeof value[0] === "string" &&
    typeof value[1] === "string"
  );
}

function isNumberArray(value: unknown): value is number[] {
  return Array.isArray(value) && value.every(isFiniteNumber);
}

function isNumberMatrix(value: unknown): value is number[][] {
  return Array.isArray(value) && value.every(isNumberArray);
}

function isBeaconMode(value: unknown): value is BeaconMode {
  return typeof value === "string" && BEACON_MODES.has(value as BeaconMode);
}

function isSourceMode(value: unknown): value is SourceMode {
  return typeof value === "string" && SOURCE_MODES.has(value as SourceMode);
}

function isCalibrationPhase(value: unknown): value is CalibrationPhase {
  return (
    typeof value === "string" &&
    CALIBRATION_PHASES.has(value as CalibrationPhase)
  );
}

function parseEegChunk(
  value: unknown,
  waveformFallback?: unknown,
  montageFallback?: [string, string],
): EegChunk | undefined {
  if (isRecord(value)) {
    if (
      isFiniteNumber(value.sfreq) &&
      isStringTuple2(value.channels) &&
      Array.isArray(value.samples_uv) &&
      value.samples_uv.length === 2
    ) {
      const [ch0, ch1] = value.samples_uv;
      if (isNumberArray(ch0) && isNumberArray(ch1)) {
        return {
          sfreq: value.sfreq,
          channels: value.channels,
          samples_uv: [ch0, ch1],
        };
      }
    }
  }
  if (
    Array.isArray(waveformFallback) &&
    waveformFallback.length === 2 &&
    montageFallback
  ) {
    const [ch0, ch1] = waveformFallback;
    if (isNumberArray(ch0) && isNumberArray(ch1)) {
      return {
        sfreq: 200,
        channels: montageFallback,
        samples_uv: [ch0, ch1],
      };
    }
  }
  return undefined;
}

function parseBeaconState(value: unknown): BeaconState | null {
  if (!isRecord(value)) return null;
  if (
    !isBeaconMode(value.mode) ||
    !isFiniteNumber(value.confidence) ||
    !isFiniteNumber(value.p_asleep) ||
    !isFiniteNumber(value.p_asleep_raw) ||
    !isFiniteNumber(value.p_call) ||
    typeof value.signal_ok !== "boolean" ||
    !(value.artifact_reason === null || typeof value.artifact_reason === "string") ||
    !isStringTuple2(value.montage) ||
    !isFiniteNumber(value.latch_count) ||
    typeof value.calibrated !== "boolean" ||
    !isFiniteNumber(value.seq) ||
    !isFiniteNumber(value.ts_ms)
  ) {
    return null;
  }
  return {
    mode: value.mode,
    confidence: value.confidence,
    p_asleep: value.p_asleep,
    p_asleep_raw: value.p_asleep_raw,
    p_call: value.p_call,
    signal_ok: value.signal_ok,
    artifact_reason: value.artifact_reason,
    montage: value.montage,
    latch_count: value.latch_count,
    calibrated: value.calibrated,
    seq: value.seq,
    ts_ms: value.ts_ms,
  };
}

function parseArtifactStatus(value: unknown): ArtifactStatus | null {
  if (!isRecord(value)) return null;
  if (
    typeof value.ok !== "boolean" ||
    !(value.reason === null || typeof value.reason === "string") ||
    !isNumberArray(value.p2p_uv) ||
    !isNumberArray(value.std_uv) ||
    typeof value.flatline !== "boolean" ||
    typeof value.saturated !== "boolean"
  ) {
    return null;
  }
  return {
    ok: value.ok,
    reason: value.reason,
    p2p_uv: value.p2p_uv,
    std_uv: value.std_uv,
    flatline: value.flatline,
    saturated: value.saturated,
  };
}

function parseEmbeddingXY(value: unknown): [number, number] | null {
  if (value === null || value === undefined) return null;
  if (
    Array.isArray(value) &&
    value.length === 2 &&
    isFiniteNumber(value[0]) &&
    isFiniteNumber(value[1])
  ) {
    return [value[0], value[1]];
  }
  return null;
}

function parseReplayStatus(value: unknown): ReplayStatus {
  if (!isRecord(value)) {
    return {
      active: false,
      subject_id: null,
      elapsed_night_sec: 0,
      total_night_sec: 0,
      ground_truth_stage: null,
    };
  }
  return {
    active: typeof value.active === "boolean" ? value.active : false,
    subject_id: typeof value.subject_id === "string" ? value.subject_id : null,
    elapsed_night_sec: isFiniteNumber(value.elapsed_night_sec)
      ? value.elapsed_night_sec
      : 0,
    total_night_sec: isFiniteNumber(value.total_night_sec)
      ? value.total_night_sec
      : 0,
    ground_truth_stage:
      typeof value.ground_truth_stage === "string"
        ? value.ground_truth_stage
        : null,
  };
}

function parseCalibrationStatus(value: unknown): CalibrationStatus | null {
  if (!isRecord(value)) return null;

  if (
    typeof value.active === "boolean" &&
    isCalibrationPhase(value.phase) &&
    isFiniteNumber(value.remaining_sec) &&
    isFiniteNumber(value.total_phase_sec) &&
    isFiniteNumber(value.progress) &&
    (value.cv_accuracy === null || isFiniteNumber(value.cv_accuracy)) &&
    isFiniteNumber(value.n_calm) &&
    isFiniteNumber(value.n_effort)
  ) {
    return {
      active: value.active,
      phase: value.phase,
      remaining_sec: value.remaining_sec,
      total_phase_sec: value.total_phase_sec,
      progress: value.progress,
      cv_accuracy: value.cv_accuracy,
      n_calm: value.n_calm,
      n_effort: value.n_effort,
    };
  }

  if (
    typeof value.state === "string" &&
    isFiniteNumber(value.remaining_sec) &&
    isFiniteNumber(value.phase_sec) &&
    isFiniteNumber(value.progress) &&
    (value.cv_accuracy === null ||
      value.cv_accuracy === undefined ||
      isFiniteNumber(value.cv_accuracy)) &&
    isFiniteNumber(value.n_calm) &&
    isFiniteNumber(value.n_effort)
  ) {
    const rawState = value.state;
    const active = rawState === "calm" || rawState === "effort";
    const phaseCandidate =
      typeof value.phase === "string" && isCalibrationPhase(value.phase)
        ? value.phase
        : isCalibrationPhase(rawState)
          ? rawState
          : "idle";
    return {
      active,
      phase: phaseCandidate,
      remaining_sec: value.remaining_sec,
      total_phase_sec: value.phase_sec,
      progress: value.progress,
      cv_accuracy: isFiniteNumber(value.cv_accuracy) ? value.cv_accuracy : null,
      n_calm: value.n_calm,
      n_effort: value.n_effort,
    };
  }

  return null;
}

function parseTelemetryMetrics(
  raw: Record<string, unknown>,
  defaults?: { modelSize?: string; representation?: string },
): TelemetryMetrics | null {
  if (isRecord(raw.metrics)) {
    const value = raw.metrics;
    if (
      isFiniteNumber(value.inference_ms) &&
      isFiniteNumber(value.packet_rate_hz) &&
      isFiniteNumber(value.dropped_packets) &&
      isFiniteNumber(value.buffer_fill) &&
      typeof value.model_size === "string" &&
      typeof value.representation === "string" &&
      isNumberMatrix(value.mni305_positions)
    ) {
      return {
        inference_ms: value.inference_ms,
        packet_rate_hz: value.packet_rate_hz,
        dropped_packets: value.dropped_packets,
        buffer_fill: value.buffer_fill,
        model_size: value.model_size,
        representation: value.representation,
        mni305_positions: value.mni305_positions,
      };
    }
  }

  if (
    isFiniteNumber(raw.inference_ms) &&
    isFiniteNumber(raw.packet_rate_hz) &&
    isFiniteNumber(raw.dropped_packets) &&
    isFiniteNumber(raw.buffer_fill_ratio) &&
    isNumberMatrix(raw.mni305_positions)
  ) {
    return {
      inference_ms: raw.inference_ms,
      packet_rate_hz: raw.packet_rate_hz,
      dropped_packets: raw.dropped_packets,
      buffer_fill: raw.buffer_fill_ratio,
      model_size: defaults?.modelSize ?? "xtiny",
      representation: defaults?.representation ?? "registers",
      mni305_positions: raw.mni305_positions,
    };
  }

  return null;
}

function standbyBeaconState(
  montage: [string, string],
  calibrated: boolean,
  tsMs: number,
): BeaconState {
  return {
    mode: "AWAKE",
    confidence: 0,
    p_asleep: 0,
    p_asleep_raw: 0,
    p_call: 0,
    signal_ok: true,
    artifact_reason: null,
    montage,
    latch_count: 0,
    calibrated,
    seq: -1,
    ts_ms: tsMs,
  };
}

function standbyArtifactStatus(): ArtifactStatus {
  return {
    ok: true,
    reason: null,
    p2p_uv: [0, 0],
    std_uv: [0, 0],
    flatline: false,
    saturated: false,
  };
}

export function parseTelemetryMessage(
  raw: unknown,
  defaults?: {
    fallbackBeacon?: BeaconState | null;
    fallbackArtifact?: ArtifactStatus | null;
    modelSize?: string;
    representation?: string;
  },
): TelemetryMessage | null {
  if (!isRecord(raw)) return null;
  if (raw.type !== "telemetry" && raw.type !== "waveform") return null;
  if (!isFiniteNumber(raw.ts_ms) || !isSourceMode(raw.source_mode)) return null;

  const isNested = isRecord(raw.metrics);
  const montage = isStringTuple2(raw.montage)
    ? raw.montage
    : defaults?.fallbackBeacon?.montage ?? ["Fp1", "Fp2"];

  let beacon: BeaconState | null = null;
  if (raw.beacon === null && !isNested) {
    beacon =
      defaults?.fallbackBeacon ??
      standbyBeaconState(
        montage,
        isRecord(raw.calibration) && typeof raw.calibration.calibrated === "boolean"
          ? raw.calibration.calibrated
          : false,
        raw.ts_ms,
      );
  } else {
    beacon = parseBeaconState(raw.beacon);
  }

  const artifact =
    raw.artifact === null && !isNested
      ? defaults?.fallbackArtifact ?? standbyArtifactStatus()
      : parseArtifactStatus(raw.artifact);

  const replay =
    raw.replay === null && !isNested
      ? parseReplayStatus(null)
      : isRecord(raw.replay)
        ? parseReplayStatus(raw.replay)
        : null;

  const calibration = parseCalibrationStatus(raw.calibration);
  const metrics = parseTelemetryMetrics(raw, defaults);

  if (!beacon || !artifact || !replay || !calibration || !metrics) {
    return null;
  }

  return {
    type: "telemetry",
    ts_ms: raw.ts_ms,
    source_mode: raw.source_mode,
    eeg_chunk: parseEegChunk(raw.eeg_chunk, raw.waveform_uv, montage),
    beacon,
    artifact,
    embedding_xy: parseEmbeddingXY(raw.embedding_xy ?? raw.projection_xy),
    replay,
    calibration,
    metrics,
  };
}

function parseBenchmarkMetrics(value: unknown): BenchmarkMetrics | undefined {
  if (!isRecord(value) || !isFiniteNumber(value.balanced_accuracy)) {
    return undefined;
  }
  return {
    balanced_accuracy: value.balanced_accuracy,
    roc_auc: isFiniteNumber(value.roc_auc) ? value.roc_auc : null,
    wake_recall: isFiniteNumber(value.wake_recall) ? value.wake_recall : undefined,
    sleep_recall: isFiniteNumber(value.sleep_recall)
      ? value.sleep_recall
      : undefined,
    n_samples: isFiniteNumber(value.n_samples) ? value.n_samples : undefined,
    n_subjects: isFiniteNumber(value.n_subjects) ? value.n_subjects : undefined,
    n_splits: isFiniteNumber(value.n_splits) ? value.n_splits : undefined,
  };
}

function parseBenchmarkSummary(value: unknown): BenchmarkSummary | null {
  if (!isRecord(value)) return null;
  return {
    model_size: typeof value.model_size === "string" ? value.model_size : undefined,
    n_subjects: isFiniteNumber(value.n_subjects) ? value.n_subjects : undefined,
    n_windows: isFiniteNumber(value.n_windows) ? value.n_windows : undefined,
    selected_representation:
      typeof value.selected_representation === "string"
        ? value.selected_representation
        : undefined,
    ubm_registers: parseBenchmarkMetrics(value.ubm_registers),
    ubm_tokens: parseBenchmarkMetrics(value.ubm_tokens),
    fft_baseline: parseBenchmarkMetrics(value.fft_baseline),
    cross_montage_fp1_fp2: parseBenchmarkMetrics(value.cross_montage_fp1_fp2),
  };
}

function parseReferenceScatter(value: unknown): ReferenceScatter | null {
  if (!isRecord(value)) return null;
  if (!Array.isArray(value.points) || !isNumberArray(value.labels)) {
    return null;
  }
  const points: [number, number][] = [];
  for (const pt of value.points) {
    if (
      Array.isArray(pt) &&
      pt.length === 2 &&
      isFiniteNumber(pt[0]) &&
      isFiniteNumber(pt[1])
    ) {
      points.push([pt[0], pt[1]]);
    } else {
      return null;
    }
  }
  if (points.length !== value.labels.length) return null;
  return { points, labels: value.labels };
}

function parseBeaconTarget(value: unknown): BeaconTarget {
  if (
    isRecord(value) &&
    typeof value.host === "string" &&
    isFiniteNumber(value.port)
  ) {
    return { host: value.host, port: value.port };
  }
  return { host: "127.0.0.1", port: 5006 };
}

export function parseHealthResponse(raw: unknown): HealthResponse | null {
  if (!isRecord(raw)) return null;
  if (
    !isFiniteNumber(raw.notch_hz) ||
    !isStringTuple2(raw.montage) ||
    !isNumberMatrix(raw.mni305_positions) ||
    !isSourceMode(raw.source_mode) ||
    typeof raw.calibrated !== "boolean"
  ) {
    return null;
  }

  return {
    status: typeof raw.status === "string" ? raw.status : undefined,
    benchmark: parseBenchmarkSummary(raw.benchmark),
    reference_scatter: parseReferenceScatter(raw.reference_scatter),
    beacon_target: parseBeaconTarget(raw.beacon_target),
    notch_hz: raw.notch_hz,
    montage: raw.montage,
    mni305_positions: raw.mni305_positions,
    source_mode: raw.source_mode,
    calibrated: raw.calibrated,
    cv_accuracy: isFiniteNumber(raw.cv_accuracy) ? raw.cv_accuracy : null,
  };
}

export type BeaconMode =
  | "PROTECTED_REST"
  | "AWAKE"
  | "CALL_ASSIST"
  | "SIGNAL_LOOSE"
  | "CALIBRATING";

export type SourceMode = "live_udp" | "sleep_replay_60x" | "sim_silent_call";

export type CalibrationPhase = "idle" | "calm" | "effort" | "fitting" | "done";

export type NotchHz = 50 | 60;

export type MontagePair = [string, string];

export type MontagePresetKey = "Fp1/Fp2" | "F3/F4" | "O1/O2" | "Fpz/Pz";

export type SimIntent = "calm" | "effort";

export type SimFault =
  | "lead_off_flatline"
  | "lead_off_rail"
  | "jaw_clench"
  | "blink_burst"
  | null;

export interface EegChunk {
  sfreq: number;
  channels: [string, string];
  samples_uv: [number[], number[]];
}

export interface BeaconState {
  mode: BeaconMode;
  confidence: number;
  p_asleep: number;
  p_asleep_raw: number;
  p_call: number;
  signal_ok: boolean;
  artifact_reason: string | null;
  montage: [string, string];
  latch_count: number;
  calibrated: boolean;
  seq: number;
  ts_ms: number;
}

export interface ArtifactStatus {
  ok: boolean;
  reason: string | null;
  p2p_uv: number[];
  std_uv: number[];
  flatline: boolean;
  saturated: boolean;
}

export interface ReplayStatus {
  active: boolean;
  subject_id: string | null;
  elapsed_night_sec: number;
  total_night_sec: number;
  ground_truth_stage: string | null;
}

export interface CalibrationStatus {
  active: boolean;
  phase: CalibrationPhase;
  remaining_sec: number;
  total_phase_sec: number;
  progress: number;
  cv_accuracy: number | null;
  n_calm: number;
  n_effort: number;
}

export interface TelemetryMetrics {
  inference_ms: number;
  packet_rate_hz: number;
  dropped_packets: number;
  buffer_fill: number;
  model_size: string;
  representation: string;
  mni305_positions: number[][];
}

export interface TelemetryMessage {
  type: "telemetry";
  ts_ms: number;
  source_mode: SourceMode;
  eeg_chunk?: EegChunk;
  beacon: BeaconState;
  artifact: ArtifactStatus;
  embedding_xy: [number, number] | null;
  replay: ReplayStatus;
  calibration: CalibrationStatus;
  metrics: TelemetryMetrics;
}

export interface BenchmarkMetrics {
  balanced_accuracy: number;
  roc_auc?: number | null;
  wake_recall?: number;
  sleep_recall?: number;
  n_samples?: number;
  n_subjects?: number;
  n_splits?: number;
}

export interface BenchmarkSummary {
  model_size?: string;
  n_subjects?: number;
  n_windows?: number;
  selected_representation?: string;
  ubm_registers?: BenchmarkMetrics;
  ubm_tokens?: BenchmarkMetrics;
  fft_baseline?: BenchmarkMetrics;
  cross_montage_fp1_fp2?: BenchmarkMetrics;
}

export interface ReferenceScatter {
  points: [number, number][];
  labels: number[];
}

export interface BeaconTarget {
  host: string;
  port: number;
}

export interface HealthResponse {
  status?: string;
  benchmark: BenchmarkSummary | null;
  reference_scatter: ReferenceScatter | null;
  beacon_target: BeaconTarget;
  notch_hz: number;
  montage: [string, string];
  mni305_positions: number[][];
  source_mode: SourceMode;
  calibrated: boolean;
  cv_accuracy: number | null;
}

export interface ProbabilitySample {
  ts_ms: number;
  seq: number;
  p_asleep: number;
  p_asleep_raw: number;
  p_call: number;
  mode: BeaconMode;
  ground_truth_stage: string | null;
  latch_count: number;
}

export interface EmbeddingPoint {
  x: number;
  y: number;
  mode: BeaconMode;
  ts_ms: number;
}

export type ConnectionStatus = "connecting" | "connected" | "reconnecting" | "offline";

export const PRESET_MONTAGES: Record<MontagePresetKey, MontagePair> = {
  "Fp1/Fp2": ["Fp1", "Fp2"],
  "F3/F4": ["F3", "F4"],
  "O1/O2": ["O1", "O2"],
  "Fpz/Pz": ["Fpz", "Pz"],
};

export const FALLBACK_MNI305_METERS: Record<string, [number, number, number]> = {
  Fp1: [-0.0294367, 0.0839171, -0.00699],
  Fp2: [0.0298723, 0.0848959, -0.00708],
  F3: [-0.0502438, 0.0531112, 0.042192],
  F4: [0.0518362, 0.0543048, 0.040814],
  O1: [-0.0294134, -0.112449, 0.008839],
  O2: [0.0298426, -0.112156, 0.0088],
  Fpz: [0.0001123, 0.088247, -0.001713],
  Pz: [0.0003247, -0.081115, 0.082615],
};

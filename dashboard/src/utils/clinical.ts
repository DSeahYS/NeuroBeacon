import type {
  BeaconMode,
  BenchmarkSummary,
  MontagePair,
  SourceMode,
} from "../types";

export interface BeaconModeTheme {
  mode: BeaconMode;
  shortLabel: string;
  clinicalAction: string;
  oledSubline: string;
  primaryHex: string;
  secondaryHex: string;
  textClass: string;
  badgeClass: string;
}

export const BEACON_MODE_THEMES: Record<BeaconMode, BeaconModeTheme> = {
  PROTECTED_REST: {
    mode: "PROTECTED_REST",
    shortLabel: "PROTECTED REST",
    clinicalAction: "Batch routine care",
    oledSubline: "SLEEP GUARD ACTIVE",
    primaryHex: "#ffb020",
    secondaryHex: "#2563eb",
    textClass: "text-amber-400",
    badgeClass:
      "border-amber-500/40 bg-amber-500/10 text-amber-300",
  },
  AWAKE: {
    mode: "AWAKE",
    shortLabel: "AWAKE",
    clinicalAction: "Ready for care",
    oledSubline: "PATIENT AROUSED",
    primaryHex: "#10b981",
    secondaryHex: "#059669",
    textClass: "text-emerald-400",
    badgeClass:
      "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
  },
  CALL_ASSIST: {
    mode: "CALL_ASSIST",
    shortLabel: "CALL ASSIST",
    clinicalAction: "Nurse Requested",
    oledSubline: "SILENT CALL LATCHED",
    primaryHex: "#00f0ff",
    secondaryHex: "#0284c7",
    textClass: "text-cyan-300",
    badgeClass:
      "border-cyan-400/70 bg-cyan-400/15 text-cyan-200",
  },
  SIGNAL_LOOSE: {
    mode: "SIGNAL_LOOSE",
    shortLabel: "SIGNAL LOOSE",
    clinicalAction: "Check Electrodes",
    oledSubline: "CONTACT GATE TRIPPED",
    primaryHex: "#ff2a5f",
    secondaryHex: "#9f1239",
    textClass: "text-rose-400",
    badgeClass:
      "border-rose-500/60 bg-rose-500/15 text-rose-300",
  },
  CALIBRATING: {
    mode: "CALIBRATING",
    shortLabel: "CALIBRATING",
    clinicalAction: "Hold Steady",
    oledSubline: "MODE B TRAINING",
    primaryHex: "#a855f7",
    secondaryHex: "#6d28d9",
    textClass: "text-purple-400",
    badgeClass:
      "border-purple-500/50 bg-purple-500/12 text-purple-300",
  },
};

export const SOURCE_MODE_LABELS: Record<SourceMode, string> = {
  live_udp: "Live Hardware UDP",
  sleep_replay_60x: "60x Overnight ICU Replay",
  sim_silent_call: "Virtual Patient Sim",
};

export function formatMni305Coordinate(pos: readonly number[] | undefined): {
  mm: string;
  meters: string;
} {
  if (!pos || pos.length < 3) {
    return { mm: "(--, --, --) mm", meters: "(--, --, --) m" };
  }
  const [x, y, z] = pos;
  const maxAbs = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  // MNE/montage.py stores MNI305 in metres (~0.00-0.12); normalize either unit cleanly.
  const isMeters = maxAbs < 1.0;
  const toMm = (v: number) => (isMeters ? v * 1000 : v);
  const toM = (v: number) => (isMeters ? v : v / 1000);

  const fmtSigned = (v: number, digits: number) =>
    `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;

  return {
    mm: `(${fmtSigned(toMm(x), 1)}, ${fmtSigned(toMm(y), 1)}, ${fmtSigned(toMm(z), 1)}) mm`,
    meters: `(${fmtSigned(toM(x), 3)}, ${fmtSigned(toM(y), 3)}, ${fmtSigned(toM(z), 3)}) m`,
  };
}

export function formatMontageKey(montage: MontagePair): string {
  return `${montage[0]}/${montage[1]}`;
}

export function normalizeBufferFill(fill: number): number {
  if (!Number.isFinite(fill) || fill <= 0) return 0;
  if (fill <= 1) return Math.min(1, fill);
  if (fill <= 100) return Math.min(1, fill / 100);
  return 1;
}

export function formatNightSeconds(totalSeconds: number): string {
  if (!Number.isFinite(totalSeconds) || totalSeconds <= 0) return "00:00";
  const clamped = Math.floor(totalSeconds);
  const hrs = Math.floor(clamped / 3600);
  const mins = Math.floor((clamped % 3600) / 60);
  const secs = clamped % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return hrs > 0 ? `${hrs}h ${pad(mins)}m` : `${pad(mins)}:${pad(secs)}`;
}

const SLEEP_STAGE_MAP: Record<string, { badge: string; isSleep: boolean }> = {
  "Sleep stage W": { badge: "WAKE", isSleep: false },
  "Sleep stage 1": { badge: "N1", isSleep: true },
  "Sleep stage 2": { badge: "N2", isSleep: true },
  "Sleep stage 3": { badge: "N3", isSleep: true },
  "Sleep stage 4": { badge: "N3", isSleep: true },
  "Sleep stage R": { badge: "REM", isSleep: true },
  W: { badge: "WAKE", isSleep: false },
  WAKE: { badge: "WAKE", isSleep: false },
  N1: { badge: "N1", isSleep: true },
  N2: { badge: "N2", isSleep: true },
  N3: { badge: "N3", isSleep: true },
  REM: { badge: "REM", isSleep: true },
};

export function formatSleepStage(stage: string | null): {
  label: string;
  isSleep: boolean | null;
} {
  if (!stage) return { label: "UNKNOWN", isSleep: null };
  const mapped = SLEEP_STAGE_MAP[stage];
  if (mapped) return { label: mapped.badge, isSleep: mapped.isSleep };
  return { label: stage.toUpperCase(), isSleep: null };
}

export interface BenchmarkBadgeData {
  ubmBalAcc: number;
  fftBalAcc: number | null;
  deltaPts: number | null;
  representation: string;
  nSubjects: number | null;
  crossMontageAcc: number | null;
}

export function extractBenchmarkBadge(
  benchmark: BenchmarkSummary | null | undefined,
): BenchmarkBadgeData | null {
  if (!benchmark) return null;
  const rep = benchmark.selected_representation ?? "registers";
  const ubmMetrics =
    rep === "tokens"
      ? benchmark.ubm_tokens ?? benchmark.ubm_registers
      : benchmark.ubm_registers ?? benchmark.ubm_tokens;

  if (!ubmMetrics) return null;

  const ubmBalAcc = ubmMetrics.balanced_accuracy;
  const fftBalAcc = benchmark.fft_baseline?.balanced_accuracy ?? null;
  const deltaPts =
    fftBalAcc !== null ? (ubmBalAcc - fftBalAcc) * 100 : null;

  return {
    ubmBalAcc,
    fftBalAcc,
    deltaPts,
    representation: rep,
    nSubjects: benchmark.n_subjects ?? ubmMetrics.n_subjects ?? null,
    crossMontageAcc:
      benchmark.cross_montage_fp1_fp2?.balanced_accuracy ?? null,
  };
}

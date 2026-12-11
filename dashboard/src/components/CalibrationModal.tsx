import { CheckCircle2, Play, RotateCcw, Square, X } from "lucide-react";
import { useEffect, useState } from "react";
import {
  abortCalibration,
  resetCalibration,
  startCalibration,
} from "../api";
import type {
  CalibrationPhase,
  CalibrationStatus,
  HealthResponse,
  TelemetryMessage,
} from "../types";

interface CalibrationModalProps {
  open: boolean;
  onClose: () => void;
  telemetry: TelemetryMessage | null;
  health: HealthResponse | null;
  onRefreshHealth: () => Promise<void>;
  onActionError: (message: string) => void;
}

interface PhaseCopy {
  stepBadge: string;
  title: string;
  instruction: string;
  accentHex: string;
}

function getPhaseCopy(phase: CalibrationPhase): PhaseCopy {
  switch (phase) {
    case "calm":
      return {
        stepBadge: "PHASE 1 OF 2 · BASELINE",
        title: "Phase 1: Relax calmly",
        instruction:
          "Keep eyes resting or blinking gently. Breathe slowly, relax jaw & brow muscles, and avoid mental exertion.",
        accentHex: "#10b981",
      };
    case "effort":
      return {
        stepBadge: "PHASE 2 OF 2 · SILENT CALL",
        title: "Phase 2: Count backwards by 7s",
        instruction:
          "Silently subtract 7 repeatedly (500 → 493 → 486 → 479…) with steady focus and zero physical movement.",
        accentHex: "#00f0ff",
      };
    case "fitting":
      return {
        stepBadge: "TRAINING HEAD 2",
        title: "Fitting Silent Call classifier…",
        instruction:
          "Computing stratified cross-validation accuracy and fitting logistic regression on frozen UBM embeddings.",
        accentHex: "#a855f7",
      };
    case "done":
      return {
        stepBadge: "CALIBRATION COMPLETE",
        title: "Mode B Silent Call Ready",
        instruction:
          "Head 2 is active whenever the patient is AWAKE. Sustaining focused effort triggers the 2-window confirmation latch.",
        accentHex: "#10b981",
      };
    case "idle":
      return {
        stepBadge: "BED-SIDE CALIBRATION",
        title: "Calibrate Mode B (Silent Call)",
        instruction:
          "Collects labeled UBM embeddings across Calm Rest and Focused Mental Effort to personalize the hands-free nurse call head.",
        accentHex: "#a855f7",
      };
    default: {
      const _exhaustive: never = phase;
      return _exhaustive;
    }
  }
}

const DEFAULT_CAL: CalibrationStatus = {
  active: false,
  phase: "idle",
  remaining_sec: 0,
  total_phase_sec: 0,
  progress: 0,
  cv_accuracy: null,
  n_calm: 0,
  n_effort: 0,
};

export function CalibrationModal({
  open,
  onClose,
  telemetry,
  health,
  onRefreshHealth,
  onActionError,
}: CalibrationModalProps) {
  const [phaseSec, setPhaseSec] = useState<60 | 10>(10);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!open) return;
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleEsc);
    return () => window.removeEventListener("keydown", handleEsc);
  }, [open, onClose]);

  if (!open) return null;

  const cal = telemetry?.calibration ?? DEFAULT_CAL;
  const phaseCopy = getPhaseCopy(cal.phase);
  const isCalibrated =
    telemetry?.beacon.calibrated ?? health?.calibrated ?? false;
  const cvAcc = cal.cv_accuracy ?? health?.cv_accuracy ?? null;

  const phaseFraction =
    cal.active && cal.total_phase_sec > 0
      ? Math.max(
          0,
          Math.min(1, 1 - cal.remaining_sec / cal.total_phase_sec),
        )
      : cal.phase === "done"
        ? 1
        : Math.max(0, Math.min(1, cal.progress));

  const ringRadius = 46;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const ringOffset = ringCircumference * (1 - phaseFraction);

  const runCmd = async (fn: () => Promise<void>) => {
    setBusy(true);
    try {
      await fn();
      await onRefreshHealth();
    } catch (err) {
      onActionError(
        err instanceof Error ? err.message : "Calibration request failed",
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="calibration-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="clinical-card w-full max-w-lg rounded-xl border border-[#242430] bg-[#060608] shadow-[0_24px_80px_rgba(0,0,0,0.95)] overflow-hidden">
        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-[#1a1a22] px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <span
              className="h-2 w-2 rounded-full"
              style={{
                backgroundColor: phaseCopy.accentHex,
                boxShadow: `0 0 10px ${phaseCopy.accentHex}`,
              }}
            />
            <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-300">
              {phaseCopy.stepBadge}
            </span>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-zinc-500 transition hover:bg-[#12121a] hover:text-zinc-200"
            aria-label="Close calibration modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-5 p-5">
          {/* Countdown Ring + Live Phase Instructions */}
          <div className="flex flex-col items-center gap-5 sm:flex-row">
            <div className="relative flex h-28 w-28 shrink-0 items-center justify-center">
              <svg viewBox="0 0 112 112" className="h-full w-full -rotate-90">
                <circle
                  cx="56"
                  cy="56"
                  r={ringRadius}
                  fill="none"
                  stroke="#14141c"
                  strokeWidth="6"
                />
                <circle
                  cx="56"
                  cy="56"
                  r={ringRadius}
                  fill="none"
                  stroke={phaseCopy.accentHex}
                  strokeWidth="6"
                  strokeLinecap="round"
                  strokeDasharray={ringCircumference}
                  strokeDashoffset={ringOffset}
                  className="transition-all duration-300"
                />
              </svg>
              <div className="absolute inset-0 flex flex-col items-center justify-center font-mono tabular-nums">
                {cal.active ? (
                  <>
                    <span
                      className="text-2xl font-bold"
                      style={{ color: phaseCopy.accentHex }}
                    >
                      {Math.ceil(cal.remaining_sec)}s
                    </span>
                    <span className="text-[10px] uppercase text-zinc-500">
                      {cal.phase}
                    </span>
                  </>
                ) : cal.phase === "done" || (isCalibrated && cvAcc !== null) ? (
                  <>
                    <CheckCircle2 className="h-6 w-6 text-emerald-400" />
                    <span className="mt-1 text-xs font-semibold text-emerald-300">
                      {cvAcc !== null ? `${(cvAcc * 100).toFixed(0)}% CV` : "READY"}
                    </span>
                  </>
                ) : (
                  <>
                    <span className="text-xl font-bold text-zinc-200">
                      {phaseSec * 2}s
                    </span>
                    <span className="text-[10px] text-zinc-500">TOTAL</span>
                  </>
                )}
              </div>
            </div>

            <div className="flex-1 space-y-2 text-center sm:text-left">
              <h2
                id="calibration-modal-title"
                className="text-lg font-semibold text-zinc-100"
              >
                {phaseCopy.title}
              </h2>
              <p className="text-xs leading-relaxed text-zinc-400">
                {phaseCopy.instruction}
              </p>

              {/* Sample Counts & CV Accuracy Badge */}
              <div className="flex flex-wrap items-center justify-center gap-2 pt-1 font-mono text-[11px] tabular-nums sm:justify-start">
                <span className="rounded border border-[#1a1a22] bg-[#0a0a0e] px-2 py-0.5 text-zinc-300">
                  Calm: <strong className="text-emerald-300">{cal.n_calm}</strong>
                </span>
                <span className="rounded border border-[#1a1a22] bg-[#0a0a0e] px-2 py-0.5 text-zinc-300">
                  Effort: <strong className="text-cyan-300">{cal.n_effort}</strong>
                </span>
                {cvAcc !== null ? (
                  <span className="rounded border border-emerald-500/50 bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-300">
                    CV Acc: {(cvAcc * 100).toFixed(1)}%
                  </span>
                ) : null}
              </div>
            </div>
          </div>

          {/* Duration Preset Selector */}
          {!cal.active ? (
            <div className="space-y-2">
              <span className="block font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                Calibration Protocol Duration
              </span>
              <div className="grid grid-cols-2 gap-2.5">
                <button
                  type="button"
                  onClick={() => setPhaseSec(10)}
                  className={`rounded-lg border p-3 text-left transition-colors ${
                    phaseSec === 10
                      ? "border-purple-400/70 bg-purple-500/12"
                      : "border-[#1a1a22] bg-[#0a0a0e] hover:border-zinc-700"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-zinc-100">
                      Quick Stage Demo
                    </span>
                    <span className="font-mono text-[11px] text-purple-300">
                      10s / 10s
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-zinc-500">
                    20s total · Fast live stage calibration
                  </p>
                </button>

                <button
                  type="button"
                  onClick={() => setPhaseSec(60)}
                  className={`rounded-lg border p-3 text-left transition-colors ${
                    phaseSec === 60
                      ? "border-purple-400/70 bg-purple-500/12"
                      : "border-[#1a1a22] bg-[#0a0a0e] hover:border-zinc-700"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-zinc-100">
                      Full 2-Min Bedside
                    </span>
                    <span className="font-mono text-[11px] text-purple-300">
                      60s / 60s
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-zinc-500">
                    120s total · Higher CV sample stability
                  </p>
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-mono text-[11px] text-zinc-400 tabular-nums">
                <span>Overall Calibration Progress</span>
                <span>{Math.round(cal.progress * 100)}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full border border-[#1a1a22] bg-black">
                <div
                  className="h-full bg-gradient-to-r from-emerald-400 via-cyan-400 to-purple-400 transition-all duration-300"
                  style={{ width: `${Math.round(cal.progress * 100)}%` }}
                />
              </div>
            </div>
          )}

          {/* Action Footer */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#1a1a22] pt-4">
            {isCalibrated && !cal.active ? (
              <button
                type="button"
                disabled={busy}
                onClick={() => void runCmd(() => resetCalibration())}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#1a1a22] bg-[#0a0a0e] px-3 py-1.5 font-mono text-xs text-zinc-400 transition hover:border-rose-500/50 hover:text-rose-300 disabled:opacity-50"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset Head 2
              </button>
            ) : (
              <span className="font-mono text-[10px] text-zinc-500">
                Mode A Rest Guard remains active
              </span>
            )}

            <div className="flex items-center gap-2">
              {cal.active ? (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void runCmd(() => abortCalibration())}
                  className="inline-flex items-center gap-1.5 rounded-md border border-rose-500/60 bg-rose-500/15 px-3.5 py-1.5 font-mono text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-50"
                >
                  <Square className="h-3.5 w-3.5" />
                  Abort Calibration
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={onClose}
                    className="rounded-md border border-[#1a1a22] bg-[#0a0a0e] px-3.5 py-1.5 font-mono text-xs text-zinc-300 transition hover:border-zinc-700"
                  >
                    Close
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void runCmd(() => startCalibration(phaseSec))}
                    className="inline-flex items-center gap-1.5 rounded-md border border-purple-400/70 bg-purple-500/20 px-4 py-1.5 font-mono text-xs font-semibold text-purple-100 transition hover:bg-purple-500/30 disabled:opacity-50"
                  >
                    <Play className="h-3.5 w-3.5" />
                    {isCalibrated ? "Recalibrate" : "Start Calibration"}
                  </button>
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

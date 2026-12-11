import { AlertTriangle, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { BrainStateMap } from "./components/BrainStateMap";
import { CalibrationModal } from "./components/CalibrationModal";
import { ControlBar } from "./components/ControlBar";
import { StateTimeline } from "./components/StateTimeline";
import { VirtualBeacon } from "./components/VirtualBeacon";
import { WaveformCanvas } from "./components/WaveformCanvas";
import { useTelemetry } from "./hooks/useTelemetry";
import { extractBenchmarkBadge } from "./utils/clinical";

export function App() {
  const {
    connectionStatus,
    telemetry,
    health,
    probHistory,
    embeddingTrail,
    eegBufferRef,
    refreshHealth,
  } = useTelemetry();

  const [calibrationOpen, setCalibrationOpen] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const handleActionError = useCallback((message: string) => {
    setActionError(message);
  }, []);

  useEffect(() => {
    if (!actionError) return;
    const timer = window.setTimeout(() => setActionError(null), 5000);
    return () => window.clearTimeout(timer);
  }, [actionError]);

  const benchmarkBadge = extractBenchmarkBadge(health?.benchmark);

  return (
    <div className="min-h-screen bg-black text-zinc-100">
      <div className="mx-auto flex max-w-[1600px] flex-col gap-3 px-4 py-3">
        <ControlBar
          connectionStatus={connectionStatus}
          telemetry={telemetry}
          health={health}
          onOpenCalibration={() => setCalibrationOpen(true)}
          onRefreshHealth={refreshHealth}
          onActionError={handleActionError}
        />

        {actionError ? (
          <div
            role="alert"
            className="flex items-center justify-between gap-3 rounded-md border border-rose-500/50 bg-rose-950/30 px-3.5 py-2 font-mono text-xs text-rose-200"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
              <span>{actionError}</span>
            </div>
            <button
              type="button"
              onClick={() => setActionError(null)}
              className="text-rose-300 hover:text-rose-100"
              aria-label="Dismiss error"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : null}

        <main className="grid grid-cols-1 gap-3 lg:grid-cols-12">
          <div className="lg:col-span-8">
            <WaveformCanvas
              eegBufferRef={eegBufferRef}
              telemetry={telemetry}
            />
          </div>

          <div className="lg:col-span-4">
            <VirtualBeacon
              telemetry={telemetry}
              onActionError={handleActionError}
            />
          </div>

          <div className="lg:col-span-8">
            <StateTimeline probHistory={probHistory} telemetry={telemetry} />
          </div>

          <div className="lg:col-span-4">
            <BrainStateMap
              referenceScatter={health?.reference_scatter ?? null}
              embeddingTrail={embeddingTrail}
              telemetry={telemetry}
            />
          </div>
        </main>

        <footer className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#1a1a22] bg-[#060608] px-4 py-2 text-[11px] text-zinc-500">
          <p className="leading-snug">
            Research prototype only — not a medical diagnostic device · Meta UBM
            weights licensed CC BY-NC 4.0 · Battery-isolated telemetry (IEC
            60601-1 principle) · Raw EEG stays local on edge.
          </p>

          {benchmarkBadge ? (
            <div className="inline-flex flex-wrap items-center gap-2 rounded border border-[#1a1a22] bg-[#0a0a0e] px-2.5 py-1 font-mono text-[11px] tabular-nums">
              <span className="text-zinc-500">
                Sleep-EDF{benchmarkBadge.nSubjects ? ` (n=${benchmarkBadge.nSubjects})` : ""}:
              </span>
              <span className="font-semibold text-emerald-300">
                UBM {(benchmarkBadge.ubmBalAcc * 100).toFixed(1)}%
              </span>
              {benchmarkBadge.fftBalAcc !== null ? (
                <>
                  <span className="text-zinc-600">vs</span>
                  <span className="text-zinc-400">
                    FFT {(benchmarkBadge.fftBalAcc * 100).toFixed(1)}%
                  </span>
                </>
              ) : null}
              {benchmarkBadge.deltaPts !== null ? (
                <span
                  className={
                    benchmarkBadge.deltaPts >= 0
                      ? "text-cyan-300"
                      : "text-amber-300"
                  }
                >
                  ({benchmarkBadge.deltaPts >= 0 ? "+" : ""}
                  {benchmarkBadge.deltaPts.toFixed(1)} pts)
                </span>
              ) : null}
            </div>
          ) : (
            <span className="font-mono text-[10px] text-zinc-600">
              UBM-{telemetry?.metrics.model_size ?? "xtiny"} ·{" "}
              {telemetry?.metrics.representation ?? "registers"}
            </span>
          )}
        </footer>
      </div>

      <CalibrationModal
        open={calibrationOpen}
        onClose={() => setCalibrationOpen(false)}
        telemetry={telemetry}
        health={health}
        onRefreshHealth={refreshHealth}
        onActionError={handleActionError}
      />
    </div>
  );
}

export default App;

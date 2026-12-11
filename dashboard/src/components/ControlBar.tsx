import {
  Activity,
  Cpu,
  Radio,
  SlidersHorizontal,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  setBeaconTarget,
  setMontage,
  setNotchHz,
  setSimState,
  setSourceMode,
} from "../api";
import {
  FALLBACK_MNI305_METERS,
  PRESET_MONTAGES,
  type ConnectionStatus,
  type HealthResponse,
  type MontagePresetKey,
  type NotchHz,
  type SimFault,
  type SimIntent,
  type SourceMode,
  type TelemetryMessage,
} from "../types";
import { formatMni305Coordinate, formatMontageKey } from "../utils/clinical";

interface ControlBarProps {
  connectionStatus: ConnectionStatus;
  telemetry: TelemetryMessage | null;
  health: HealthResponse | null;
  onOpenCalibration: () => void;
  onRefreshHealth: () => Promise<void>;
  onActionError: (message: string) => void;
}

const SOURCE_OPTIONS: { mode: SourceMode; label: string; badge: string }[] = [
  { mode: "live_udp", label: "Live Hardware UDP", badge: "UDP" },
  { mode: "sleep_replay_60x", label: "60x Overnight ICU Replay", badge: "60x" },
  { mode: "sim_silent_call", label: "Virtual Patient Sim", badge: "SIM" },
];

const MONTAGE_KEYS: MontagePresetKey[] = [
  "Fp1/Fp2",
  "F3/F4",
  "O1/O2",
  "Fpz/Pz",
];

const SIM_FAULTS: { key: Exclude<SimFault, null>; label: string }[] = [
  { key: "lead_off_flatline", label: "Lead-Off Flatline" },
  { key: "jaw_clench", label: "Jaw Clench" },
  { key: "blink_burst", label: "Blink Burst" },
];

function ConnectionBadge({ status }: { status: ConnectionStatus }) {
  switch (status) {
    case "connected":
      return (
        <span className="inline-flex items-center gap-1.5 rounded border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
          <Wifi className="h-3 w-3" />
          WS LIVE
        </span>
      );
    case "connecting":
    case "reconnecting":
      return (
        <span className="inline-flex items-center gap-1.5 rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-300">
          <Activity className="h-3 w-3 animate-pulse" />
          {status === "connecting" ? "CONNECTING" : "RECONNECTING"}
        </span>
      );
    case "offline":
      return (
        <span className="inline-flex items-center gap-1.5 rounded border border-rose-500/50 bg-rose-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-rose-300">
          <WifiOff className="h-3 w-3" />
          OFFLINE
        </span>
      );
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}

export function ControlBar({
  connectionStatus,
  telemetry,
  health,
  onOpenCalibration,
  onRefreshHealth,
  onActionError,
}: ControlBarProps) {
  const activeSource: SourceMode =
    telemetry?.source_mode ?? health?.source_mode ?? "live_udp";
  const activeMontage = telemetry?.beacon.montage ??
    health?.montage ?? ["Fp1", "Fp2"];
  const activeMontageKey = formatMontageKey(activeMontage);

  const [optimisticNotch, setOptimisticNotch] = useState<NotchHz | null>(null);
  const activeNotch: NotchHz =
    optimisticNotch ??
    (health && Math.round(health.notch_hz) === 60 ? 60 : 50);

  const [simIntent, setSimIntent] = useState<SimIntent>("calm");
  const [simFault, setSimFault] = useState<SimFault>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const [popoverOpen, setPopoverOpen] = useState(false);
  const [targetHost, setTargetHost] = useState(
    health?.beacon_target.host ?? "127.0.0.1",
  );
  const [targetPort, setTargetPort] = useState(
    String(health?.beacon_target.port ?? 5006),
  );
  const popoverRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (health?.beacon_target && !popoverOpen) {
      setTargetHost(health.beacon_target.host);
      setTargetPort(String(health.beacon_target.port));
    }
  }, [health?.beacon_target, popoverOpen]);

  useEffect(() => {
    if (health) {
      setOptimisticNotch(null);
    }
  }, [health]);

  useEffect(() => {
    if (!popoverOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (
        popoverRef.current &&
        !popoverRef.current.contains(e.target as Node)
      ) {
        setPopoverOpen(false);
      }
    };
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPopoverOpen(false);
    };
    document.addEventListener("mousedown", handleOutside);
    document.addEventListener("keydown", handleEsc);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      document.removeEventListener("keydown", handleEsc);
    };
  }, [popoverOpen]);

  const runAction = async (key: string, fn: () => Promise<void>) => {
    setBusyAction(key);
    try {
      await fn();
      await onRefreshHealth();
    } catch (err) {
      onActionError(
        err instanceof Error ? err.message : "Control command failed",
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleSourceSwitch = (mode: SourceMode) => {
    void runAction(`source-${mode}`, () => setSourceMode(mode));
  };

  const handleMontageSwitch = (preset: MontagePresetKey) => {
    const pair = PRESET_MONTAGES[preset];
    void runAction(`montage-${preset}`, () => setMontage(pair));
  };

  const handleNotchSwitch = (hz: NotchHz) => {
    setOptimisticNotch(hz);
    void runAction(`notch-${hz}`, () => setNotchHz(hz));
  };

  const handleSimUpdate = (intent: SimIntent, fault: SimFault) => {
    setSimIntent(intent);
    setSimFault(fault);
    void runAction("sim-state", () => setSimState({ intent, fault }));
  };

  const handleSaveTarget = (e: React.FormEvent) => {
    e.preventDefault();
    const portNum = Number.parseInt(targetPort, 10);
    if (!targetHost.trim() || !Number.isFinite(portNum) || portNum < 1 || portNum > 65535) {
      onActionError("Beacon UDP target requires a valid host and port (1–65535)");
      return;
    }
    void runAction("beacon-target", async () => {
      await setBeaconTarget({ host: targetHost.trim(), port: portNum });
      setPopoverOpen(false);
    });
  };

  // Use live MNI305 positions from UBM metrics or /api/health, fallback to known preset coords.
  const rawPositions =
    telemetry?.metrics.mni305_positions &&
    telemetry.metrics.mni305_positions.length >= 2
      ? telemetry.metrics.mni305_positions
      : health?.mni305_positions && health.mni305_positions.length >= 2
        ? health.mni305_positions
        : [
            FALLBACK_MNI305_METERS[activeMontage[0]] ?? [0, 0, 0],
            FALLBACK_MNI305_METERS[activeMontage[1]] ?? [0, 0, 0],
          ];

  const coord0 = formatMni305Coordinate(rawPositions[0]);
  const coord1 = formatMni305Coordinate(rawPositions[1]);

  const calState = telemetry?.calibration;
  const isCalibrated = telemetry?.beacon.calibrated ?? health?.calibrated ?? false;
  const cvAcc = calState?.cv_accuracy ?? health?.cv_accuracy ?? null;

  return (
    <header className="clinical-card rounded-lg">
      {/* Primary Instrument Control Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5">
        {/* Brand + Connection Status */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-full bg-cyan-400 shadow-[0_0_10px_#00f0ff]" />
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-[0.14em] text-zinc-100">
                  NEUROBEACON
                </h1>
                <span className="rounded border border-[#1a1a22] bg-[#0a0a0e] px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                  ICU WARD MONITOR
                </span>
              </div>
            </div>
          </div>
          <ConnectionBadge status={connectionStatus} />
        </div>

        {/* 1-Click Source Switcher */}
        <div
          className="flex flex-wrap items-center gap-1 rounded-md border border-[#1a1a22] bg-black p-1"
          role="group"
          aria-label="EEG Telemetry Source"
        >
          {SOURCE_OPTIONS.map((opt) => {
            const active = activeSource === opt.mode;
            return (
              <button
                key={opt.mode}
                type="button"
                disabled={busyAction !== null}
                onClick={() => handleSourceSwitch(opt.mode)}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                  active
                    ? "border border-cyan-500/50 bg-cyan-500/15 text-cyan-200"
                    : "border border-transparent text-zinc-400 hover:bg-[#0a0a0e] hover:text-zinc-200"
                }`}
              >
                <span className="font-mono text-[10px] opacity-75">
                  {opt.badge}
                </span>
                <span>{opt.label}</span>
              </button>
            );
          })}
        </div>

        {/* Right Controls: Notch, Calibrate Mode B, Beacon IP Target */}
        <div className="flex flex-wrap items-center gap-2">
          {/* 50 / 60 Hz Mains Notch Toggle */}
          <div
            className="inline-flex items-center rounded-md border border-[#1a1a22] bg-black p-0.5 font-mono text-[11px]"
            role="group"
            aria-label="Mains Notch Filter"
          >
            <span className="px-2 text-[10px] text-zinc-500">NOTCH</span>
            {([50, 60] as const).map((hz) => {
              const active = activeNotch === hz;
              return (
                <button
                  key={hz}
                  type="button"
                  onClick={() => handleNotchSwitch(hz)}
                  className={`rounded px-2 py-1 transition-colors tabular-nums ${
                    active
                      ? "bg-[#14141d] text-zinc-100 border border-zinc-700/80"
                      : "text-zinc-500 hover:text-zinc-300 border border-transparent"
                  }`}
                >
                  {hz} Hz
                </button>
              );
            })}
          </div>

          {/* Calibrate Mode B Button */}
          <button
            type="button"
            onClick={onOpenCalibration}
            className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
              calState?.active
                ? "border-purple-400/70 bg-purple-500/15 text-purple-200"
                : isCalibrated
                  ? "border-emerald-500/45 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/15"
                  : "border-[#1a1a22] bg-[#0a0a0e] text-zinc-200 hover:border-purple-500/50 hover:text-purple-200"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            {calState?.active ? (
              <span className="tabular-nums">
                CALIBRATING ({Math.ceil(calState.remaining_sec)}s)
              </span>
            ) : isCalibrated ? (
              <span className="tabular-nums">
                Mode B Calibrated
                {cvAcc !== null ? ` · ${(cvAcc * 100).toFixed(0)}%` : ""}
              </span>
            ) : (
              <span>Calibrate Mode B</span>
            )}
          </button>

          {/* Compact Hardware Beacon Target IP Popover */}
          <div className="relative" ref={popoverRef}>
            <button
              type="button"
              onClick={() => setPopoverOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#1a1a22] bg-[#0a0a0e] px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 tabular-nums"
              title="Configure physical ESP32 Beacon UDP target"
            >
              <Radio className="h-3.5 w-3.5 text-zinc-400" />
              <span>
                {health?.beacon_target.host ?? targetHost}:
                {health?.beacon_target.port ?? targetPort}
              </span>
            </button>

            {popoverOpen ? (
              <div className="absolute right-0 top-full z-40 mt-2 w-72 rounded-lg border border-[#242430] bg-[#060608] p-3.5 shadow-[0_18px_45px_rgba(0,0,0,0.92)]">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
                    ESP32 Beacon UDP Target
                  </span>
                  <button
                    type="button"
                    onClick={() => setPopoverOpen(false)}
                    className="text-zinc-500 hover:text-zinc-200"
                    aria-label="Close beacon target popover"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>

                <form onSubmit={handleSaveTarget} className="space-y-2.5">
                  <div>
                    <label className="mb-1 block font-mono text-[10px] text-zinc-500">
                      HOST / IP
                    </label>
                    <input
                      type="text"
                      value={targetHost}
                      onChange={(e) => setTargetHost(e.target.value)}
                      className="w-full rounded border border-[#1a1a22] bg-black px-2.5 py-1.5 font-mono text-xs text-zinc-100 focus:border-cyan-500/60 focus:outline-none"
                      placeholder="127.0.0.1"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block font-mono text-[10px] text-zinc-500">
                      UDP PORT
                    </label>
                    <input
                      type="number"
                      min={1}
                      max={65535}
                      value={targetPort}
                      onChange={(e) => setTargetPort(e.target.value)}
                      className="w-full rounded border border-[#1a1a22] bg-black px-2.5 py-1.5 font-mono text-xs text-zinc-100 tabular-nums focus:border-cyan-500/60 focus:outline-none"
                      placeholder="5006"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={busyAction === "beacon-target"}
                    className="w-full rounded border border-cyan-500/50 bg-cyan-500/15 py-1.5 font-mono text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-50"
                  >
                    Apply UDP Target
                  </button>
                </form>
              </div>
            ) : null}
          </div>
        </div>
      </div>

      {/* Montage Hot-Swapper + Live MNI305 3D Coordinates Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#1a1a22] bg-[#0a0a0e] px-4 py-2">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400">
            <Cpu className="h-3.5 w-3.5 text-cyan-400/80" />
            <span>UBM Spatial Montage:</span>
          </div>

          <div
            className="inline-flex items-center rounded border border-[#1a1a22] bg-black p-0.5 font-mono text-[11px]"
            role="group"
            aria-label="Electrode Montage Preset"
          >
            {MONTAGE_KEYS.map((key) => {
              const active = activeMontageKey === key;
              return (
                <button
                  key={key}
                  type="button"
                  disabled={busyAction !== null}
                  onClick={() => handleMontageSwitch(key)}
                  className={`rounded px-2.5 py-0.5 transition-colors ${
                    active
                      ? "border border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                      : "border border-transparent text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {key}
                </button>
              );
            })}
          </div>
        </div>

        {/* Real 3D MNI305 Coordinates in mm and m sent into UBM */}
        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
          <span className="text-[10px] uppercase tracking-wider text-zinc-500">
            MNI305 → UBM
          </span>
          <span className="text-zinc-300">
            <strong className="text-emerald-400">{activeMontage[0]}</strong>{" "}
            {coord0.mm}{" "}
            <span className="text-zinc-500">/ {coord0.meters}</span>
          </span>
          <span className="text-zinc-600">|</span>
          <span className="text-zinc-300">
            <strong className="text-indigo-400">{activeMontage[1]}</strong>{" "}
            {coord1.mm}{" "}
            <span className="text-zinc-500">/ {coord1.meters}</span>
          </span>
        </div>
      </div>

      {/* Virtual Patient Simulator Quick Controls (active in sim_silent_call) */}
      {activeSource === "sim_silent_call" ? (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-cyan-500/25 bg-[#040609] px-4 py-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-[10px] font-semibold uppercase tracking-widest text-cyan-300">
              Virtual Patient Sim Controls
            </span>

            <div className="inline-flex items-center gap-1 rounded border border-[#1a1a22] bg-black p-0.5 font-mono text-[11px]">
              <button
                type="button"
                onClick={() => handleSimUpdate("calm", simFault)}
                className={`rounded px-2.5 py-0.5 transition-colors ${
                  simIntent === "calm"
                    ? "border border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                    : "border border-transparent text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Calm Rest
              </button>
              <button
                type="button"
                onClick={() => handleSimUpdate("effort", simFault)}
                className={`rounded px-2.5 py-0.5 transition-colors ${
                  simIntent === "effort"
                    ? "border border-cyan-400/60 bg-cyan-400/20 text-cyan-200"
                    : "border border-transparent text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Focused Effort
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
            <span className="text-[10px] text-zinc-500">FAULT INJECTION:</span>
            {SIM_FAULTS.map((f) => {
              const active = simFault === f.key;
              return (
                <button
                  key={f.key}
                  type="button"
                  onClick={() => handleSimUpdate(simIntent, f.key)}
                  className={`rounded border px-2 py-0.5 transition-colors ${
                    active
                      ? "border-rose-500/70 bg-rose-500/20 text-rose-200"
                      : "border-[#1a1a22] bg-[#0a0a0e] text-zinc-400 hover:border-rose-500/40 hover:text-rose-300"
                  }`}
                >
                  {f.label}
                </button>
              );
            })}
            <button
              type="button"
              onClick={() => handleSimUpdate(simIntent, null)}
              className={`rounded border px-2 py-0.5 transition-colors ${
                simFault === null
                  ? "border-zinc-700 bg-zinc-900 text-zinc-300"
                  : "border-emerald-500/50 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20"
              }`}
            >
              Clear Fault
            </button>
          </div>
        </div>
      ) : null}
    </header>
  );
}

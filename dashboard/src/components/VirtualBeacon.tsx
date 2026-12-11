import { Bell, Check, Volume2, VolumeX } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { acknowledgeCall } from "../api";
import type { BeaconMode, TelemetryMessage } from "../types";
import { BEACON_MODE_THEMES } from "../utils/clinical";

interface VirtualBeaconProps {
  telemetry: TelemetryMessage | null;
  onActionError?: (message: string) => void;
}

const LED_COUNT = 12;
const RING_CX = 100;
const RING_CY = 100;
const RING_RADIUS = 64;

interface LedStyle {
  color: string;
  opacity: number;
}

function getLedColor(mode: BeaconMode, index: number): LedStyle {
  switch (mode) {
    case "PROTECTED_REST":
      return {
        color: index % 2 === 0 ? "#ffb020" : "#2563eb",
        opacity: index % 2 === 0 ? 0.94 : 0.85,
      };
    case "AWAKE":
      return { color: "#10b981", opacity: 0.88 };
    case "CALL_ASSIST":
      return { color: "#00f0ff", opacity: 1.0 };
    case "SIGNAL_LOOSE":
      return { color: "#ff2a5f", opacity: 0.95 };
    case "CALIBRATING": {
      const trailOpacities = [
        1.0, 0.82, 0.62, 0.42, 0.25, 0.14, 0.1, 0.1, 0.14, 0.25, 0.42, 0.65,
      ];
      return { color: "#a855f7", opacity: trailOpacities[index] ?? 0.2 };
    }
    default: {
      const _exhaustive: never = mode;
      return _exhaustive;
    }
  }
}

function getRingAnimationClass(mode: BeaconMode): string {
  switch (mode) {
    case "PROTECTED_REST":
      return "animate-rest-breath";
    case "CALL_ASSIST":
      return "animate-call-pulse";
    case "SIGNAL_LOOSE":
      return "animate-signal-blink";
    case "CALIBRATING":
      return "animate-ring-rotate";
    case "AWAKE":
      return "";
    default: {
      const _exhaustive: never = mode;
      return _exhaustive;
    }
  }
}

function playTwoToneChime(ctx: AudioContext): void {
  const now = ctx.currentTime;
  const playTone = (freq: number, startOffset: number, duration: number) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(freq, now + startOffset);
    gain.gain.setValueAtTime(0.0001, now + startOffset);
    gain.gain.exponentialRampToValueAtTime(0.075, now + startOffset + 0.03);
    gain.gain.exponentialRampToValueAtTime(
      0.0001,
      now + startOffset + duration,
    );
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now + startOffset);
    osc.stop(now + startOffset + duration + 0.02);
  };

  playTone(587.33, 0.0, 0.22); // D5
  playTone(880.0, 0.18, 0.34); // A5
}

export function VirtualBeacon({
  telemetry,
  onActionError,
}: VirtualBeaconProps) {
  const mode: BeaconMode = telemetry?.beacon.mode ?? "AWAKE";
  const theme = BEACON_MODE_THEMES[mode];
  const confidencePct = telemetry
    ? Math.round(Math.max(0, Math.min(1, telemetry.beacon.confidence)) * 100)
    : 0;
  const montageLabel = telemetry
    ? `${telemetry.beacon.montage[0]}/${telemetry.beacon.montage[1]}`
    : "Fp1/Fp2";

  const [audioEnabled, setAudioEnabled] = useState(false);
  const [acknowledging, setAcknowledging] = useState(false);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const prevModeRef = useRef<BeaconMode | null>(null);

  const ledPositions = useMemo(() => {
    return Array.from({ length: LED_COUNT }, (_, idx) => {
      const angleRad = ((idx * 360) / LED_COUNT - 90) * (Math.PI / 180);
      return {
        idx,
        x: RING_CX + RING_RADIUS * Math.cos(angleRad),
        y: RING_CY + RING_RADIUS * Math.sin(angleRad),
      };
    });
  }, []);

  const toggleAudio = useCallback(async () => {
    if (audioEnabled) {
      setAudioEnabled(false);
      return;
    }
    try {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!AudioCtor) return;
      if (!audioCtxRef.current) {
        audioCtxRef.current = new AudioCtor();
      }
      if (audioCtxRef.current.state === "suspended") {
        await audioCtxRef.current.resume();
      }
      setAudioEnabled(true);
      playTwoToneChime(audioCtxRef.current);
    } catch {
      setAudioEnabled(false);
    }
  }, [audioEnabled]);

  useEffect(() => {
    const prevMode = prevModeRef.current;
    prevModeRef.current = mode;
    if (!audioEnabled || !audioCtxRef.current) return;

    if (mode === "CALL_ASSIST" && prevMode !== "CALL_ASSIST") {
      playTwoToneChime(audioCtxRef.current);
    }

    if (mode === "CALL_ASSIST") {
      const interval = window.setInterval(() => {
        if (audioCtxRef.current) {
          playTwoToneChime(audioCtxRef.current);
        }
      }, 6000);
      return () => window.clearInterval(interval);
    }
    return undefined;
  }, [audioEnabled, mode]);

  useEffect(() => {
    return () => {
      if (audioCtxRef.current) {
        void audioCtxRef.current.close();
        audioCtxRef.current = null;
      }
    };
  }, []);

  const handleAcknowledge = async () => {
    if (acknowledging) return;
    setAcknowledging(true);
    try {
      await acknowledgeCall();
    } catch (err) {
      onActionError?.(
        err instanceof Error ? err.message : "Failed to acknowledge call",
      );
    } finally {
      setAcknowledging(false);
    }
  };

  const ringAnimClass = getRingAnimationClass(mode);
  const isCallAssist = mode === "CALL_ASSIST";
  const isOnline = telemetry !== null;

  return (
    <section
      className={`clinical-card flex flex-col justify-between rounded-lg transition-shadow duration-300 ${
        isCallAssist ? "animate-call-halo border-cyan-400/70" : ""
      }`}
    >
      <div className="flex items-center justify-between border-b border-[#1a1a22] bg-[#060608] px-4 py-2.5">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-400">
            Hallway Beacon Twin
          </span>
          <span className="font-mono text-[10px] text-zinc-500">
            ESP32 · WS2812B
          </span>
        </div>

        <button
          type="button"
          onClick={() => void toggleAudio()}
          className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] transition-colors ${
            audioEnabled
              ? "border-cyan-500/50 bg-cyan-500/10 text-cyan-300"
              : "border-[#1a1a22] bg-[#0a0a0e] text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
          }`}
          title={
            audioEnabled
              ? "Mute 2-tone call chime"
              : "Enable soft 2-tone call chime"
          }
        >
          {audioEnabled ? (
            <Volume2 className="h-3.5 w-3.5" />
          ) : (
            <VolumeX className="h-3.5 w-3.5" />
          )}
          <span>{audioEnabled ? "CHIME ON" : "CHIME MUTED"}</span>
        </button>
      </div>

      <div className="flex flex-1 flex-col items-center justify-between gap-3 px-4 py-3">
        {/* Matte black enclosure + 12-LED NeoPixel ring */}
        <div className="relative flex items-center justify-center">
          <svg
            viewBox="0 0 200 200"
            className="h-[168px] w-[168px] select-none"
            role="img"
            aria-label={`Hallway Beacon Ring status: ${theme.shortLabel}`}
          >
            <defs>
              <filter
                id="neopixel-bloom"
                x="-60%"
                y="-60%"
                width="220%"
                height="220%"
              >
                <feGaussianBlur stdDeviation="4.2" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>

              <radialGradient id="beacon-ambient" cx="50%" cy="50%" r="50%">
                <stop
                  offset="35%"
                  stopColor={theme.primaryHex}
                  stopOpacity={isOnline ? 0.22 : 0.04}
                />
                <stop
                  offset="75%"
                  stopColor={theme.secondaryHex}
                  stopOpacity={isOnline ? 0.1 : 0.01}
                />
                <stop offset="100%" stopColor="#000000" stopOpacity="0" />
              </radialGradient>

              <radialGradient id="enclosure-body" cx="50%" cy="35%" r="65%">
                <stop offset="0%" stopColor="#121218" />
                <stop offset="70%" stopColor="#060608" />
                <stop offset="100%" stopColor="#020203" />
              </radialGradient>
            </defs>

            {/* Ambient state bloom */}
            <circle
              cx={RING_CX}
              cy={RING_CY}
              r="95"
              fill="url(#beacon-ambient)"
              className={isOnline ? ringAnimClass : ""}
            />

            {/* Outer matte black machined bezel */}
            <circle
              cx={RING_CX}
              cy={RING_CY}
              r="86"
              fill="url(#enclosure-body)"
              stroke="#1f1f2a"
              strokeWidth="1.5"
            />

            {/* Diffuser ring track */}
            <circle
              cx={RING_CX}
              cy={RING_CY}
              r={RING_RADIUS}
              fill="none"
              stroke="#14141c"
              strokeWidth="18"
            />
            <circle
              cx={RING_CX}
              cy={RING_CY}
              r={RING_RADIUS}
              fill="none"
              stroke="#1d1d28"
              strokeWidth="1"
            />

            {/* Inner hub housing */}
            <circle
              cx={RING_CX}
              cy={RING_CY}
              r="45"
              fill="#030305"
              stroke="#1a1a22"
              strokeWidth="1"
            />

            {/* 12 WS2812B LEDs */}
            <g
              className={isOnline ? ringAnimClass : ""}
              style={{ transformOrigin: `${RING_CX}px ${RING_CY}px` }}
            >
              {ledPositions.map(({ idx, x, y }) => {
                const led = isOnline
                  ? getLedColor(mode, idx)
                  : { color: "#272732", opacity: 0.35 };
                return (
                  <g key={idx}>
                    {/* SMD package housing */}
                    <rect
                      x={x - 5.5}
                      y={y - 5.5}
                      width="11"
                      height="11"
                      rx="2.5"
                      fill="#0a0a10"
                      stroke="#1f1f2a"
                      strokeWidth="0.8"
                    />
                    {/* Luminous emitter die */}
                    <circle
                      cx={x}
                      cy={y}
                      r="4.2"
                      fill={led.color}
                      fillOpacity={led.opacity}
                      filter={isOnline ? "url(#neopixel-bloom)" : undefined}
                    />
                    <circle
                      cx={x}
                      cy={y}
                      r="1.7"
                      fill="#ffffff"
                      fillOpacity={isOnline ? led.opacity * 0.72 : 0.1}
                    />
                  </g>
                );
              })}
            </g>

            {/* Center hub readout */}
            <text
              x={RING_CX}
              y={RING_CY - 8}
              textAnchor="middle"
              className="fill-zinc-500 font-mono text-[8px] tracking-[0.18em]"
            >
              CONFIDENCE
            </text>
            <text
              x={RING_CX}
              y={RING_CY + 10}
              textAnchor="middle"
              fill={isOnline ? theme.primaryHex : "#525264"}
              className="font-mono text-[19px] font-bold tabular-nums"
            >
              {isOnline ? `${confidencePct}%` : "--%"}
            </text>
            <text
              x={RING_CX}
              y={RING_CY + 24}
              textAnchor="middle"
              className="fill-zinc-500 font-mono text-[8px] tabular-nums"
            >
              SEQ #{telemetry?.beacon.seq ?? 0}
            </text>
          </svg>
        </div>

        {/* Recessed 0.96" SSD1306 Monochrome OLED Panel */}
        <div className="w-full rounded-md border border-[#1a1a22] bg-[#040406] p-1.5">
          <div className="oled-glass rounded px-3 py-2.5 font-mono">
            <div className="flex items-center justify-between border-b border-cyan-500/20 pb-1 text-[10px] text-cyan-200/70 tabular-nums">
              <span>SSD1306 · {montageLabel}</span>
              <span>
                {telemetry?.beacon.calibrated ? "MODE-B CAL" : "MODE-A ONLY"}
              </span>
            </div>

            <div className="mt-1.5 flex items-baseline justify-between gap-2">
              <span
                className="text-sm font-bold tracking-wider"
                style={{ color: isOnline ? theme.primaryHex : "#71717a" }}
              >
                {theme.shortLabel}
              </span>
              <span className="text-xs text-cyan-100 tabular-nums">
                {isOnline ? `${confidencePct}%` : "--%"}
              </span>
            </div>

            <div className="mt-1 flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-zinc-100">
                {isOnline ? theme.clinicalAction : "Waiting for beacon link"}
              </span>
              <span className="text-[10px] text-zinc-400">
                {isOnline ? theme.oledSubline : "OFFLINE"}
              </span>
            </div>
          </div>
        </div>

        {/* Nurse Acknowledge Call Action */}
        {isCallAssist ? (
          <button
            type="button"
            onClick={() => void handleAcknowledge()}
            disabled={acknowledging}
            className="flex w-full items-center justify-center gap-2 rounded-md border border-cyan-300/80 bg-cyan-400/20 px-3 py-2 font-mono text-xs font-semibold uppercase tracking-wider text-cyan-100 transition hover:bg-cyan-400/30 disabled:opacity-50"
          >
            {acknowledging ? (
              <span>Clearing Beacon...</span>
            ) : (
              <>
                <Bell className="h-3.5 w-3.5 animate-pulse" />
                <span>Acknowledge Call</span>
                <Check className="h-3.5 w-3.5" />
              </>
            )}
          </button>
        ) : (
          <div className="flex w-full items-center justify-between rounded border border-[#1a1a22] bg-[#0a0a0e] px-3 py-1.5 font-mono text-[11px] text-zinc-400 tabular-nums">
            <span>LATCH: {telemetry?.beacon.latch_count ?? 0}/2</span>
            <span>
              P(SLP):{" "}
              <strong className="text-amber-300">
                {telemetry ? telemetry.beacon.p_asleep.toFixed(2) : "--"}
              </strong>{" "}
              · P(CALL):{" "}
              <strong className="text-cyan-300">
                {telemetry ? telemetry.beacon.p_call.toFixed(2) : "--"}
              </strong>
            </span>
          </div>
        )}
      </div>
    </section>
  );
}

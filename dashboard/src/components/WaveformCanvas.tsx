import { useEffect, useRef } from "react";
import type { ArtifactStatus, TelemetryMessage } from "../types";
import { normalizeBufferFill } from "../utils/clinical";
import type { EegTraceBuffer } from "../utils/eegBuffer";

interface WaveformCanvasProps {
  eegBufferRef: React.RefObject<EegTraceBuffer>;
  telemetry: TelemetryMessage | null;
}

const LANE_HALF_RANGE_UV = 85;
const REF_TICK_UV = 50;
const CH1_COLOR = "#10b981";
const CH2_COLOR = "#818cf8";

function getContactBadge(artifact: ArtifactStatus | undefined): {
  label: string;
  detail: string | null;
  className: string;
  blink: boolean;
} {
  if (!artifact) {
    return {
      label: "STANDBY",
      detail: null,
      className: "border-[#1a1a22] bg-[#0a0a0e] text-zinc-400",
      blink: false,
    };
  }
  if (artifact.ok) {
    return {
      label: "GOOD",
      detail: null,
      className: "border-emerald-500/45 bg-emerald-500/10 text-emerald-300",
      blink: false,
    };
  }
  if (
    artifact.flatline ||
    artifact.reason === "flatline" ||
    artifact.reason === "non_finite"
  ) {
    return {
      label: "LEAD OFF",
      detail: artifact.reason,
      className: "border-rose-500/70 bg-rose-500/15 text-rose-300",
      blink: true,
    };
  }
  return {
    label: "ARTIFACT",
    detail: artifact.reason,
    className: "border-rose-500/60 bg-rose-500/15 text-rose-300",
    blink: false,
  };
}

function drawLaneGrid(
  ctx: CanvasRenderingContext2D,
  width: number,
  top: number,
  laneHeight: number,
  channelLabel: string,
  color: string,
): void {
  const midY = top + laneHeight / 2;
  const pxPerUv = (laneHeight * 0.44) / LANE_HALF_RANGE_UV;
  const plus50Y = midY - REF_TICK_UV * pxPerUv;
  const minus50Y = midY + REF_TICK_UV * pxPerUv;

  ctx.save();

  // Baseline 0 uV
  ctx.strokeStyle = "#161620";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, Math.round(midY) + 0.5);
  ctx.lineTo(width, Math.round(midY) + 0.5);
  ctx.stroke();

  // +/-50 uV calibration dashed lines
  ctx.strokeStyle = "#1f1f2b";
  ctx.setLineDash([3, 4]);
  ctx.beginPath();
  ctx.moveTo(0, plus50Y);
  ctx.lineTo(width, plus50Y);
  ctx.moveTo(0, minus50Y);
  ctx.lineTo(width, minus50Y);
  ctx.stroke();
  ctx.setLineDash([]);

  // Scale annotations
  ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
  ctx.fillStyle = "#525264";
  ctx.textBaseline = "middle";
  ctx.fillText("+50 µV", 8, plus50Y);
  ctx.fillText("0", 8, midY);
  ctx.fillText("-50 µV", 8, minus50Y);

  // Channel watermark badge
  ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
  ctx.fillStyle = color;
  ctx.textBaseline = "top";
  ctx.fillText(channelLabel, width - 38, top + 8);

  ctx.restore();
}

function drawTrace(
  ctx: CanvasRenderingContext2D,
  samples: Float32Array,
  filled: number,
  width: number,
  top: number,
  laneHeight: number,
  color: string,
  glowColor: string,
): void {
  const capacity = samples.length;
  if (capacity < 2 || filled < 2) return;

  const midY = top + laneHeight / 2;
  const pxPerUv = (laneHeight * 0.44) / LANE_HALF_RANGE_UV;
  const startIdx = Math.max(0, capacity - filled);
  const leftMargin = 54;
  const plotWidth = Math.max(20, width - leftMargin - 8);

  ctx.save();
  ctx.beginPath();
  ctx.rect(leftMargin, top + 2, plotWidth, laneHeight - 4);
  ctx.clip();

  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.shadowColor = glowColor;
  ctx.shadowBlur = 7;

  ctx.beginPath();
  const denom = capacity - 1;
  for (let i = startIdx; i < capacity; i++) {
    const x = leftMargin + (i / denom) * plotWidth;
    const rawUv = samples[i] ?? 0;
    const clampedUv = Math.max(
      -LANE_HALF_RANGE_UV * 1.15,
      Math.min(LANE_HALF_RANGE_UV * 1.15, rawUv),
    );
    const y = midY - clampedUv * pxPerUv;
    if (i === startIdx) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
  ctx.restore();
}

export function WaveformCanvas({
  eegBufferRef,
  telemetry,
}: WaveformCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    let cssWidth = container.clientWidth;
    let cssHeight = container.clientHeight;
    let rafId = 0;

    const syncCanvasSize = () => {
      const rect = container.getBoundingClientRect();
      cssWidth = Math.max(1, Math.floor(rect.width));
      cssHeight = Math.max(1, Math.floor(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.floor(cssWidth * dpr);
      const targetH = Math.floor(cssHeight * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
    };

    syncCanvasSize();
    const observer = new ResizeObserver(syncCanvasSize);
    observer.observe(container);

    const renderFrame = () => {
      const ctx = canvas.getContext("2d");
      if (ctx && cssWidth > 0 && cssHeight > 0) {
        const dpr = canvas.width / cssWidth;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        // Vanta black background
        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, cssWidth, cssHeight);

        const buf = eegBufferRef.current;
        const leftMargin = 54;
        const plotWidth = Math.max(20, cssWidth - leftMargin - 8);
        const secondsWindow = buf.capacity / (buf.sfreq || 200);

        // 1-second vertical grid lines
        ctx.strokeStyle = "#12121a";
        ctx.lineWidth = 1;
        for (let s = 0; s <= Math.floor(secondsWindow); s++) {
          const x =
            Math.round(leftMargin + (s / secondsWindow) * plotWidth) + 0.5;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, cssHeight);
          ctx.stroke();
        }

        const halfH = cssHeight / 2;
        // Lane divider
        ctx.strokeStyle = "#1a1a22";
        ctx.beginPath();
        ctx.moveTo(0, Math.round(halfH) + 0.5);
        ctx.lineTo(cssWidth, Math.round(halfH) + 0.5);
        ctx.stroke();

        const [ch1Name, ch2Name] = buf.channels;
        drawLaneGrid(ctx, cssWidth, 0, halfH, ch1Name, CH1_COLOR);
        drawLaneGrid(ctx, cssWidth, halfH, halfH, ch2Name, CH2_COLOR);

        if (buf.filled >= 2) {
          drawTrace(
            ctx,
            buf.ch1,
            buf.filled,
            cssWidth,
            0,
            halfH,
            CH1_COLOR,
            "rgba(16, 185, 129, 0.45)",
          );
          drawTrace(
            ctx,
            buf.ch2,
            buf.filled,
            cssWidth,
            halfH,
            halfH,
            CH2_COLOR,
            "rgba(129, 140, 248, 0.42)",
          );
        } else {
          ctx.font = '500 12px "JetBrains Mono", ui-monospace, monospace';
          ctx.fillStyle = "#525264";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(
            "AWAITING 200 HZ EEG STREAM",
            cssWidth / 2,
            cssHeight / 2,
          );
          ctx.textAlign = "left";
        }
      }

      rafId = window.requestAnimationFrame(renderFrame);
    };

    rafId = window.requestAnimationFrame(renderFrame);

    return () => {
      observer.disconnect();
      window.cancelAnimationFrame(rafId);
    };
  }, [eegBufferRef]);

  const artifact = telemetry?.artifact;
  const metrics = telemetry?.metrics;
  const badge = getContactBadge(artifact);
  const montage = telemetry?.beacon.montage ?? eegBufferRef.current.channels;
  const p2pCh1 = artifact?.p2p_uv[0];
  const p2pCh2 = artifact?.p2p_uv[1];
  const fillRatio = normalizeBufferFill(metrics?.buffer_fill ?? 0);
  const fillPct = Math.round(fillRatio * 100);
  const packetRate = metrics?.packet_rate_hz ?? 0;
  const dropped = metrics?.dropped_packets ?? 0;
  const inferenceMs = metrics?.inference_ms ?? 0;
  const modelSize = metrics?.model_size ?? "xtiny";

  return (
    <section className="clinical-card flex flex-col rounded-lg overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1a1a22] bg-[#060608] px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-400">
              2-Ch EEG Monitor
            </span>
            <span className="font-mono text-[11px] text-zinc-500 tabular-nums">
              200 Hz · 8.0s
            </span>
          </div>

          <span
            className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] font-semibold tracking-wider ${badge.className} ${badge.blink ? "animate-signal-blink" : ""}`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                artifact?.ok
                  ? "bg-emerald-400"
                  : artifact
                    ? "bg-rose-400"
                    : "bg-zinc-500"
              }`}
            />
            {badge.label}
            {badge.detail ? (
              <span className="text-[10px] font-normal opacity-80">
                ({badge.detail})
              </span>
            ) : null}
          </span>

          <div className="flex items-center gap-2.5 font-mono text-[11px] tabular-nums">
            <span className="inline-flex items-center gap-1.5 text-zinc-300">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              {montage[0]}
              <span className="text-zinc-500">
                {p2pCh1 !== undefined ? `${p2pCh1.toFixed(1)} µV` : "-- µV"}
              </span>
            </span>
            <span className="inline-flex items-center gap-1.5 text-zinc-300">
              <span className="h-2 w-2 rounded-full bg-indigo-400" />
              {montage[1]}
              <span className="text-zinc-500">
                {p2pCh2 !== undefined ? `${p2pCh2.toFixed(1)} µV` : "-- µV"}
              </span>
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
          <div className="flex items-center gap-1.5 text-zinc-400">
            <span className="text-zinc-500">PKT</span>
            <span className="text-zinc-200">{packetRate.toFixed(1)} Hz</span>
            {dropped > 0 ? (
              <span className="rounded border border-rose-500/40 bg-rose-500/10 px-1 text-[10px] text-rose-300">
                -{dropped} drop
              </span>
            ) : null}
          </div>

          <div className="flex items-center gap-2">
            <span className="text-zinc-500">BUF</span>
            <div className="h-1.5 w-16 overflow-hidden rounded-full bg-[#12121a] border border-[#1a1a22]">
              <div
                className="h-full bg-emerald-400 transition-all duration-200"
                style={{ width: `${fillPct}%` }}
              />
            </div>
            <span className="w-8 text-right text-zinc-300">{fillPct}%</span>
          </div>

          <span className="rounded border border-[#1a1a22] bg-[#0a0a0e] px-2 py-0.5 text-zinc-200">
            UBM-{modelSize}{" "}
            <span className="text-cyan-300">
              {inferenceMs > 0 ? `${inferenceMs.toFixed(0)} ms` : "-- ms"}
            </span>
          </span>
        </div>
      </div>

      <div
        ref={containerRef}
        className="relative h-[265px] w-full bg-black xl:h-[295px]"
      >
        <canvas ref={canvasRef} className="block h-full w-full" />
        <div className="pointer-events-none absolute bottom-1.5 right-3 font-mono text-[10px] text-zinc-600 tabular-nums">
          Scale ±50 µV ref · 1s/div
        </div>
      </div>
    </section>
  );
}

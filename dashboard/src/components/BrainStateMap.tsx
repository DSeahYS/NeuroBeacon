import { useMemo } from "react";
import type {
  BeaconMode,
  EmbeddingPoint,
  ReferenceScatter,
  TelemetryMessage,
} from "../types";
import { BEACON_MODE_THEMES } from "../utils/clinical";

interface BrainStateMapProps {
  referenceScatter: ReferenceScatter | null;
  embeddingTrail: EmbeddingPoint[];
  telemetry: TelemetryMessage | null;
}

const SVG_W = 360;
const SVG_H = 210;
const PAD = 18;

interface Bounds {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

function computeBounds(
  scatter: ReferenceScatter | null,
  trail: EmbeddingPoint[],
): Bounds {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  if (scatter) {
    for (const [x, y] of scatter.points) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  for (const pt of trail) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }

  if (!Number.isFinite(minX)) {
    return { minX: -3, maxX: 3, minY: -3, maxY: 3 };
  }

  const spanX = Math.max(0.5, maxX - minX);
  const spanY = Math.max(0.5, maxY - minY);
  const padX = spanX * 0.14;
  const padY = spanY * 0.14;

  return {
    minX: minX - padX,
    maxX: maxX + padX,
    minY: minY - padY,
    maxY: maxY + padY,
  };
}

export function BrainStateMap({
  referenceScatter,
  embeddingTrail,
  telemetry,
}: BrainStateMapProps) {
  const bounds = useMemo(
    () => computeBounds(referenceScatter, embeddingTrail),
    [referenceScatter, embeddingTrail],
  );

  const project = (x: number, y: number): [number, number] => {
    const nx = (x - bounds.minX) / Math.max(1e-6, bounds.maxX - bounds.minX);
    const ny = (y - bounds.minY) / Math.max(1e-6, bounds.maxY - bounds.minY);
    const px = PAD + nx * (SVG_W - 2 * PAD);
    const py = SVG_H - PAD - ny * (SVG_H - 2 * PAD);
    return [px, py];
  };

  const latest = embeddingTrail[embeddingTrail.length - 1] ?? null;
  const currentMode: BeaconMode = telemetry?.beacon.mode ?? latest?.mode ?? "AWAKE";
  const activeColor = BEACON_MODE_THEMES[currentMode].primaryHex;

  const [zeroX, zeroY] = project(0, 0);
  const showZeroX = zeroX >= PAD && zeroX <= SVG_W - PAD;
  const showZeroY = zeroY >= PAD && zeroY <= SVG_H - PAD;

  const projectedTrail = embeddingTrail.map((pt) => {
    const [px, py] = project(pt.x, pt.y);
    return { ...pt, px, py };
  });

  const hasData =
    (referenceScatter !== null && referenceScatter.points.length > 0) ||
    projectedTrail.length > 0;

  return (
    <section className="clinical-card flex flex-col justify-between rounded-lg overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1a1a22] bg-[#060608] px-4 py-2.5">
        <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-400">
          2D Brain-State PCA Map
        </span>

        <div className="flex items-center gap-3 font-mono text-[10px] text-zinc-400">
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-emerald-400/75" />
            Wake
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-400/75" />
            Sleep
          </span>
          <span className="inline-flex items-center gap-1">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: activeColor }}
            />
            Live
          </span>
        </div>
      </div>

      <div className="relative h-[196px] w-full bg-black">
        <svg
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="h-full w-full"
          role="img"
          aria-label="2D PCA projection of Sleep-EDF reference cloud and live patient trajectory"
        >
          <defs>
            <filter
              id="live-dot-glow"
              x="-100%"
              y="-100%"
              width="300%"
              height="300%"
            >
              <feGaussianBlur stdDeviation="3.2" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Outer frame */}
          <rect
            x={PAD}
            y={PAD}
            width={SVG_W - 2 * PAD}
            height={SVG_H - 2 * PAD}
            fill="none"
            stroke="#13131b"
            strokeWidth="1"
          />

          {/* Origin crosshairs */}
          {showZeroX ? (
            <line
              x1={zeroX}
              x2={zeroX}
              y1={PAD}
              y2={SVG_H - PAD}
              stroke="#191924"
              strokeDasharray="3 3"
              strokeWidth="1"
            />
          ) : null}
          {showZeroY ? (
            <line
              x1={PAD}
              x2={SVG_W - PAD}
              y1={zeroY}
              y2={zeroY}
              stroke="#191924"
              strokeDasharray="3 3"
              strokeWidth="1"
            />
          ) : null}

          {/* Sleep-EDF Reference Scatter Cloud */}
          {referenceScatter?.points.map(([rx, ry], idx) => {
            const [cx, cy] = project(rx, ry);
            const isSleep = referenceScatter.labels[idx] === 1;
            return (
              <circle
                key={idx}
                cx={cx}
                cy={cy}
                r="2.1"
                fill={isSleep ? "#ffb020" : "#10b981"}
                fillOpacity="0.28"
              />
            );
          })}

          {/* Live Patient Trajectory Segments */}
          {projectedTrail.map((pt, idx) => {
            if (idx === 0) return null;
            const prev = projectedTrail[idx - 1];
            if (!prev) return null;
            const ratio = idx / Math.max(1, projectedTrail.length - 1);
            return (
              <line
                key={`seg-${idx}`}
                x1={prev.px}
                y1={prev.py}
                x2={pt.px}
                y2={pt.py}
                stroke={activeColor}
                strokeOpacity={0.14 + ratio * 0.72}
                strokeWidth={1 + ratio * 1.1}
                strokeLinecap="round"
              />
            );
          })}

          {/* Trail Breadcrumbs */}
          {projectedTrail.slice(0, -1).map((pt, idx) => {
            const ratio = (idx + 1) / Math.max(1, projectedTrail.length);
            return (
              <circle
                key={`dot-${idx}`}
                cx={pt.px}
                cy={pt.py}
                r={1.4 + ratio * 1.2}
                fill={activeColor}
                fillOpacity={0.15 + ratio * 0.45}
              />
            );
          })}

          {/* Current Live Embedding Beacon Reticle */}
          {projectedTrail.length > 0 ? (() => {
            const head = projectedTrail[projectedTrail.length - 1];
            if (!head) return null;
            return (
              <g>
                <circle
                  cx={head.px}
                  cy={head.py}
                  r="10"
                  fill="none"
                  stroke={activeColor}
                  strokeOpacity="0.4"
                  strokeWidth="1.2"
                />
                <circle
                  cx={head.px}
                  cy={head.py}
                  r="4.5"
                  fill={activeColor}
                  filter="url(#live-dot-glow)"
                />
                <circle cx={head.px} cy={head.py} r="1.8" fill="#ffffff" />
              </g>
            );
          })() : null}

          <text
            x={SVG_W - PAD - 4}
            y={SVG_H - PAD - 5}
            textAnchor="end"
            className="fill-zinc-600 font-mono text-[9px]"
          >
            PC1
          </text>
          <text
            x={PAD + 5}
            y={PAD + 11}
            className="fill-zinc-600 font-mono text-[9px]"
          >
            PC2
          </text>
        </svg>

        {!hasData ? (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center font-mono text-xs text-zinc-600">
            AWAITING UBM PCA PROJECTION
          </div>
        ) : null}
      </div>

      <div className="flex items-center justify-between border-t border-[#1a1a22] bg-[#0a0a0e] px-4 py-1.5 font-mono text-[10px] text-zinc-500 tabular-nums">
        <span>
          REF: {referenceScatter ? `${referenceScatter.points.length} pts` : "--"} ·
          TRAIL: {embeddingTrail.length}/40
        </span>
        <span className="text-zinc-300">
          XY:{" "}
          {latest
            ? `(${latest.x.toFixed(2)}, ${latest.y.toFixed(2)})`
            : "(--, --)"}
        </span>
      </div>
    </section>
  );
}

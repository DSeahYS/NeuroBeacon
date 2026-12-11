import type { ProbabilitySample, ReplayStatus, TelemetryMessage } from "../types";
import { formatNightSeconds, formatSleepStage } from "../utils/clinical";

interface StateTimelineProps {
  probHistory: ProbabilitySample[];
  telemetry: TelemetryMessage | null;
}

const MAX_SAMPLES = 120;
const VB_WIDTH = 1000;
const VB_HEIGHT = 200;
const PAD_TOP = 12;
const PAD_BOTTOM = 12;
const PLOT_HEIGHT = VB_HEIGHT - PAD_TOP - PAD_BOTTOM;

function probToY(p: number): number {
  const clamped = Math.max(0, Math.min(1, p));
  return PAD_TOP + (1 - clamped) * PLOT_HEIGHT;
}

function probToPercent(p: number): string {
  const pct = (probToY(p) / VB_HEIGHT) * 100;
  return `${pct.toFixed(2)}%`;
}

function buildLinePath(
  samples: ProbabilitySample[],
  accessor: (s: ProbabilitySample) => number,
): string {
  if (samples.length === 0) return "";
  const denom = Math.max(1, MAX_SAMPLES - 1);
  const startOffset = MAX_SAMPLES - samples.length;

  return samples
    .map((sample, idx) => {
      const x = ((startOffset + idx) / denom) * VB_WIDTH;
      const y = probToY(accessor(sample));
      return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function buildAreaPath(
  samples: ProbabilitySample[],
  accessor: (s: ProbabilitySample) => number,
): string {
  if (samples.length < 2) return "";
  const denom = Math.max(1, MAX_SAMPLES - 1);
  const startOffset = MAX_SAMPLES - samples.length;
  const firstX = (startOffset / denom) * VB_WIDTH;
  const lastX = ((startOffset + samples.length - 1) / denom) * VB_WIDTH;
  const baseY = probToY(0);
  const line = buildLinePath(samples, accessor);
  return `${line} L${lastX.toFixed(1)},${baseY.toFixed(1)} L${firstX.toFixed(1)},${baseY.toFixed(1)} Z`;
}

function ReplayProgressBar({ replay }: { replay: ReplayStatus }) {
  const pct =
    replay.total_night_sec > 0
      ? Math.min(
          100,
          Math.max(0, (replay.elapsed_night_sec / replay.total_night_sec) * 100),
        )
      : 0;
  const stage = formatSleepStage(replay.ground_truth_stage);

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#1a1a22] bg-[#0a0a0e] px-4 py-2 font-mono text-[11px] tabular-nums">
      <div className="flex items-center gap-2.5">
        <span className="rounded border border-blue-500/40 bg-blue-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-blue-300">
          60x REPLAY
        </span>
        <span className="text-zinc-300">
          Subject:{" "}
          <strong className="text-zinc-100">
            {replay.subject_id ?? "Sleep-EDF"}
          </strong>
        </span>
        <span className="text-zinc-500">|</span>
        <span className="text-zinc-400">Ground Truth:</span>
        <span
          className={`rounded border px-2 py-0.5 text-[10px] font-bold tracking-wider ${
            stage.isSleep === true
              ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
              : stage.isSleep === false
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                : "border-[#1a1a22] bg-[#060608] text-zinc-400"
          }`}
        >
          {stage.label}
        </span>
      </div>

      <div className="flex items-center gap-2.5">
        <span className="text-zinc-400">
          {formatNightSeconds(replay.elapsed_night_sec)} /{" "}
          {formatNightSeconds(replay.total_night_sec)}
        </span>
        <div className="h-1.5 w-32 overflow-hidden rounded-full border border-[#1a1a22] bg-black">
          <div
            className="h-full bg-gradient-to-r from-blue-500 to-amber-400 transition-all duration-300"
            style={{ width: `${pct.toFixed(1)}%` }}
          />
        </div>
        <span className="w-10 text-right text-zinc-300">{pct.toFixed(0)}%</span>
      </div>
    </div>
  );
}

export function StateTimeline({ probHistory, telemetry }: StateTimelineProps) {
  const asleepLine = buildLinePath(probHistory, (s) => s.p_asleep);
  const asleepRawLine = buildLinePath(probHistory, (s) => s.p_asleep_raw);
  const asleepArea = buildAreaPath(probHistory, (s) => s.p_asleep);
  const callLine = buildLinePath(probHistory, (s) => s.p_call);

  const latest = probHistory[probHistory.length - 1];
  const latchCount =
    telemetry?.beacon.mode === "CALL_ASSIST"
      ? 2
      : telemetry?.beacon.latch_count ?? latest?.latch_count ?? 0;

  const hystTopY = probToY(0.55);
  const hystBottomY = probToY(0.45);
  const callThreshY = probToY(0.8);

  return (
    <section className="clinical-card flex flex-col justify-between rounded-lg overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1a1a22] bg-[#060608] px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-4">
          <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-400">
            UBM Dual-Head Probability Timeline
          </span>

          <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
            <span className="inline-flex items-center gap-1.5 text-amber-300">
              <span className="h-0.5 w-3.5 bg-amber-400" />
              P(Asleep) EMA{" "}
              <strong className="text-zinc-100">
                {telemetry ? telemetry.beacon.p_asleep.toFixed(2) : "--"}
              </strong>
            </span>
            <span className="inline-flex items-center gap-1.5 text-zinc-500">
              <span className="h-0.5 w-3 border-t border-dashed border-amber-400/60" />
              Raw
            </span>
            <span className="inline-flex items-center gap-1.5 text-cyan-300">
              <span className="h-0.5 w-3.5 bg-cyan-400" />
              P(Call){" "}
              <strong className="text-zinc-100">
                {telemetry ? telemetry.beacon.p_call.toFixed(2) : "--"}
              </strong>
            </span>
          </div>
        </div>

        {/* 2-Window Confirmation Latch Pips */}
        <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
          <span className="text-[10px] uppercase tracking-wider text-zinc-500">
            Call Latch
          </span>
          <div className="flex items-center gap-1">
            <span
              className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold transition-colors ${
                latchCount >= 1
                  ? "border-cyan-400/80 bg-cyan-400/20 text-cyan-200 shadow-[0_0_10px_rgba(0,240,255,0.28)]"
                  : "border-[#1a1a22] bg-[#0a0a0e] text-zinc-600"
              }`}
            >
              [1/2]
            </span>
            <span
              className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold transition-colors ${
                latchCount >= 2
                  ? "border-cyan-300 bg-cyan-400/30 text-cyan-100 shadow-[0_0_14px_rgba(0,240,255,0.45)]"
                  : "border-[#1a1a22] bg-[#0a0a0e] text-zinc-600"
              }`}
            >
              [2/2]
            </span>
          </div>
        </div>
      </div>

      <div className="relative h-[196px] w-full bg-black pl-11 pr-3">
        {/* Non-stretched Y-axis & threshold annotations */}
        <span
          className="pointer-events-none absolute left-2 -translate-y-1/2 font-mono text-[10px] text-zinc-600 tabular-nums"
          style={{ top: probToPercent(1.0) }}
        >
          1.00
        </span>
        <span
          className="pointer-events-none absolute left-2 -translate-y-1/2 font-mono text-[10px] text-cyan-400/80 tabular-nums"
          style={{ top: probToPercent(0.8) }}
        >
          0.80
        </span>
        <span
          className="pointer-events-none absolute left-2 -translate-y-1/2 font-mono text-[10px] text-amber-400/75 tabular-nums"
          style={{ top: probToPercent(0.5) }}
        >
          0.50
        </span>
        <span
          className="pointer-events-none absolute left-2 -translate-y-1/2 font-mono text-[10px] text-zinc-600 tabular-nums"
          style={{ top: probToPercent(0.0) }}
        >
          0.00
        </span>

        <span
          className="pointer-events-none absolute right-4 -translate-y-full pb-0.5 font-mono text-[9px] tracking-wider text-cyan-400/75"
          style={{ top: probToPercent(0.8) }}
        >
          0.80 CALL THRESHOLD
        </span>
        <span
          className="pointer-events-none absolute right-4 -translate-y-1/2 font-mono text-[9px] tracking-wider text-amber-300/65"
          style={{ top: probToPercent(0.5) }}
        >
          0.45–0.55 HYSTERESIS BAND
        </span>

        <svg
          viewBox={`0 0 ${VB_WIDTH} ${VB_HEIGHT}`}
          preserveAspectRatio="none"
          className="h-full w-full overflow-visible"
          role="img"
          aria-label="Live UBM sleep and call probability timeline"
        >
          <defs>
            <linearGradient id="asleep-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#ffb020" stopOpacity="0.22" />
              <stop offset="100%" stopColor="#2563eb" stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {/* Horizontal baseline grid */}
          {[1, 0.5, 0].map((v) => (
            <line
              key={v}
              x1="0"
              x2={VB_WIDTH}
              y1={probToY(v)}
              y2={probToY(v)}
              stroke="#14141c"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
          ))}

          {/* Shaded 0.45-0.55 Rest Hysteresis Band */}
          <rect
            x="0"
            y={hystTopY}
            width={VB_WIDTH}
            height={Math.max(1, hystBottomY - hystTopY)}
            fill="#ffb020"
            fillOpacity="0.09"
          />
          <line
            x1="0"
            x2={VB_WIDTH}
            y1={hystTopY}
            y2={hystTopY}
            stroke="#ffb020"
            strokeOpacity="0.32"
            strokeWidth="1"
            strokeDasharray="4 4"
            vectorEffect="non-scaling-stroke"
          />
          <line
            x1="0"
            x2={VB_WIDTH}
            y1={hystBottomY}
            y2={hystBottomY}
            stroke="#2563eb"
            strokeOpacity="0.38"
            strokeWidth="1"
            strokeDasharray="4 4"
            vectorEffect="non-scaling-stroke"
          />

          {/* 0.80 Call Intent Threshold Line */}
          <line
            x1="0"
            x2={VB_WIDTH}
            y1={callThreshY}
            y2={callThreshY}
            stroke="#00f0ff"
            strokeOpacity="0.55"
            strokeWidth="1.2"
            strokeDasharray="6 5"
            vectorEffect="non-scaling-stroke"
          />

          {/* Area + Traces */}
          {asleepArea ? <path d={asleepArea} fill="url(#asleep-fill)" /> : null}
          {asleepRawLine ? (
            <path
              d={asleepRawLine}
              fill="none"
              stroke="#ffb020"
              strokeOpacity="0.28"
              strokeWidth="1.2"
              strokeDasharray="3 3"
              vectorEffect="non-scaling-stroke"
            />
          ) : null}
          {asleepLine ? (
            <path
              d={asleepLine}
              fill="none"
              stroke="#ffb020"
              strokeWidth="2.1"
              strokeLinejoin="round"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
            />
          ) : null}
          {callLine ? (
            <path
              d={callLine}
              fill="none"
              stroke="#00f0ff"
              strokeWidth="2.1"
              strokeLinejoin="round"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
            />
          ) : null}
        </svg>

        {probHistory.length === 0 ? (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center font-mono text-xs text-zinc-600">
            AWAITING UBM WINDOW PREDICTIONS (LAST 120 STEPS)
          </div>
        ) : null}
      </div>

      {telemetry?.replay.active ? (
        <ReplayProgressBar replay={telemetry.replay} />
      ) : (
        <div className="flex items-center justify-between border-t border-[#1a1a22] bg-[#0a0a0e] px-4 py-1.5 font-mono text-[10px] text-zinc-500 tabular-nums">
          <span>HISTORY: {probHistory.length} / 120 WINDOWS</span>
          <span>
            REST HYST: ENTER ≥ 0.55 · EXIT ≤ 0.45 · CALL: P &gt; 0.80 × 2
          </span>
        </div>
      )}
    </section>
  );
}

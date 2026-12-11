import { describe, expect, it } from "vitest";
import {
  extractBenchmarkBadge,
  formatMni305Coordinate,
  formatNightSeconds,
  formatSleepStage,
  normalizeBufferFill,
} from "../clinical";
import { EegTraceBuffer } from "../eegBuffer";
import { parseHealthResponse, parseTelemetryMessage } from "../parsers";

describe("boundary parsers", () => {
  it("accepts a valid TelemetryMessage and rejects malformed frames", () => {
    const valid = {
      type: "telemetry",
      ts_ms: 1733900000000,
      source_mode: "sim_silent_call",
      eeg_chunk: {
        sfreq: 200,
        channels: ["Fp1", "Fp2"],
        samples_uv: [
          [1.2, -2.4, 3.1],
          [-0.8, 1.5, 2.2],
        ],
      },
      beacon: {
        mode: "CALL_ASSIST",
        confidence: 0.91,
        p_asleep: 0.12,
        p_asleep_raw: 0.15,
        p_call: 0.91,
        signal_ok: true,
        artifact_reason: null,
        montage: ["Fp1", "Fp2"],
        latch_count: 2,
        calibrated: true,
        seq: 42,
        ts_ms: 1733900000000,
      },
      artifact: {
        ok: true,
        reason: null,
        p2p_uv: [38.2, 41.0],
        std_uv: [8.4, 9.1],
        flatline: false,
        saturated: false,
      },
      embedding_xy: [1.24, -0.78],
      replay: {
        active: false,
        subject_id: null,
        elapsed_night_sec: 0,
        total_night_sec: 0,
        ground_truth_stage: null,
      },
      calibration: {
        active: false,
        phase: "done",
        remaining_sec: 0,
        total_phase_sec: 10,
        progress: 1,
        cv_accuracy: 0.88,
        n_calm: 8,
        n_effort: 8,
      },
      metrics: {
        inference_ms: 142.3,
        packet_rate_hz: 10.0,
        dropped_packets: 0,
        buffer_fill: 1.0,
        model_size: "xtiny",
        representation: "registers",
        mni305_positions: [
          [-0.0294, 0.0839, -0.007],
          [0.0299, 0.0849, -0.0071],
        ],
      },
    };

    const parsed = parseTelemetryMessage(valid);
    expect(parsed).not.toBeNull();
    expect(parsed?.beacon.mode).toBe("CALL_ASSIST");
    expect(parsed?.eeg_chunk?.samples_uv[0]).toEqual([1.2, -2.4, 3.1]);

    expect(parseTelemetryMessage({ ...valid, type: "ping" })).toBeNull();
    expect(
      parseTelemetryMessage({
        ...valid,
        beacon: { ...valid.beacon, mode: "UNKNOWN" },
      }),
    ).toBeNull();

    const backendFlat = {
      type: "waveform",
      ts_ms: 1733900001000,
      source_mode: "sim_silent_call",
      montage: ["Fp1", "Fp2"],
      mni305_positions: [
        [-0.0294, 0.0839, -0.007],
        [0.0299, 0.0849, -0.0071],
      ],
      notch_hz: 50,
      packet_rate_hz: 10,
      dropped_packets: 0,
      buffer_fill_ratio: 0.45,
      inference_ms: 3.1,
      rest_head_loaded: true,
      waveform_uv: [
        [1.0, 2.0],
        [-1.0, -2.0],
      ],
      beacon: null,
      artifact: null,
      projection_xy: [0.4, -0.2],
      calibration: {
        state: "calm",
        phase: "calm",
        elapsed_sec: 2.0,
        remaining_sec: 18.0,
        phase_sec: 10.0,
        progress: 0.1,
        n_calm: 2,
        n_effort: 0,
        calibrated: false,
        cv_accuracy: null,
        error: null,
      },
      replay: null,
    };
    const parsedFlat = parseTelemetryMessage(backendFlat);
    expect(parsedFlat).not.toBeNull();
    expect(parsedFlat?.metrics.buffer_fill).toBeCloseTo(0.45);
    expect(parsedFlat?.calibration.active).toBe(true);
    expect(parsedFlat?.calibration.phase).toBe("calm");
    expect(parsedFlat?.eeg_chunk?.samples_uv[0]).toEqual([1.0, 2.0]);
    expect(parsedFlat?.embedding_xy).toEqual([0.4, -0.2]);
  });

  it("parses HealthResponse including benchmark and reference_scatter", () => {
    const raw = {
      status: "ok",
      benchmark: {
        n_subjects: 8,
        selected_representation: "tokens",
        ubm_registers: { balanced_accuracy: 0.74 },
        ubm_tokens: { balanced_accuracy: 0.792 },
        fft_baseline: { balanced_accuracy: 0.684 },
      },
      reference_scatter: {
        points: [
          [-1.2, 0.5],
          [1.8, -0.4],
        ],
        labels: [0, 1],
      },
      beacon_target: { host: "192.168.1.42", port: 5006 },
      notch_hz: 50,
      montage: ["Fp1", "Fp2"],
      mni305_positions: [
        [-0.0294, 0.0839, -0.007],
        [0.0299, 0.0849, -0.0071],
      ],
      source_mode: "live_udp",
      calibrated: true,
      cv_accuracy: 0.85,
    };

    const health = parseHealthResponse(raw);
    expect(health).not.toBeNull();
    expect(health?.beacon_target).toEqual({ host: "192.168.1.42", port: 5006 });

    const badge = extractBenchmarkBadge(health?.benchmark);
    expect(badge).not.toBeNull();
    expect(badge?.ubmBalAcc).toBeCloseTo(0.792);
    expect(badge?.deltaPts).toBeCloseTo(10.8);
  });
});

describe("EegTraceBuffer", () => {
  it("appends chunks chronologically and wraps cleanly at capacity", () => {
    const buf = new EegTraceBuffer(6);
    buf.pushChunk([1, 2], [10, 20], 200, ["Fp1", "Fp2"]);
    expect(buf.filled).toBe(2);
    expect(Array.from(buf.ch1)).toEqual([0, 0, 0, 0, 1, 2]);
    expect(Array.from(buf.ch2)).toEqual([0, 0, 0, 0, 10, 20]);

    buf.pushChunk([3, 4, 5, 6, 7], [30, 40, 50, 60, 70], 200, ["F3", "F4"]);
    expect(buf.filled).toBe(6);
    expect(buf.channels).toEqual(["F3", "F4"]);
    expect(Array.from(buf.ch1)).toEqual([2, 3, 4, 5, 6, 7]);
    expect(Array.from(buf.ch2)).toEqual([20, 30, 40, 50, 60, 70]);

    buf.pushChunk([8, 9, 10, 11, 12, 13, 14], [80, 90, 100, 110, 120, 130, 140], 200, ["O1", "O2"]);
    expect(Array.from(buf.ch1)).toEqual([9, 10, 11, 12, 13, 14]);
  });
});

describe("clinical formatters", () => {
  it("formats MNI305 positions cleanly whether in metres or millimetres", () => {
    const fromMeters = formatMni305Coordinate([-0.02943, 0.08391, -0.00699]);
    expect(fromMeters.mm).toBe("(-29.4, +83.9, -7.0) mm");
    expect(fromMeters.meters).toBe("(-0.029, +0.084, -0.007) m");

    const fromMm = formatMni305Coordinate([-29.4, 83.9, -7.0]);
    expect(fromMm.mm).toBe("(-29.4, +83.9, -7.0) mm");
    expect(fromMm.meters).toBe("(-0.029, +0.084, -0.007) m");
  });

  it("formats Sleep-EDF stages, night time, and buffer fill", () => {
    expect(formatSleepStage("Sleep stage W")).toEqual({
      label: "WAKE",
      isSleep: false,
    });
    expect(formatSleepStage("Sleep stage 3")).toEqual({
      label: "N3",
      isSleep: true,
    });
    expect(formatNightSeconds(3665)).toBe("1h 01m");
    expect(formatNightSeconds(125)).toBe("02:05");
    expect(normalizeBufferFill(0.75)).toBe(0.75);
    expect(normalizeBufferFill(75)).toBe(0.75);
  });
});

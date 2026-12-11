import { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth } from "../api";
import type {
  BeaconMode,
  ConnectionStatus,
  EmbeddingPoint,
  HealthResponse,
  ProbabilitySample,
  SourceMode,
  TelemetryMessage,
} from "../types";
import { EEG_BUFFER_CAPACITY, EegTraceBuffer } from "../utils/eegBuffer";
import { parseTelemetryMessage } from "../utils/parsers";

const MAX_PROB_HISTORY = 120;
const MAX_EMBEDDING_TRAIL = 40;
const BASE_RECONNECT_MS = 1000;
const MAX_RECONNECT_MS = 5000;

interface LastInferenceMarker {
  seq: number;
  beaconTsMs: number;
  mode: BeaconMode;
  pAsleep: number;
  pCall: number;
  embX: number | null;
  embY: number | null;
  calActive: boolean;
}

export interface UseTelemetryResult {
  connectionStatus: ConnectionStatus;
  telemetry: TelemetryMessage | null;
  health: HealthResponse | null;
  probHistory: ProbabilitySample[];
  embeddingTrail: EmbeddingPoint[];
  eegBufferRef: React.RefObject<EegTraceBuffer>;
  refreshHealth: () => Promise<void>;
  clearHistory: () => void;
}

function buildWsUrl(): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}/ws/telemetry`;
}

export function useTelemetry(): UseTelemetryResult {
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>("connecting");
  const [telemetry, setTelemetry] = useState<TelemetryMessage | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [probHistory, setProbHistory] = useState<ProbabilitySample[]>([]);
  const [embeddingTrail, setEmbeddingTrail] = useState<EmbeddingPoint[]>([]);

  const eegBufferRef = useRef<EegTraceBuffer>(
    new EegTraceBuffer(EEG_BUFFER_CAPACITY),
  );
  const lastMarkerRef = useRef<LastInferenceMarker | null>(null);
  const lastBeaconRef = useRef<TelemetryMessage["beacon"] | null>(null);
  const lastArtifactRef = useRef<TelemetryMessage["artifact"] | null>(null);
  const prevSourceModeRef = useRef<SourceMode | null>(null);
  const disposedRef = useRef(false);

  const refreshHealth = useCallback(async () => {
    try {
      const next = await fetchHealth();
      if (!disposedRef.current && next) {
        setHealth(next);
        if (eegBufferRef.current.filled === 0) {
          eegBufferRef.current.channels = next.montage;
        }
      }
    } catch {
      // Health fetch fails silently while backend is offline; WS reconnect retries.
    }
  }, []);

  const clearHistory = useCallback(() => {
    eegBufferRef.current.reset();
    lastMarkerRef.current = null;
    setProbHistory([]);
    setEmbeddingTrail([]);
  }, []);

  useEffect(() => {
    disposedRef.current = false;
    void refreshHealth();

    let socket: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let attempt = 0;

    const scheduleReconnect = () => {
      if (disposedRef.current) return;
      const delay = Math.min(
        MAX_RECONNECT_MS,
        Math.round(BASE_RECONNECT_MS * Math.pow(1.5, attempt)),
      );
      attempt += 1;
      setConnectionStatus((prev) =>
        prev === "connected" || attempt > 1 ? "reconnecting" : "offline",
      );
      reconnectTimer = window.setTimeout(connect, delay);
    };

    const connect = () => {
      if (disposedRef.current) return;
      setConnectionStatus((prev) =>
        prev === "reconnecting" ? "reconnecting" : "connecting",
      );

      try {
        socket = new WebSocket(buildWsUrl());
      } catch {
        scheduleReconnect();
        return;
      }

      socket.onopen = () => {
        if (disposedRef.current) {
          socket?.close();
          return;
        }
        attempt = 0;
        setConnectionStatus("connected");
        void refreshHealth();
      };

      socket.onmessage = (event: MessageEvent) => {
        if (disposedRef.current || typeof event.data !== "string") return;

        let parsedJson: unknown;
        try {
          parsedJson = JSON.parse(event.data) as unknown;
        } catch {
          return;
        }

        const msg = parseTelemetryMessage(parsedJson, {
          fallbackBeacon: lastBeaconRef.current,
          fallbackArtifact: lastArtifactRef.current,
        });
        if (!msg) return;

        if (msg.beacon.seq >= 0) {
          lastBeaconRef.current = msg.beacon;
          lastArtifactRef.current = msg.artifact;
        }

        if (
          prevSourceModeRef.current !== null &&
          prevSourceModeRef.current !== msg.source_mode
        ) {
          eegBufferRef.current.reset(msg.beacon.montage);
          lastMarkerRef.current = null;
          lastBeaconRef.current = null;
          lastArtifactRef.current = null;
          setProbHistory([]);
          setEmbeddingTrail([]);
          void refreshHealth();
        }
        prevSourceModeRef.current = msg.source_mode;

        if (msg.eeg_chunk) {
          eegBufferRef.current.pushChunk(
            msg.eeg_chunk.samples_uv[0],
            msg.eeg_chunk.samples_uv[1],
            msg.eeg_chunk.sfreq,
            msg.eeg_chunk.channels,
          );
        } else {
          eegBufferRef.current.channels = msg.beacon.montage;
        }

        const prev = lastMarkerRef.current;
        if (prev?.calActive && !msg.calibration.active) {
          void refreshHealth();
        }

        const inferenceChanged =
          msg.beacon.seq >= 0 &&
          (prev === null ||
            msg.beacon.seq !== prev.seq ||
            msg.beacon.ts_ms !== prev.beaconTsMs ||
            msg.beacon.mode !== prev.mode ||
            Math.abs(msg.beacon.p_asleep - prev.pAsleep) > 1e-5 ||
            Math.abs(msg.beacon.p_call - prev.pCall) > 1e-5);

        if (inferenceChanged) {
          const sample: ProbabilitySample = {
            ts_ms: msg.ts_ms,
            seq: msg.beacon.seq,
            p_asleep: msg.beacon.p_asleep,
            p_asleep_raw: msg.beacon.p_asleep_raw,
            p_call: msg.beacon.p_call,
            mode: msg.beacon.mode,
            ground_truth_stage: msg.replay.active
              ? msg.replay.ground_truth_stage
              : null,
            latch_count: msg.beacon.latch_count,
          };
          setProbHistory((history) => {
            const next = [...history, sample];
            return next.length > MAX_PROB_HISTORY
              ? next.slice(next.length - MAX_PROB_HISTORY)
              : next;
          });
        }

        const emb = msg.embedding_xy;
        const embChanged =
          emb !== null &&
          (inferenceChanged ||
            prev === null ||
            prev.embX === null ||
            prev.embY === null ||
            Math.abs(emb[0] - prev.embX) > 1e-5 ||
            Math.abs(emb[1] - prev.embY) > 1e-5);

        if (emb !== null && embChanged) {
          const point: EmbeddingPoint = {
            x: emb[0],
            y: emb[1],
            mode: msg.beacon.mode,
            ts_ms: msg.ts_ms,
          };
          setEmbeddingTrail((trail) => {
            const next = [...trail, point];
            return next.length > MAX_EMBEDDING_TRAIL
              ? next.slice(next.length - MAX_EMBEDDING_TRAIL)
              : next;
          });
        }

        lastMarkerRef.current = {
          seq: msg.beacon.seq,
          beaconTsMs: msg.beacon.ts_ms,
          mode: msg.beacon.mode,
          pAsleep: msg.beacon.p_asleep,
          pCall: msg.beacon.p_call,
          embX: emb ? emb[0] : prev?.embX ?? null,
          embY: emb ? emb[1] : prev?.embY ?? null,
          calActive: msg.calibration.active,
        };

        setTelemetry(msg);
      };

      socket.onerror = () => {
        socket?.close();
      };

      socket.onclose = () => {
        if (!disposedRef.current) {
          scheduleReconnect();
        }
      };
    };

    connect();

    return () => {
      disposedRef.current = true;
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      if (socket) {
        socket.onopen = null;
        socket.onmessage = null;
        socket.onerror = null;
        socket.onclose = null;
        socket.close();
      }
    };
  }, [refreshHealth]);

  return {
    connectionStatus,
    telemetry,
    health,
    probHistory,
    embeddingTrail,
    eegBufferRef,
    refreshHealth,
    clearHistory,
  };
}

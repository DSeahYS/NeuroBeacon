import type {
  HealthResponse,
  MontagePair,
  NotchHz,
  SimFault,
  SimIntent,
  SourceMode,
} from "./types";
import { parseHealthResponse } from "./utils/parsers";

async function requestJson(
  url: string,
  init?: RequestInit,
): Promise<unknown> {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body?.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // Ignore non-JSON error bodies.
    }
    throw new Error(detail);
  }

  const text = await response.text();
  if (!text) return null;
  return JSON.parse(text) as unknown;
}

export async function fetchHealth(): Promise<HealthResponse | null> {
  const raw = await requestJson("/api/health", { method: "GET" });
  return parseHealthResponse(raw);
}

export async function setMontage(channels: MontagePair): Promise<void> {
  await requestJson("/api/montage", {
    method: "POST",
    body: JSON.stringify({ channels }),
  });
}

export async function setNotchHz(notchHz: NotchHz): Promise<void> {
  await requestJson("/api/notch", {
    method: "POST",
    body: JSON.stringify({ notch_hz: notchHz }),
  });
}

export async function setSourceMode(mode: SourceMode): Promise<void> {
  await requestJson("/api/source", {
    method: "POST",
    body: JSON.stringify({ mode }),
  });
}

export async function setSimState(payload: {
  intent: SimIntent;
  fault: SimFault | string | null;
}): Promise<void> {
  await requestJson("/api/sim/state", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function setBeaconTarget(payload: {
  host: string;
  port: number;
}): Promise<void> {
  await requestJson("/api/beacon/target", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function acknowledgeCall(): Promise<void> {
  await requestJson("/api/call/acknowledge", {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export async function startCalibration(phaseSec: number): Promise<void> {
  await requestJson("/api/calibrate/start", {
    method: "POST",
    body: JSON.stringify({ phase_sec: phaseSec }),
  });
}

export async function abortCalibration(): Promise<void> {
  await requestJson("/api/calibrate/abort", {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export async function resetCalibration(): Promise<void> {
  await requestJson("/api/calibrate/reset", {
    method: "POST",
    body: JSON.stringify({}),
  });
}
